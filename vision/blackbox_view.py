"""Turn a black box recording into an HTML report: per-move table and timeline.

    python vision/blackbox_view.py vision/outputs/blackbox/esp32_..._blackbox.jsonl
    python vision/blackbox_view.py <file> --counts-per-metre 15900 --track-mm 210

The report is written next to the recording (same name, .html) and shows, for
every move the laptop sent: what vision asked for, how the ESP32 answered,
what each encoder wheel measured when the board said it was done and after the
robot stopped coasting, and which camera frame triggered it.
"""

import argparse
from dataclasses import dataclass, field
import html
import json
import math
from pathlib import Path

AS5600_COUNTS_PER_REV = 4096
DEFAULT_CPM = round(1000 * AS5600_COUNTS_PER_REV / (math.pi * 82.0))  # firmware encoder_config.h
DEFAULT_TRACK_MM = 210.0
FINISHED = ("DONE", "STOPPED", "FAULT")
NO_REPLY_S = .30
COAST_WINDOW_S = 1.0


@dataclass
class MoveRecord:
    move: int
    session: int
    turn: int                 # mrad (encoder) or ms (timed)
    drive: int                # mm (encoder) or ms (timed)
    tag: str
    sent_t: float
    last_sent_t: float
    end_t: float | None = None
    state: str = "NO_REPLY"
    states: list = field(default_factory=list)
    frame: dict | None = None
    start: tuple | None = None
    done: tuple | None = None
    settled: tuple | None = None

    @property
    def is_stop(self):
        return not self.turn and not self.drive

    @property
    def encoder(self):
        return self.tag == "ENC"


def load(path):
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a crash can leave a partial last line
    return records


def _sample_at_or_before(samples, t):
    best = None
    for s in samples:
        if s[0] <= t:
            best = s
        else:
            break
    return best


def _sample_at_or_after(samples, t):
    return next((s for s in samples if s[0] >= t), None)


def analyse(records):
    """Moves in send order, encoder samples, frames and health counters."""
    samples = [(r["t"], r["left"], r["right"]) for r in records if r["type"] == "enc" and r.get("ok")]
    frames = [r for r in records if r["type"] == "frame"]
    moves: dict[int, MoveRecord] = {}
    for r in records:
        if r["type"] == "send" and r.get("move", 0) > 0:
            m = moves.get(r["move"])
            if m is None:
                moves[r["move"]] = MoveRecord(r["move"], r["session"], r["turn"], r["drive"], r["tag"],
                                              r["t"], r["t"])
            else:
                m.last_sent_t = r["t"]
        elif r["type"] == "reply" and r.get("move") in moves:
            m = moves[r["move"]]
            if not m.states or m.states[-1][1] != r["state"]:
                m.states.append((r["t"], r["state"]))
            if m.end_t is None and r["state"] in FINISHED:
                m.end_t, m.state = r["t"], r["state"]
            elif m.end_t is None and r["state"] == "RUNNING":
                m.state = "RUNNING"
    ordered = sorted(moves.values(), key=lambda m: m.sent_t)
    for i, m in enumerate(ordered):
        if m.end_t is None:
            m.end_t = m.last_sent_t + NO_REPLY_S
            if m.state == "RUNNING":
                m.state = "NO_FINISH"
        nxt = ordered[i + 1].sent_t if i + 1 < len(ordered) else math.inf
        m.start = _sample_at_or_before(samples, m.sent_t)
        m.done = _sample_at_or_after(samples, m.end_t)
        m.settled = _sample_at_or_before(samples, min(nxt, m.end_t + COAST_WINDOW_S))
        candidates = [f for f in frames if f["t"] <= m.sent_t and (f.get("turn_rad") is not None
                                                                     or f.get("drive_m") is not None)]
        m.frame = candidates[-1] if candidates else None
    health = dict(
        enc_samples=len(samples),
        enc_not_ready=sum(1 for r in records if r["type"] == "enc" and not r.get("ok")),
        enc_errors=[r for r in records if r["type"] == "enc_error"],
        frames=len(frames),
        armed_frames=sum(1 for f in frames if f.get("armed")),
    )
    return ordered, samples, frames, health


def measure(m: MoveRecord, cpm, track_mm):
    """Distances for one move in mm/degrees, or None where encoders are missing."""
    out = {}
    if m.start and m.settled:
        left = (m.settled[1] - m.start[1]) * 1000 / cpm
        right = (m.settled[2] - m.start[2]) * 1000 / cpm
        out.update(left_mm=left, right_mm=right)
        if m.done and m.done[0] <= m.settled[0]:
            out["coast_left_mm"] = (m.settled[1] - m.done[1]) * 1000 / cpm
            out["coast_right_mm"] = (m.settled[2] - m.done[2]) * 1000 / cpm
        if m.encoder and m.drive and not m.turn:
            out["measured"] = (left + right) / 2
            out["error"] = out["measured"] - m.drive
            out["veer_deg"] = math.degrees((right - left) / track_mm)
        elif m.encoder and m.turn and not m.drive:
            out["measured"] = math.degrees((right - left) / track_mm)
            out["error"] = out["measured"] - math.degrees(m.turn / 1000)
        elif m.encoder and m.turn and m.drive:
            out["measured"] = (left + right) / 2  # turn then drive: report the net travel
    return out


# ---------------------------------------------------------------- report

STATE_STYLE = {  # status palette + icon + label: never colour alone
    "DONE": ("good", "✓", "Done"),
    "STOPPED": ("warning", "■", "Stopped"),
    "FAULT": ("critical", "✕", "Fault"),
    "NO_REPLY": ("serious", "?", "No reply"),
    "NO_FINISH": ("serious", "…", "Never finished"),
    "RUNNING": ("serious", "…", "Never finished"),
}

CSS = """
.viz-root{--surface-1:#fcfcfb;--surface-2:#f1f0ec;--text-primary:#0b0b0b;--text-secondary:#52514e;
 --text-muted:#6f6e69;--grid:#e4e3de;--axis:#b9b8b1;--band:#edece7;--series-1:#2a78d6;--series-2:#eb6834;
 --good:#0ca30c;--warning:#fab219;--serious:#ec835a;--critical:#d03b3b;color-scheme:light}
@media (prefers-color-scheme:dark){.viz-root{--surface-1:#1a1a19;--surface-2:#252523;--text-primary:#f0efec;
 --text-secondary:#c3c2b7;--text-muted:#9c9b93;--grid:#2e2e2b;--axis:#55544f;--band:#2a2a27;
 --series-1:#3987e5;--series-2:#d95926;color-scheme:dark}}
body{margin:0;background:var(--surface-1)}
.viz-root{background:var(--surface-1);color:var(--text-primary);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;
 max-width:1200px;margin:0 auto;padding:24px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px}
.sub{color:var(--text-secondary);margin:0 0 16px}
.tiles{display:flex;flex-wrap:wrap;gap:12px}.tile{background:var(--surface-2);border-radius:8px;padding:10px 14px;min-width:120px}
.tile b{display:block;font-size:22px;font-variant-numeric:tabular-nums}.tile span{color:var(--text-secondary);font-size:12px}
.legend{display:flex;gap:16px;color:var(--text-secondary);font-size:12px;margin:6px 0}
.key{display:inline-block;width:14px;height:2px;vertical-align:middle;margin-right:6px}
svg text{fill:var(--text-secondary);font-size:11px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:13px}
th,td{padding:6px 8px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th{color:var(--text-secondary);font-weight:600;position:sticky;top:0;background:var(--surface-1)}
td.l,th.l{text-align:left}.muted{color:var(--text-muted)}
.st{display:inline-flex;align-items:center;gap:6px}.dot{width:8px;height:8px;border-radius:50%}
.scroll{overflow-x:auto}td.wrap{white-space:normal;min-width:140px}
.warn{color:var(--text-primary);background:var(--surface-2);border-left:3px solid var(--serious);padding:8px 12px;margin:8px 0}
"""


def _fmt(value, digits=1, signed=False):
    if value is None:
        return '<span class="muted">–</span>'
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _state_cell(state):
    var, icon, label = STATE_STYLE.get(state, ("serious", "?", state.title()))
    return f'<span class="st"><span class="dot" style="background:var(--{var})"></span>{icon} {label}</span>'


def _requested(m):
    if m.is_stop:
        return "stop"
    unit = ("mrad", "mm") if m.encoder else ("ms turn", "ms drive")
    parts = []
    if m.turn:
        parts.append(f"turn {math.degrees(m.turn / 1000):+.1f}°" if m.encoder else f"turn {m.turn:+d} {unit[0]}")
    if m.drive:
        parts.append(f"drive {m.drive} mm" if m.encoder else f"drive {m.drive} {unit[1]}")
    return ", ".join(parts)


def _timeline_svg(moves, samples, t0, cpm):
    width, height, left_pad, right_pad, top, bottom = 1150, 300, 56, 70, 18, 34
    if not samples:
        return '<p class="muted">No encoder samples were recorded.</p>'
    t_end = max([samples[-1][0]] + [m.end_t for m in moves]) - t0
    xs = lambda t: left_pad + (t - t0) / max(t_end, 1e-6) * (width - left_pad - right_pad)
    base_l, base_r = samples[0][1], samples[0][2]
    ys_l = [(s[1] - base_l) * 1000 / cpm for s in samples]
    ys_r = [(s[2] - base_r) * 1000 / cpm for s in samples]
    lo, hi = min(ys_l + ys_r + [0]), max(ys_l + ys_r + [0])
    raw = max(hi - lo, 10) / 5  # about five gridlines on round values
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if raw <= m * magnitude)
    lo, hi = math.floor(lo / step) * step, math.ceil(hi / step) * step or step
    ys = lambda v: top + (hi - v) / (hi - lo) * (height - top - bottom)
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
             f'aria-label="Encoder travel over time, left and right wheel, with move bands">']
    v = lo
    while v <= hi + 1e-9:
        y = ys(v)
        parts.append(f'<line x1="{left_pad}" x2="{width-right_pad}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--grid)"/>'
                     f'<text x="{left_pad-6}" y="{y+4:.1f}" text-anchor="end">{v:g}</text>')
        v += step
    parts.append(f'<text x="{left_pad+4}" y="{top-6}">wheel travel (mm)</text>')
    tick = 1 if t_end <= 12 else 2 if t_end <= 30 else 5 if t_end <= 90 else 10 if t_end <= 240 else 30
    t = 0
    while t <= t_end + 1e-9:
        x = xs(t0 + t)
        parts.append(f'<text x="{x:.1f}" y="{height-12}" text-anchor="middle">{t:g}s</text>')
        t += tick
    for number, m in enumerate(moves, 1):
        x1, x2 = xs(m.sent_t), max(xs(m.end_t), xs(m.sent_t) + 2)
        var, icon, label = STATE_STYLE.get(m.state, ("serious", "?", m.state))
        tip = html.escape(f"Move {number} (id {m.move}): {_requested(m)} → {label}, "
                          f"{m.end_t - m.sent_t:.2f} s, sent at {m.sent_t - t0:.2f} s")
        parts.append(f'<g><title>{tip}</title><rect x="{x1:.1f}" y="{top}" width="{x2-x1:.1f}" '
                     f'height="{height-top-bottom}" fill="var(--band)"/>'
                     f'<rect x="{x2-2:.1f}" y="{top}" width="2" height="{height-top-bottom}" fill="var(--{var})"/></g>')
    parts.append(f'<line x1="{left_pad}" x2="{width-right_pad}" y1="{ys(0):.1f}" y2="{ys(0):.1f}" stroke="var(--axis)"/>')
    end_y = {"Left": ys(ys_l[-1]), "Right": ys(ys_r[-1])}
    if abs(end_y["Left"] - end_y["Right"]) < 13:  # keep the two end labels from colliding
        upper = "Left" if end_y["Left"] <= end_y["Right"] else "Right"
        mid = (end_y["Left"] + end_y["Right"]) / 2
        end_y[upper], end_y["Right" if upper == "Left" else "Left"] = mid - 7, mid + 7
    for ys_vals, colour, name in ((ys_l, "series-1", "Left"), (ys_r, "series-2", "Right")):
        pts = " ".join(f"{xs(s[0]):.1f},{ys(v):.1f}" for s, v in zip(samples, ys_vals))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="var(--{colour})" stroke-width="2" '
                     f'stroke-linejoin="round" stroke-linecap="round"/>')
        parts.append(f'<text x="{width-right_pad+6}" y="{end_y[name]+4:.1f}" style="fill:var(--text-primary)">{name}</text>')
    parts.append("</svg>")
    return "".join(parts)


def report(path, cpm=DEFAULT_CPM, track_mm=DEFAULT_TRACK_MM):
    records = load(path)
    header = next((r for r in records if r["type"] == "blackbox"), {})
    moves, samples, frames, health = analyse(records)
    t0 = min([header.get("t", math.inf)] + [s[0] for s in samples[:1]] + [m.sent_t for m in moves[:1]]
             + [f["t"] for f in frames[:1]])
    t0 = 0 if t0 == math.inf else t0
    motion = [m for m in moves if not m.is_stop]
    done = sum(1 for m in motion if m.state == "DONE")
    faults = sum(1 for m in motion if m.state == "FAULT")
    errors = [abs(measure(m, cpm, track_mm).get("error")) for m in motion
              if m.state == "DONE" and measure(m, cpm, track_mm).get("error") is not None]
    rows = []
    for number, m in enumerate(moves, 1):
        d = measure(m, cpm, track_mm)
        frame = m.frame or {}
        unit = "°" if m.turn and not m.drive else "mm"
        rows.append(
            f"<tr><td title='move id {m.move}'>{number}</td><td>{m.sent_t - t0:.2f}</td><td class='l'>{_requested(m)}</td>"
            f"<td class='l'>{_state_cell(m.state)}</td><td>{m.end_t - m.sent_t:.2f}</td>"
            f"<td>{_fmt(d.get('left_mm'), signed=True)}</td><td>{_fmt(d.get('right_mm'), signed=True)}</td>"
            f"<td>{_fmt(d.get('measured'))}{'' if d.get('measured') is None else ' ' + unit}</td>"
            f"<td>{_fmt(d.get('error'), signed=True)}</td>"
            f"<td>{_fmt(d.get('coast_left_mm'), signed=True)} / {_fmt(d.get('coast_right_mm'), signed=True)}</td>"
            f"<td>{_fmt(d.get('veer_deg'), signed=True)}</td>"
            f"<td class='l wrap'>{frame.get('frame', '–')} {html.escape(str(frame.get('reason', '')))}</td></tr>")
    warnings = []
    if health["enc_errors"]:
        first = health["enc_errors"][0]
        warnings.append(f"Encoder page unreachable or failing {len(health['enc_errors'])} time(s); first at "
                        f"{first['t'] - t0:.1f} s: {html.escape(first['error'])}")
    if health["enc_not_ready"]:
        warnings.append(f"{health['enc_not_ready']} encoder samples reported a sensor not ready "
                        "(magnet or bus problem).")
    if motion and not samples:
        warnings.append("Moves were sent but no encoder samples were recorded, so distances cannot be checked.")
    tiles = [(len(motion), "moves sent"), (done, "✓ done"), (faults, "✕ faults"),
             (sum(1 for m in motion if m.state not in ("DONE", "FAULT")), "other endings"),
             (f"{sum(errors) / len(errors):.1f}" if errors else "–", "mean |error| (mm or °)"),
             (health["frames"], "camera frames")]
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Black box – {html.escape(Path(path).stem)}</title><style>{CSS}</style>
<body><div class="viz-root">
<h1>Autonomous black box</h1>
<p class="sub">{html.escape(Path(path).name)} · started {html.escape(str(header.get('started', '?')))} · host {html.escape(str(header.get('host')))}
 · {cpm} counts/m, {track_mm:g} mm track</p>
<div class="tiles">{''.join(f'<div class="tile"><b>{v}</b><span>{k}</span></div>' for v, k in tiles)}</div>
{''.join(f'<p class="warn">{w}</p>' for w in warnings)}
<h2>Encoder travel and moves</h2>
<div class="legend"><span><i class="key" style="background:var(--series-1)"></i>Left wheel</span>
<span><i class="key" style="background:var(--series-2)"></i>Right wheel</span>
<span>Shaded band = a move, from first send until the board finished; hover for details</span></div>
{_timeline_svg(moves, samples, t0, cpm)}
<h2>Moves</h2>
<div class="scroll"><table><thead><tr><th>#</th><th>Sent (s)</th><th class="l">Requested</th><th class="l">Result</th><th>Took (s)</th>
<th>Left (mm)</th><th>Right (mm)</th><th>Measured</th><th>Error</th><th>Coast L / R (mm)</th><th>Veer (°)</th>
<th class="l">Vision frame / reason</th></tr></thead><tbody>
{''.join(rows) or '<tr><td colspan="12" class="l muted">No moves were sent in this recording.</td></tr>'}
</tbody></table></div>
<p class="sub" style="margin-top:12px">Left/Right: wheel travel from the first send until the robot stopped coasting (≤ {COAST_WINDOW_S:g} s after the board finished,
or the next move). Measured: average travel for drives, encoder-implied rotation for turns. Coast: travel after the board reported finished.
Veer: heading change implied by unequal wheel travel on a drive (+ = left).</p>
</div></body></html>"""
    out = Path(path).with_suffix(".html")
    out.write_text(page, encoding="utf-8")
    return out, moves


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recording", type=Path, nargs="?",
                        help="black box .jsonl (default: newest in vision/outputs/blackbox)")
    parser.add_argument("--counts-per-metre", type=float, default=DEFAULT_CPM)
    parser.add_argument("--track-mm", type=float, default=DEFAULT_TRACK_MM)
    args = parser.parse_args()
    path = args.recording
    if path is None:
        found = sorted((Path(__file__).parent / "outputs" / "blackbox").glob("*_blackbox.jsonl"))
        if not found:
            parser.error("No recordings in vision/outputs/blackbox; pass a file")
        path = found[-1]
    out, moves = report(path, args.counts_per_metre, args.track_mm)
    print(f"{len(moves)} moves -> {out}")


if __name__ == "__main__":
    main()
