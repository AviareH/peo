"""Flight recorder for autonomous runs: vision decisions, ESP32 traffic and encoders.

Everything is written as JSON lines with one shared monotonic clock ("t", seconds),
so a run can be replayed later with `blackbox_view.py`:

  {"type": "blackbox", ...}                header: start time, host, poll rate
  {"type": "frame", "t", "frame", ...}     what tape mode proposed and published
  {"type": "send", "t", "tag", "seq", "session", "move", "turn", "drive"}
  {"type": "reply", "t", "seq", "session", "move", "state"}
  {"type": "enc", "t", "left", "right", "ok"}   counts from http://<host>:81/encoders
  {"type": "enc_error", "t", "error"}      encoder page unreachable or not ready
  {"type": "note", "t", ...}               anything else (start, stop, errors)

The encoder poller runs on its own thread and never blocks the vision loop.
"""

from datetime import datetime
import json
from pathlib import Path
import threading
from time import monotonic
import urllib.request


def fetch_encoders(host, port=81, timeout=.2):
    with urllib.request.urlopen(f"http://{host}:{port}/encoders", timeout=timeout) as reply:
        return json.loads(reply.read())


class BlackBox:
    def __init__(self, path: Path, host: str | None = None, poll_s: float = .05,
                 clock=monotonic, fetch=fetch_encoders, start: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("x", encoding="utf-8")
        self._lock = threading.Lock()
        self._clock, self._fetch, self._host, self._poll_s = clock, fetch, host, poll_s
        self._stop = threading.Event()
        self._last_error = None
        self._write({"type": "blackbox", "version": 1, "started": datetime.now().isoformat(timespec="seconds"),
                     "t": round(clock(), 4), "host": host, "poll_s": poll_s})
        self._thread = None
        if host and start:
            self._thread = threading.Thread(target=self._poll, name="blackbox-encoders", daemon=True)
            self._thread.start()

    def _write(self, record):
        line = json.dumps(record, allow_nan=False, default=str) + "\n"
        with self._lock:
            if not self._file.closed:
                self._file.write(line)

    def record(self, kind, **data):
        self._write({"type": kind, "t": round(self._clock(), 4), **data})

    def sample_encoders(self):
        """One encoder poll (the background thread calls this repeatedly)."""
        try:
            data = self._fetch(self._host)
            left, right = data["left"], data["right"]
            ok = left["status"] == "ok" and right["status"] == "ok"
            self.record("enc", left=left["count"], right=right["count"], ok=ok,
                        **({} if ok else {"left_status": left["status"], "right_status": right["status"]}))
            self._last_error = None
        except Exception as exc:  # network blips must never stop the robot's control loop
            message = f"{type(exc).__name__}: {exc}"
            if message != self._last_error:  # log each new problem once, not 20 times a second
                self.record("enc_error", error=message)
                self._last_error = message

    def _poll(self):
        while not self._stop.is_set():
            started = self._clock()
            self.sample_encoders()
            self._stop.wait(max(0., self._poll_s - (self._clock() - started)))

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        self.record("note", event="closed")
        with self._lock:
            self._file.close()


def action_summary(actions):
    """Compact, JSON-friendly view of Turn/Drive actions."""
    out = {}
    for action in actions:
        if action.kind == "TURN":
            out["turn_rad"] = round(action.angle_rad, 4)
        elif action.kind == "DRIVE":
            out["drive_m"] = round(action.distance_m, 4)
    return out
