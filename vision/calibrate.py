"""Guided camera-to-floor calibration for tape mode. Never sends motion.

1. Put four crosses on the floor ahead of the robot and measure each one from
   the turn centre: left (+ left, - right) and forward, in metres.
2. Run from the repository root with the ESP32 stream (close other viewers):

       python vision/calibrate.py --stream http://192.168.4.1/stream

3. Click the centre of each cross in the order shown: far left, far right,
   near right, near left. A magnifier follows the mouse. Space freezes the
   picture, right-click or Backspace undoes the last click, Q quits.
4. Type each cross's measured left and forward distance in the terminal.
   The file is validated, the old one is kept as a timestamped .bak, and the
   window switches to verify mode.

Verify mode draws a 10 cm floor grid and shows the floor position under the
mouse. Hover over a point you have measured with a tape measure and compare.
Run `python vision/calibrate.py --stream ... --verify` to check an existing file.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np

from tape_geometry import Calibration
from video_io import prepare

HERE = Path(__file__).resolve().parent
WINDOW = "Calibration | Space freeze | right-click undo | Q quit"
ORDER = ("far left", "far right", "near right", "near left")
COLOURS = ((0, 200, 255), (255, 160, 0), (0, 255, 120), (255, 0, 255))


# ---------------------------------------------------------------- pure logic

def build_calibration(pixels, ground, source_size, processed_size, rotate):
    """Calibration JSON dict from four clicked pixels and measured floor points."""
    if len(pixels) != 4 or len(ground) != 4:
        raise ValueError("Need exactly four pixels and four floor points")
    return {
        "description": "Measured with vision/calibrate.py on " + datetime.now().strftime("%Y-%m-%d %H:%M")
                       + ". Rows: far left, far right, near right, near left. Floor values are "
                         "[left_m, forward_m] from the robot turn centre.",
        "version": 1,
        "source_size": [int(v) for v in source_size],
        "processed_size": [int(v) for v in processed_size],
        "rotate": int(rotate),
        "valid_image_quad_px": [[int(round(x)), int(round(y))] for x, y in pixels],
        "ground_quad_left_forward_m": [[round(float(a), 4), round(float(b), 4)] for a, b in ground],
        "camera_offset_left_forward_m": [0, 0],
    }


def save_calibration(path: Path, data: dict) -> Calibration:
    """Validate with the real loader before replacing anything; back up the old file."""
    with tempfile.TemporaryDirectory() as folder:
        trial = Path(folder) / "calibration.json"
        trial.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        cal = Calibration.load(trial)  # raises ValueError with the reason
        if path.exists():
            backup = path.with_name(f"{path.stem}.{datetime.now():%Y%m%d-%H%M%S}.bak{path.suffix}")
            shutil.copy2(path, backup)
            print(f"Previous calibration kept as {backup}")
        shutil.copy2(trial, path)
    return cal


def pixel_to_floor(cal: Calibration, pixel):
    """[left_m, forward_m] under a pixel, or None above the horizon."""
    vector = cal.matrix @ np.array([pixel[0], pixel[1], 1.0])
    reference = cal.matrix[2] @ np.array([*cal.region[0], 1.0])
    if vector[2] * reference <= 0 or abs(vector[2]) < 1e-12:
        return None
    floor = vector[:2] / vector[2] + cal.offset
    return floor if floor[1] > 0 else None


def floor_to_pixel(cal: Calibration, floor):
    vector = cal.inverse @ np.array([*(np.asarray(floor) - cal.offset), 1.0])
    pixel = vector[:2] / vector[2]
    # Must map back onto the same side of the horizon.
    back = pixel_to_floor(cal, pixel)
    return pixel if back is not None and np.allclose(back, floor, atol=1e-6) else None


def parse_pair(text):
    parts = text.replace(",", " ").split()
    if len(parts) != 2:
        raise ValueError("Type two numbers: left forward (e.g. 0.47 1.10)")
    left, forward = map(float, parts)
    if not (np.isfinite(left) and np.isfinite(forward)) or forward <= 0 or abs(left) > 5 or forward > 10:
        raise ValueError("Forward must be positive and values in metres (e.g. 0.47 1.10, not 47 110)")
    return left, forward


# ---------------------------------------------------------------- drawing

def draw_label(image, text, origin, scale=.55, colour=(255, 255, 255)):
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def draw_magnifier(view, frame, cursor, zoom=5, radius=18):
    if cursor is None:
        return
    x, y = cursor
    h, w = frame.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return
    padded = cv2.copyMakeBorder(frame, radius, radius, radius, radius, cv2.BORDER_CONSTANT)
    crop = padded[y:y + 2 * radius + 1, x:x + 2 * radius + 1]
    big = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    c = radius * zoom + zoom // 2
    cv2.line(big, (c, 0), (c, big.shape[0] - 1), (0, 0, 255), 1)
    cv2.line(big, (0, c), (big.shape[1] - 1, c), (0, 0, 255), 1)
    size = big.shape[0]
    ox = w - size - 8 if x < w / 2 else 8
    top = 40  # below the status line
    view[top:top + size, ox:ox + size] = big
    cv2.rectangle(view, (ox, top), (ox + size, top + size), (255, 255, 255), 1)
    draw_label(view, f"pixel ({x}, {y})", (ox + 4, top + size + 18), .5)


def draw_grid(view, cal: Calibration):
    lefts = np.round(np.arange(-1.0, 1.0001, .1), 2)
    forwards = np.round(np.arange(.1, 2.5001, .1), 2)
    for left in lefts:
        line = [floor_to_pixel(cal, (left, f)) for f in np.linspace(.1, 2.5, 60)]
        pts = [p for p in line if p is not None and np.all(np.abs(p) < 1e4)]
        if len(pts) > 1:
            colour = (0, 220, 255) if left == 0 else (90, 90, 90)
            cv2.polylines(view, [np.rint(pts).astype(np.int32)], False, colour, 1, cv2.LINE_AA)
    for forward in forwards:
        line = [floor_to_pixel(cal, (l, forward)) for l in np.linspace(-1, 1, 60)]
        pts = [p for p in line if p is not None and np.all(np.abs(p) < 1e4)]
        if len(pts) > 1:
            strong = abs(forward * 2 - round(forward * 2)) < 1e-6  # every 0.5 m
            cv2.polylines(view, [np.rint(pts).astype(np.int32)], False,
                          (200, 200, 200) if strong else (90, 90, 90), 1, cv2.LINE_AA)
            if strong and forward <= 1.5:
                mid = floor_to_pixel(cal, (0, forward))
                if mid is not None and 0 <= mid[1] < view.shape[0]:
                    draw_label(view, f"{forward:.1f} m", (int(mid[0]) + 4, int(mid[1]) - 4), .45)
    cv2.polylines(view, [np.rint(cal.region).astype(np.int32)], True, (220, 160, 30), 2)


# ---------------------------------------------------------------- interactive

class Source:
    def __init__(self, args):
        self.args, self.capture, self.still = args, None, None
        if args.stream:
            from live_capture import LiveCapture
            self.capture = LiveCapture(args.stream, 8000, 10000)
        else:
            path = Path(args.source)
            self.still = cv2.imread(str(path))
            if self.still is None:
                self.capture = cv2.VideoCapture(str(path))
                if not self.capture.isOpened():
                    raise SystemExit(f"Cannot open {path}")
                self.capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)

    def read(self):
        """(raw, prepared) frame."""
        if self.still is not None:
            raw = self.still
        else:
            ok, raw = self.capture.read()
            if not ok:
                if self.args.stream:
                    raise SystemExit(self.capture.error or "Camera stream ended")
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, raw = self.capture.read()
                if not ok:
                    raise SystemExit("Cannot read video")
        return raw, prepare(raw, self.args)

    def release(self):
        if self.capture is not None:
            self.capture.release()


def run_window(source, state, render):
    """Shared event loop. render(view, frame) draws; returns False to finish."""
    cursor = [None]

    def mouse(event, x, y, *_):
        cursor[0] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            state.setdefault("clicks", []).append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["undo"] = True

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, mouse)
    frozen = None
    while True:
        raw, frame = source.read()  # keep consuming so the live stream stays fresh
        if frozen is None:
            state["raw"], state["frame"] = raw, frame
        shown = frozen if frozen is not None else frame
        view = shown.copy()
        state["cursor"] = cursor[0]
        if render(view, shown) is False:
            return True
        if frozen is not None:
            draw_label(view, "FROZEN (Space to resume)", (8, view.shape[0] - 10), .55, (0, 200, 255))
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(15) & 0xFF
        if key == ord(" "):
            frozen = None if frozen is not None else frame
        elif key in (8, 127):
            state["undo"] = True
        elif key in (ord("q"), ord("Q"), 27):
            return False


def collect_clicks(source):
    state = {"points": []}

    def render(view, frame):
        points = state["points"]
        if state.pop("undo", False) and points:
            removed = points.pop()
            print(f"Removed {ORDER[len(points)]} at {removed}")
        for click in state.pop("clicks", []):
            if len(points) < 4:
                points.append(click)
                print(f"{ORDER[len(points) - 1]:>10}: pixel {click}")
        for i, p in enumerate(points):
            cv2.drawMarker(view, p, COLOURS[i], cv2.MARKER_CROSS, 18, 2)
            draw_label(view, ORDER[i], (p[0] + 8, p[1] - 8), .5, COLOURS[i])
        if len(points) > 1:
            cv2.polylines(view, [np.array(points, np.int32)], len(points) == 4, (220, 160, 30), 1)
        if len(points) == 4:
            return False
        draw_label(view, f"Click the centre of the {ORDER[len(points)].upper()} cross "
                         f"({len(points) + 1}/4)", (8, 24), .65, COLOURS[len(points)])
        draw_magnifier(view, frame, state["cursor"])
        return True

    if not run_window(source, state, render):
        return None
    return state["points"], state["raw"].shape[1::-1], state["frame"].shape[1::-1]


def ask_ground(preset):
    if preset:
        values = [parse_pair(text) for text in preset]
        for name, (left, forward) in zip(ORDER, values):
            print(f"{name:>10}: left {left:+.3f} m, forward {forward:.3f} m")
        return values
    print("\nEnter each cross's floor position from the turn centre, in METRES,\n"
          "as: left forward   (left is + to the robot's left, - to its right)")
    values = []
    for name in ORDER:
        while True:
            try:
                values.append(parse_pair(input(f"  {name:>10}: ")))
                break
            except ValueError as exc:
                print(f"    {exc}")
    return values


def verify(source, cal: Calibration):
    print("\nVERIFY: hover over floor points you can measure with a tape measure and compare.\n"
          "The cyan line is straight ahead of the turn centre; grid squares are 10 cm. Q to finish.")
    state = {}

    def render(view, frame):
        state.pop("clicks", None)
        state.pop("undo", None)
        draw_grid(view, cal)
        cursor = state.get("cursor")
        if cursor is not None:
            floor = pixel_to_floor(cal, cursor)
            text = ("above the floor horizon" if floor is None else
                    f"left {floor[0]:+.3f} m   forward {floor[1]:.3f} m")
            inside = floor is not None and cal.contains(cursor)
            draw_label(view, text + ("" if inside or floor is None else "   (outside measured patch)"),
                       (8, 24), .65, (255, 255, 255) if inside else (0, 200, 255))
            cv2.drawMarker(view, cursor, (0, 0, 255), cv2.MARKER_CROSS, 14, 1)
            draw_magnifier(view, frame, cursor)
        return True

    run_window(source, state, render)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[1:]))
    parser.add_argument("source", nargs="?", help="image or video file instead of --stream")
    parser.add_argument("--stream", help="HTTP MJPEG URL, e.g. http://192.168.4.1/stream")
    parser.add_argument("--output", type=Path, default=HERE / "camera_calibration.json")
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0,
                        help="Must match the --rotate used for tape mode (default 0)")
    parser.add_argument("--max-width", type=int, default=960,
                        help="Must match the --max-width used for tape mode (default 960)")
    parser.add_argument("--ground", nargs=4, metavar="LEFT,FORWARD",
                        help="Skip the prompts: four 'left,forward' pairs in click order")
    parser.add_argument("--verify", action="store_true", help="Only check the existing --output file")
    args = parser.parse_args()
    if bool(args.source) == bool(args.stream):
        parser.error("Give exactly one of --stream or an image/video file")

    source = Source(args)
    try:
        if args.verify:
            cal = Calibration.load(args.output)
            raw, frame = source.read()
            if not cal.matches(raw.shape[1::-1], frame.shape[1::-1], args.rotate):
                print(f"WARNING: file expects {cal.source_size} -> {cal.processed_size}, rotate {cal.rotate}; "
                      f"camera gives {raw.shape[1::-1]} -> {frame.shape[1::-1]}, rotate {args.rotate}")
            verify(source, cal)
            return
        result = collect_clicks(source)
        if result is None:
            print("Cancelled; nothing saved.")
            return
        pixels, source_size, processed_size = result
        cv2.destroyAllWindows()
        ground = ask_ground(args.ground)
        data = build_calibration(pixels, ground, source_size, processed_size, args.rotate)
        try:
            cal = save_calibration(args.output, data)
        except ValueError as exc:
            print(f"\nNOT SAVED: {exc}\nCheck the click order and that each pair is [left, forward].")
            return
        print(f"\nSaved {args.output}")
        verify(source, cal)
    finally:
        source.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
