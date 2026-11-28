"""Interactive HSV / ROI tuner for tape mode. No motion is ever sent.

    python vision/tape_tune.py --stream http://192.168.4.1/stream
    python vision/tape_tune.py vision/footage/run1.mp4
    python vision/tape_tune.py snapshot.jpg

Drag the sliders until both strips are solid white in the mask and nothing
else is. Click on the tape in the left panel to centre the hue range on that
pixel. Space pauses a video, Q/Esc quits and prints the matching tape flags.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from tape import TapeSettings, detect_tape
from video_io import prepare

WINDOW = "Tape tuner | click tape to sample | Q quit"
SLIDERS = [("H low", 0, 179), ("H high", 1, 179), ("S low", 2, 255), ("S high", 3, 255),
           ("V low", 4, 255), ("V high", 5, 255), ("ROI top %", 6, 95), ("Near y %", 7, 99)]


def open_source(args):
    if args.stream:
        from live_capture import LiveCapture
        return LiveCapture(args.stream, 8000, 2000), None
    path = Path(args.source)
    image = cv2.imread(str(path)) if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp") else None
    if image is not None:
        return None, image
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SystemExit(f"Cannot open {path}")
    return capture, None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", nargs="?", help="image or video file")
    parser.add_argument("--stream", help="HTTP MJPEG URL, e.g. http://192.168.4.1/stream")
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0)
    parser.add_argument("--max-width", type=int, default=960)
    args = parser.parse_args()
    if bool(args.source) == bool(args.stream):
        parser.error("Give exactly one of a file or --stream")
    capture, still = open_source(args)

    cfg = TapeSettings()
    values = [cfg.hsv_low[0], cfg.hsv_high[0], cfg.hsv_low[1], cfg.hsv_high[1],
              cfg.hsv_low[2], cfg.hsv_high[2], round(cfg.roi_top * 100), round(cfg.near_y * 100)]
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    for (name, index, limit) in SLIDERS:
        cv2.createTrackbar(name, WINDOW, values[index], limit, lambda _: None)
    frame = None
    clicked = []
    cv2.setMouseCallback(WINDOW, lambda event, x, y, *_: clicked.append((x, y))
                         if event == cv2.EVENT_LBUTTONDOWN else None)
    paused = False
    while True:
        if still is not None:
            frame = prepare(still, args)
        elif not paused or frame is None:
            ok, raw = capture.read()
            if not ok:
                if args.stream:
                    raise SystemExit(capture.error)
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop recordings
                continue
            frame = prepare(raw, args)
        v = [cv2.getTrackbarPos(name, WINDOW) for name, _, _ in SLIDERS]
        if clicked:
            x, y = clicked.pop()
            if x < frame.shape[1]:
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                patch = hsv[max(0, y-2):y+3, max(0, x-2):x+3].reshape(-1, 3)
                h, s, val = np.median(patch, axis=0).astype(int)
                print(f"Sampled HSV at ({x},{y}): {h} {s} {val}")
                for name, value in (("H low", max(0, h-12)), ("H high", min(179, h+12)),
                                    ("S low", max(0, int(s*.45))), ("V low", max(0, int(val*.35)))):
                    cv2.setTrackbarPos(name, WINDOW, value)
                continue
        try:
            cfg = replace(TapeSettings(), hsv_low=(v[0], v[2], v[4]), hsv_high=(v[1], v[3], v[5]),
                          roi_top=v[6] / 100, near_y=max(v[7], v[6] + 1) / 100)
        except ValueError:
            cfg = None
        overlay = frame.copy()
        mask = np.zeros(frame.shape[:2], np.uint8)
        status = "invalid slider range"
        if cfg is not None:
            route = detect_tape(frame, cfg)
            mask, status = route.mask, route.status
            overlay[route.selected != 0] = (0, 200, 0)
            if route.points:
                cv2.polylines(overlay, [np.rint(route.points).astype(np.int32)], False, (0, 255, 255), 2)
            for fraction in (cfg.roi_top, cfg.near_y):
                y = int(fraction * frame.shape[0])
                cv2.line(overlay, (0, y), (frame.shape[1]-1, y), (150, 150, 150), 1)
        cv2.putText(overlay, status, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 3)
        cv2.putText(overlay, status, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
        cv2.imshow(WINDOW, np.hstack((frame, overlay, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))))
        key = cv2.waitKey(30) & 0xFF
        if key == ord(" "):
            paused = not paused
        if key in (ord("q"), ord("Q"), 27):
            break
    if capture is not None:
        capture.release()
    cv2.destroyAllWindows()
    if cfg is not None:
        print("Tape flags:\n  --tape-hsv-low {} {} {} --tape-hsv-high {} {} {} --roi-top {:.2f} --tape-near-y {:.2f}"
              .format(*cfg.hsv_low, *cfg.hsv_high, cfg.roi_top, cfg.near_y))


if __name__ == "__main__":
    main()
