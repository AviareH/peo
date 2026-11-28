"""Synthetic, camera-like benchmark for blue-tape detection and step planning.

Renders the course's 90 cm corridor (two 48 mm blue painter's-tape strips,
straights and square 90 degree corners) on a textured floor through the
mounted camera's homography, then degrades it the way the ESP32 feed does
(sensor noise, uneven light, shadows, glare, colour cast, JPEG). Ground truth
is known, so detection and planning can be compared before/after a change
without the robot. Results are synthetic; confirm any tuning on real footage.

    python vision/tape_benchmark.py                  # summary table
    python vision/tape_benchmark.py --save out_dir   # also write sample frames
"""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from tape import TapeSettings, detect_tape
from tape_geometry import Calibration, StepLimits
from tape_proposal import Proposal, propose

HERE = Path(__file__).resolve().parent
TAPE_WIDTH_M = .048     # 1.88 in painter's tape
HALF_LANE_M = .45       # course diagram: 90 cm track width between tape
SIZE = (640, 480)


def course(offset, heading, corner_at=None, corner_dir=0):
    """Centreline polyline [left, forward] in robot coordinates."""
    c, s = math.cos(heading), math.sin(heading)
    if corner_at is None:
        local = [(0, -1), (0, 8)]
    else:
        local = [(0, -1), (0, corner_at), (corner_dir * 6, corner_at)]
    return np.array([(offset + x * c - y * s, x * s + y * c) for x, y in local])


def corridor_masks(points, ground):
    """Union of per-segment rectangles extended at joints gives square corners."""
    inner = np.zeros(ground.shape[:-1], bool)
    outer = np.zeros_like(inner)
    for a, b in zip(points[:-1], points[1:]):
        length = np.linalg.norm(b - a)
        d = (b - a) / length
        rel = ground - a
        along = rel @ d
        across = rel @ np.array([d[1], -d[0]])
        for mask, half in ((inner, HALF_LANE_M), (outer, HALF_LANE_M + TAPE_WIDTH_M)):
            mask |= (np.abs(across) <= half) & (along >= -half) & (along <= length + half)
    return inner, outer


def render(cal, points, rng, degrade):
    width, height = SIZE
    yy, xx = np.mgrid[:height, :width].astype(np.float64)
    vec = np.stack((xx, yy, np.ones_like(xx)), -1) @ cal.matrix.T
    sign = np.sign((np.column_stack((cal.region, np.ones(4))) @ cal.matrix[2])[0])
    floor_px = sign * vec[..., 2] > 1e-9 * np.abs(vec[..., 2]).max()
    with np.errstate(divide="ignore", invalid="ignore"):
        ground = vec[..., :2] / vec[..., 2:] + cal.offset
    floor_px &= (ground[..., 1] > 0) & (ground[..., 1] < 8)
    ground = np.where(floor_px[..., None], ground, 0)
    inner, outer = corridor_masks(points, ground)
    tape = ((outer & ~inner & floor_px) * 255).astype(np.uint8)
    tape = cv2.GaussianBlur(tape, (3, 3), 0)

    floor = np.empty((height, width, 3), np.float32)
    floor[:] = np.array([128, 132, 130], np.float32) + rng.normal(0, 6, 3)  # grey concrete
    texture = cv2.GaussianBlur(rng.normal(0, 1, (height, width)).astype(np.float32), (0, 0), 2.5)
    floor += texture[..., None] * 22
    floor[~floor_px] = (70, 75, 85)
    tape_colour = np.array([200, 120, 40], np.float32) + rng.normal(0, 10, 3)  # BGR painter's blue
    alpha = (tape / 255.)[..., None]
    image = floor * (1 - alpha) + tape_colour * alpha
    if degrade:
        light = .70 + .45 * (yy / height) - ((xx - width / 2) / width) ** 2
        image *= (light * rng.uniform(.6, 1.15))[..., None]
        if rng.random() < .6:  # soft shadow band
            angle = rng.uniform(-.6, .6)
            band = np.abs((xx - width / 2) * math.sin(angle) + (yy - rng.uniform(300, 440)) * math.cos(angle))
            image *= (1 - .45 * np.exp(-(band / rng.uniform(25, 60)) ** 2))[..., None]
        if rng.random() < .5:  # ceiling-light glare on the polished floor
            cx, cy = rng.uniform(100, 540), rng.uniform(300, 420)
            glare = (.7 * np.exp(-(((xx - cx) / 80) ** 2 + ((yy - cy) / 30) ** 2)))[..., None]
            image = image * (1 - glare) + 245 * glare
        image *= np.array([rng.uniform(.88, 1.15), 1, rng.uniform(.88, 1.1)], np.float32)
        image += rng.normal(0, 7, image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)
    _, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 50 if degrade else 90])
    return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)


def distance_to_centreline(points, xy):
    best = np.inf
    for a, b in zip(points[:-1], points[1:]):
        d = b - a
        t = np.clip((xy - a) @ d / (d @ d), 0, 1)
        best = min(best, float(np.linalg.norm(a + t * d - xy)))
    return best


SCENES = [dict(offset=o, heading=math.radians(h)) for o, h in
          [(0, 0), (.15, 0), (-.15, 0), (0, 12), (0, -12), (.10, -8), (-.10, 8)]] + [
          dict(offset=o, heading=0, corner_at=d, corner_dir=s) for o, d, s in
          [(0, 1.3, 1), (0, 1.3, -1), (0, 1.0, 1), (0, 1.0, -1), (.10, 1.6, -1), (-.10, 1.6, 1)]]


def evaluate(cal, cfg, limits, seeds, degrade, save=None):
    stats = dict(frames=0, tracked=0, moved=0, safe=0, centre_err=[], reasons={})
    for seed in range(seeds):
        for i, scene in enumerate(SCENES):
            rng = np.random.default_rng(1000 * seed + i)
            points = course(**scene)
            frame = render(cal, points, rng, degrade)
            if save is not None and seed == 0:
                cv2.imwrite(str(save / f"{'deg' if degrade else 'clean'}_{i:02d}.jpg"), frame)
            route = detect_tape(frame, cfg)
            stats["frames"] += 1
            if route.status == "tracked":
                stats["tracked"] += 1
                # Average the two edges on the floor, as the planner does.
                for a, b in zip(route.left_edge, route.right_edge):
                    if cal.contains(a) and cal.contains(b):
                        g = np.column_stack(((a, b), np.ones(2))) @ cal.matrix.T
                        mid = (g[:, :2] / g[:, 2:]).mean(axis=0) + cal.offset
                        stats["centre_err"].append(distance_to_centreline(points, mid))
            result = propose(Proposal("b", 0, 0., 1e9, "valid"), route, cal, limits)
            stats["reasons"][result.reason] = stats["reasons"].get(result.reason, 0) + 1
            if result.status == "PROPOSED":
                stats["moved"] += 1
                heading, end = 0., np.zeros(2)
                for action in result.actions:
                    if action.kind == "TURN":
                        heading += action.angle_rad
                    else:
                        end = end + action.distance_m * np.array([math.sin(heading), math.cos(heading)])
                # Safe: the move ends inside the lane with 15 cm to spare from the tape.
                if distance_to_centreline(points, end) <= HALF_LANE_M - .15:
                    stats["safe"] += 1
    return stats


def summary(name, s):
    ce = np.array(s["centre_err"]) * 1000
    reasons = ", ".join(f"{k}:{v}" for k, v in sorted(s["reasons"].items(), key=lambda kv: -kv[1]))
    nan = float("nan")
    print(f"{name:<9} tracked {s['tracked']:>3}/{s['frames']}  moves {s['moved']:>3}/{s['frames']} "
          f"(safe {s['safe']}/{s['moved']})  centreline err mm mean "
          f"{ce.mean() if len(ce) else nan:5.1f} p95 {np.percentile(ce, 95) if len(ce) else nan:5.1f}"
          f"\n          {reasons}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--calibration", type=Path, default=HERE / "camera_calibration.json")
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--max-step-m", type=float, default=.30, help="0.30 matches live actuation")
    parser.add_argument("--calibration-margin", type=float, default=0.)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    cal = Calibration.load(args.calibration).expanded(args.calibration_margin)
    limits = StepLimits(max_step_m=args.max_step_m)
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    for degrade in (False, True):
        summary("degraded" if degrade else "clean",
                evaluate(cal, TapeSettings(), limits, args.seeds, degrade, args.save))


if __name__ == "__main__":
    main()
