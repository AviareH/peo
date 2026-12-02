"""Top-down (ground-plane) lane and corner planner for the rectilinear tape course.

The course is a 90 cm corridor between blue tape strips made of straights and
square 90 degree corners. With a low camera, the first ~0.6 m of floor is
hidden, so near a corner the image often shows a single side line, the line
crossing in front, or only the bend. Instead of interpreting the image, this
module projects the tape mask onto the floor with the camera calibration,
finds straight tape segments in metres, and plans there:

* lane heading: the course's two perpendicular directions are estimated from
  all segments; the lane direction is the one the robot is following,
* lane centre: midway between the two side lines, or 45 cm in from the one
  that is visible,
* corner: a tape line crossing the lane ahead. The open side is where that
  line extends further or where a side line stops early. Drive to the pivot
  point (half a lane before the crossing line), then turn in place toward the
  open side until the new lane is straight ahead.

Robot coordinates are [left_m, forward_m] from the turn centre; angles are
radians, positive to the left, measured from straight ahead.
"""

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from tape import TapeSettings, _color_masks
from tape_geometry import Calibration, StepLimits
from tape_proposal import Drive, Turn
from obstacles import (ObstacleDetector, ObstacleSettings, corridor_overlap, drive_clearance,
                       lane_detour, turn_is_clear)
from navigation import AvoidanceStateMachine


@dataclass(frozen=True)
class GroundSettings:
    lane_width_m: float = .90      # inside edge to inside edge (course diagram)
    tape_width_m: float = .048     # 1.88 in painter's tape
    resolution_m: float = .01      # bird's-eye map cell size
    max_forward_m: float = 1.8     # projection gets too coarse further away
    max_lateral_m: float = 1.2
    min_segment_m: float = .15
    aim_m: float = .80             # follow: aim at the lane centre this far ahead
    commit_m: float = .08          # pivot this close counts as reached
    drive_heading_rad: float = math.radians(15)  # turn in place above this error
    corner_memory_frames: int = 15
    # The crossing line drops into the camera's blind zone just before the
    # pivot. If it was last seen with the pivot this close, start the turn.
    blind_pivot_m: float = .30
    # A covered or badly blurred lens: Laplacian variance of a 160x120 grey
    # copy. Recorded runs: 236+ when clear, under ~105 with a finger over it.
    min_sharpness: float = 150.
    min_evidence_m: float = .30    # total tape length needed to choose a heading
    lock_direction_m: float = .45  # corner direction no longer changes with the pivot this close
    # Widest patch kept as tape, in metres at its distance. Tape is 4.8 cm; seen along
    # its length or blurred it looks a little wider. Glare from ceiling lights is a
    # broad blob and is dropped.
    max_tape_thickness_m: float = .12

    def __post_init__(self):
        if not (0 < self.tape_width_m < self.lane_width_m and 0 < self.resolution_m <= .05
                and self.max_forward_m > .3 and self.max_lateral_m > self.lane_width_m / 2
                and 0 < self.min_segment_m < 1 and self.aim_m > 0 and self.commit_m >= 0
                and 0 < self.drive_heading_rad < math.pi / 2 and self.corner_memory_frames >= 0
                and 0 <= self.blind_pivot_m < 1 and self.min_sharpness >= 0
                and self.min_evidence_m >= 0):
            raise ValueError("Invalid ground planner settings")


@dataclass(frozen=True)
class Segment:
    a: tuple[float, float]        # [left, forward] metres
    b: tuple[float, float]
    angle: float                  # direction from straight ahead, folded to (-pi/2, pi/2]

    @property
    def length(self):
        return math.dist(self.a, self.b)


@dataclass
class GroundRoute:
    status: str
    mask: np.ndarray                          # image-space tape mask
    birdseye: np.ndarray | None = None        # top-down tape map (uint8)
    segments: tuple[Segment, ...] = ()
    heading: float | None = None              # lane direction relative to the robot
    centre: float | None = None               # lane centre lateral offset (metres, + left)
    sides: tuple[float | None, float | None] = (None, None)  # inner edge offsets, left/right
    cross_ahead: float | None = None          # distance along the lane to the crossing line's inner edge
    turn_dir: int = 0                         # +1 left, -1 right, 0 unknown/none
    mode: str = "none"                        # follow, approach, turn, lost
    target: tuple[float, float] | None = None # robot-frame target of the drive
    actions: tuple = ()
    reason: str = ""
    obstacles: object = None                  # ObstacleView when obstacle avoidance is on
    obstacle_status: str = "off"              # off, clear, detour, blocked
    detour: float | None = None               # lateral offset driven to get round an obstacle
    avoidance_state: str = "CLEAR"
    avoidance_initial_offset: float | None = None
    avoidance_target: float | None = None
    avoidance_side: int = 0


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _fold(angle):
    """Fold a line direction to (-pi/2, pi/2]."""
    angle = _wrap(angle)
    if angle <= -math.pi / 2:
        angle += math.pi
    elif angle > math.pi / 2:
        angle -= math.pi
    return angle


class Projector:
    """Image <-> bird's-eye map <-> robot floor coordinates for one calibration."""

    def __init__(self, cal: Calibration, cfg: GroundSettings):
        self.cal, self.cfg = cal, cfg
        r = cfg.resolution_m
        self.size = (int(round(2 * cfg.max_lateral_m / r)), int(round(cfg.max_forward_m / r)))
        to_map = np.array([[-1 / r, 0, cfg.max_lateral_m / r], [0, -1 / r, cfg.max_forward_m / r], [0, 0, 1]])
        offset = np.array([[1, 0, cal.offset[0]], [0, 1, cal.offset[1]], [0, 0, 1]])
        self.image_to_map = to_map @ offset @ cal.matrix
        self._horizon = None

    def floor_mask(self, shape):
        """Image pixels that look at the floor (below the projection horizon)."""
        if self._horizon is None or self._horizon.shape != shape:
            ys, xs = np.mgrid[:shape[0], :shape[1]]
            m = self.cal.matrix
            w = m[2, 0] * xs + m[2, 1] * ys + m[2, 2]
            ref = m[2] @ np.array([*self.cal.region[0], 1.0])
            self._horizon = (w * ref > 0)
        return self._horizon

    def tape_px(self, shape):
        """Image width in pixels of a strip of tape lying across the view, per image row."""
        if getattr(self, "_tape_px", None) is None or self._tape_px[0] != shape:
            h, w = shape[:2]
            rows = np.arange(h, dtype=float)
            a = np.column_stack((np.full(h, w / 2 - 20), rows, np.ones(h))) @ self.cal.matrix.T
            b = np.column_stack((np.full(h, w / 2 + 20), rows, np.ones(h))) @ self.cal.matrix.T
            with np.errstate(divide="ignore", invalid="ignore"):
                metres = np.linalg.norm(a[:, :2] / a[:, 2:] - b[:, :2] / b[:, 2:], axis=1) / 40
                px = self.cfg.tape_width_m / metres
            px = np.where(np.isfinite(px) & (px > 0), px, 1.)
            self._tape_px = (shape, px)
        return self._tape_px[1]

    def birdseye(self, mask):
        floor = np.where(self.floor_mask(mask.shape), mask, 0).astype(np.uint8)
        return cv2.warpPerspective(floor, self.image_to_map, self.size, flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def map_to_robot(self, points):
        p = np.asarray(points, float).reshape(-1, 2)
        r = self.cfg.resolution_m
        return np.column_stack((self.cfg.max_lateral_m - p[:, 0] * r, self.cfg.max_forward_m - p[:, 1] * r))

    def robot_to_map(self, points):
        p = np.asarray(points, float).reshape(-1, 2)
        r = self.cfg.resolution_m
        return np.column_stack(((self.cfg.max_lateral_m - p[:, 0]) / r, (self.cfg.max_forward_m - p[:, 1]) / r))

    def robot_to_image(self, point):
        """Image pixel of a floor point, or None if it is behind the camera."""
        v = self.cal.inverse @ np.array([*(np.asarray(point, float) - self.cal.offset), 1.0])
        if abs(v[2]) < 1e-12:
            return None
        pixel = v[:2] / v[2]
        back = self.cal.matrix @ np.array([*pixel, 1.0])
        ref = self.cal.matrix[2] @ np.array([*self.cal.region[0], 1.0])
        return tuple(map(float, pixel)) if back[2] * ref > 0 else None


def tape_mask(frame, tape: TapeSettings):
    """Blue tape pixels in the whole frame, with the same filtering as tape mode."""
    size = int(tape.denoise * frame.shape[1]) | 1
    source = cv2.medianBlur(frame, size) if size >= 3 else frame
    raw, _ = _color_masks(cv2.cvtColor(source, cv2.COLOR_BGR2HSV), tape)
    top = int(tape.roi_top * len(raw))
    raw[:top] = 0
    # Drop isolated specks; tape strips are several pixels wide.
    return cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def drop_thick_blobs(mask, tape_px, cfg: GroundSettings):
    """Remove image patches far wider than tape at their distance.

    Glare from ceiling lights on a shiny floor can look bluish and pass the
    tape colour test. In the top-down map it becomes long fake lines pointing
    away from the camera (a run on 2026-11-29 turned back and forth at a
    corner because of one). In the image it is a broad blob, while 48 mm tape
    is only `tape_px[row]` pixels wide at each row, so anything whose widest
    inscribed circle is much larger than that is not tape.
    """
    if not mask.any():
        return mask
    radius = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
    limit = cfg.max_tape_thickness_m / cfg.tape_width_m * tape_px[:, None] / 2
    core = radius > np.maximum(limit, 3)
    if not core.any():
        return mask
    # Remove the thick part and its rim, but keep thin tape that happens to touch it.
    out = mask.copy()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
    for i in range(1, count):
        reach = int(np.ceil(radius[labels == i].max())) + 2
        x, y, w, h = stats[i, :4]
        x0, y0 = max(0, x - reach), max(0, y - reach)
        x1, y1 = min(mask.shape[1], x + w + reach), min(mask.shape[0], y + h + reach)
        blob = (labels[y0:y1, x0:x1] == i).astype(np.uint8)
        grown = cv2.dilate(blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1)))
        out[y0:y1, x0:x1][grown > 0] = 0
    return out


def extract_segments(bev, projector: Projector, cfg: GroundSettings):
    """Straight tape segments in robot metres, merged from Hough fragments."""
    min_px = max(3, int(cfg.min_segment_m / cfg.resolution_m * .6))
    lines = cv2.HoughLinesP(bev, 1, np.pi / 180, max(10, min_px), minLineLength=min_px,
                            maxLineGap=max(2, int(.08 / cfg.resolution_m)))
    if lines is None:
        return ()
    lines = lines.reshape(-1, 4).astype(float)
    a = projector.map_to_robot(lines[:, :2])
    b = projector.map_to_robot(lines[:, 2:])
    delta = b - a
    lengths = np.hypot(delta[:, 0], delta[:, 1])
    order = np.argsort(-lengths)
    clusters = []  # each: [angle, offset, weight, list of endpoints]
    for i in order:
        if lengths[i] <= 0:
            continue
        angle = _fold(math.atan2(delta[i, 0], delta[i, 1]))
        for cluster in clusters:
            diff = abs(_fold(angle - cluster["angle"]))
            if diff > math.radians(10):
                continue
            direction = np.array([math.sin(cluster["angle"]), math.cos(cluster["angle"])])
            normal = np.array([direction[1], -direction[0]])
            offsets = np.array([a[i] @ normal, b[i] @ normal])
            if np.abs(offsets - cluster["offset"]).max() > max(.05, cfg.tape_width_m):
                continue
            along = np.array([a[i] @ direction, b[i] @ direction])
            if along.min() > cluster["hi"] + .15 or along.max() < cluster["lo"] - .15:
                continue
            w = lengths[i]
            # Length-weighted mean of line directions (doubled-angle average).
            vec = (cluster["vec"] + w * np.array([math.cos(2 * angle), math.sin(2 * angle)]))
            cluster.update(vec=vec, angle=_fold(math.atan2(vec[1], vec[0]) / 2),
                           offset=(cluster["offset"] * cluster["w"] + offsets.mean() * w) / (cluster["w"] + w),
                           w=cluster["w"] + w, points=cluster["points"] + [a[i], b[i]])
            # Re-measure from the points: averaging can flip the angle across
            # +-90 degrees, which reverses the normal the offset was measured on.
            d2 = np.array([math.sin(cluster["angle"]), math.cos(cluster["angle"])])
            n2 = np.array([d2[1], -d2[0]])
            pts = np.asarray(cluster["points"])
            along = pts @ d2
            cluster.update(lo=along.min(), hi=along.max(), offset=float((pts @ n2).mean()))
            break
        else:
            direction = np.array([math.sin(angle), math.cos(angle)])
            normal = np.array([direction[1], -direction[0]])
            along = np.array([a[i] @ direction, b[i] @ direction])
            clusters.append(dict(angle=angle, offset=float(np.mean([a[i] @ normal, b[i] @ normal])),
                                 w=lengths[i], vec=lengths[i] * np.array([math.cos(2 * angle), math.sin(2 * angle)]),
                                 points=[a[i], b[i]], lo=along.min(), hi=along.max()))
    segments = []
    for c in clusters:
        if c["hi"] - c["lo"] < cfg.min_segment_m:
            continue
        d = np.array([math.sin(c["angle"]), math.cos(c["angle"])])
        n = np.array([d[1], -d[0]])
        p, q = c["offset"] * n + c["lo"] * d, c["offset"] * n + c["hi"] * d
        segments.append(Segment(tuple(map(float, p)), tuple(map(float, q)), c["angle"]))
    return tuple(segments)


def sharpness(frame):
    """Detail in the picture; very low when the lens is covered or smeared."""
    grey = cv2.cvtColor(cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def inside_course(points, segments, heading=None, extend_m=.05, side_extend_m=1.0):
    """Drop points seen through a tape line: walls, furniture and posts outside the course.

    A point is outside when the straight line from the robot to it crosses a
    tape segment. Segments are lengthened a little; side lines (along the lane
    heading) a lot, because the camera does not see the tape beside the robot
    and sight lines to a wall beside the lane pass through that blind part.
    Points with no tape in between, including remembered ones, are kept.
    """
    if points is None or not len(points) or not segments:
        return points
    p = np.asarray(points, float)
    a = np.array([s.a for s in segments], float)
    b = np.array([s.b for s in segments], float)
    d = b - a
    length = np.linalg.norm(d, axis=1, keepdims=True)
    unit = d / np.maximum(length, 1e-9)
    extend = np.full((len(segments), 1), extend_m)
    if heading is not None:
        along = np.array([abs(_fold(s.angle - heading)) < math.radians(20) for s in segments])
        extend[along] = side_extend_m
    a, b = a - extend * unit, b + extend * unit
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    # Robot at the origin to each point (rows) against each tape segment (columns).
    r = p[:, None, :]
    s = (b - a)[None, :, :]
    denom = cross(r, s)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cross(a[None], s) / denom          # along robot -> point
        u = cross(a[None], r) / denom          # along the tape segment
    blocked = (np.abs(denom) > 1e-12) & (t > 0) & (t < 1) & (u >= 0) & (u <= 1)
    return p[~blocked.any(1)]


def course_axis(segments):
    """Dominant direction of a square-cornered layout, modulo 90 degrees, in (-pi/4, pi/4]."""
    if not segments:
        return None
    vec = sum(s.length * np.array([math.cos(4 * s.angle), math.sin(4 * s.angle)]) for s in segments)
    if np.hypot(*vec) < 1e-9:
        return None
    axis = math.atan2(vec[1], vec[0]) / 4
    return axis - math.pi / 2 if axis > math.pi / 4 else axis


@dataclass
class GroundPlanner:
    """Per-frame planner with a little memory for corners. Never sends motion itself."""
    cfg: GroundSettings = field(default_factory=GroundSettings)
    obstacles: ObstacleSettings | None = None  # None: no obstacle detection (tape only)
    mirrored_return: bool = False              # exact command replay is available in continuous servo mode
    heading: float | None = field(default=None, init=False)   # tracked lane heading (robot-relative)
    corner_dir: int = field(default=0, init=False)
    corner_vote: float = field(default=0.0, init=False)  # accumulated open-side evidence, + left
    corner_pivot: float | None = field(default=None, init=False)
    corner_age: int = field(default=0, init=False)
    turning: bool = field(default=False, init=False)
    _projector: Projector | None = field(default=None, init=False, repr=False)
    _cal_id: int | None = field(default=None, init=False, repr=False)
    _detector: ObstacleDetector | None = field(default=None, init=False, repr=False)
    _side: int = field(default=0, init=False, repr=False)    # side of the current detour
    _avoidance: AvoidanceStateMachine = field(default_factory=AvoidanceStateMachine, init=False, repr=False)

    def __post_init__(self):
        if self.obstacles is not None:
            self._detector = ObstacleDetector(self.obstacles)

    def _obstacle_points(self, route):
        view = route.obstacles
        return None if view is None else view.points

    def _turn_clear(self, route):
        points = self._obstacle_points(route)
        return points is None or turn_is_clear(points, self.obstacles)

    def reset(self):
        self.heading, self.corner_dir, self.corner_pivot, self.corner_age = None, 0, None, 0
        self.corner_vote, self.turning = 0.0, False
        self._avoidance.reset()
        self._side = 0

    def complete_avoidance_return(self):
        self._avoidance.complete_return()

    def update(self, frame, cal: Calibration | None, tape: TapeSettings, limits: StepLimits) -> GroundRoute:
        mask = tape_mask(frame, tape)
        if sharpness(frame) < self.cfg.min_sharpness:
            # Keep corner memory so a brief cover does not lose the plan, but never move blind.
            return GroundRoute("camera_blocked", mask, mode="lost", reason="camera_blocked")
        if cal is None:
            self.reset()
            return GroundRoute("calibration_required", mask, mode="lost", reason="calibration_required")
        if self._projector is None or self._cal_id != id(cal):
            self._projector, self._cal_id = Projector(cal, self.cfg), id(cal)
        mask = drop_thick_blobs(mask, self._projector.tape_px(mask.shape), self.cfg)
        bev = self._projector.birdseye(mask)
        segments = extract_segments(bev, self._projector, self.cfg)
        route = GroundRoute("tracked", mask, bev, segments)
        if self._detector is not None:
            route.obstacles = self._detector.update(frame, mask, self._projector, segments)
            route.obstacle_status = "clear"
        return self._plan(route, limits)

    # ------------------------------------------------------------------ planning

    def _choose_heading(self, segments):
        axis = course_axis(segments)
        if axis is None:
            return None
        candidates = [_wrap(axis + k * math.pi / 2) for k in range(-2, 3)]
        reference = self.heading if self.heading is not None else 0.0
        best = min(candidates, key=lambda h: abs(_wrap(h - reference)))
        if self.heading is not None and abs(_wrap(best - reference)) > math.radians(44):
            # Lost track of the lane direction; fall back to the one ahead.
            best = min(candidates, key=abs)
        return best

    def _plan(self, route: GroundRoute, limits: StepLimits) -> GroundRoute:
        cfg = self.cfg
        half = cfg.lane_width_m / 2
        segments = route.segments
        if sum(s.length for s in segments) < cfg.min_evidence_m:
            return self._no_lines(route, limits)
        heading = self._choose_heading(segments)
        if heading is None:
            return self._no_lines(route, limits)
        if self.corner_dir and not self.turning and -self.corner_dir * heading > math.radians(45):
            # Already rotated more than halfway into a known corner (e.g. turned
            # early): the new lane is now the nearer one, so follow it.
            heading = _wrap(heading + self.corner_dir * math.pi / 2)
            self.turning, self.heading, self.corner_pivot = True, heading, None
        d = np.array([math.sin(heading), math.cos(heading)])
        n = np.array([d[1], -d[0]])  # lateral, + left of the lane direction
        along, cross = [], []
        for s in segments:
            rel = abs(_fold(s.angle - heading))
            u = np.array([np.asarray(s.a) @ n, np.asarray(s.b) @ n])
            v = np.array([np.asarray(s.a) @ d, np.asarray(s.b) @ d])
            if rel < math.radians(20):
                along.append((u.mean(), v.min(), v.max(), s.length))
            elif rel > math.radians(70):
                cross.append((v.mean(), u.min(), u.max(), s.length))
        # Side lines: the nearest line on each side that starts near the robot.
        # A line that only begins far ahead belongs to the next corner.
        near = [x for x in along if x[1] < .9]
        left = min((x for x in near if x[0] > .05), key=lambda x: x[0], default=None)
        right = max((x for x in near if x[0] < -.05), key=lambda x: x[0], default=None)
        tw = cfg.tape_width_m / 2
        left_in = left[0] - tw if left else None
        right_in = right[0] + tw if right else None
        if left_in is not None and right_in is not None and abs(left_in - right_in - cfg.lane_width_m) < .25:
            centre = (left_in + right_in) / 2
        elif left_in is not None and (right_in is None or left[3] > right[3] + .05 or
                                      (abs(left[3] - right[3]) <= .05 and left_in < -right_in)):
            # Two lines that do not make a 90 cm lane: trust the one with more
            # measured tape. Short pieces at the frame edge are the most bent by
            # the lens, which the four-point calibration does not correct.
            centre = left_in - half
        elif right_in is not None:
            centre = right_in + half
        else:
            centre = 0.0
        route.heading, route.centre, route.sides = heading, centre, (left_in, right_in)

        # A crossing line ahead that spans the lane centre marks a corner.
        ahead = [c for c in cross if c[0] > 0 and c[1] - .15 <= centre <= c[2] + .15]
        crossing = min(ahead, key=lambda c: c[0], default=None)
        if crossing is not None:
            cross_in = crossing[0] - tw
            route.cross_ahead = cross_in
            pivot = cross_in - half
            # Close to the pivot only the crossing line is left in view, so the evidence
            # for the open side fades. A direction decided further out is kept from here
            # on (a live run forgot a clear right turn 15 cm from the pivot and stopped).
            locked = self.corner_dir and pivot <= cfg.lock_direction_m
            if not self.turning and not locked:  # mid-turn, old lines look like corners
                # Accumulate evidence over frames so a changing viewpoint
                # cannot flip a direction that was already clear.
                self.corner_vote = float(np.clip(.85 * self.corner_vote +
                                                 self._open_side(crossing, centre, along, cross_in),
                                                 -8, 8))
                if abs(self.corner_vote) >= 1.5:
                    self.corner_dir = int(np.sign(self.corner_vote))
                elif abs(self.corner_vote) < .5:
                    self.corner_dir = 0
            if self.corner_dir and not self.turning:
                self.corner_pivot, self.corner_age = pivot, 0
            route.turn_dir = self.corner_dir
            if self.turning:
                pass  # mid-turn, the crossing line is the new lane's side
            elif not self.corner_dir:
                if pivot <= limits.max_step_m:
                    route.mode = "lost"
                    return self._stop(route, "corner_direction_unknown")
            elif pivot <= cfg.commit_m:
                return self._commit_turn(route, heading, limits)
            else:
                return self._approach(route, heading, centre, pivot, limits)
        elif self.corner_dir and not self.turning:
            self.corner_age += 1
            # The crossing line has slipped into the blind zone just before the pivot.
            if self.corner_pivot is not None and self.corner_pivot <= cfg.blind_pivot_m \
                    and self.corner_age <= cfg.corner_memory_frames:
                return self._commit_turn(route, heading, limits)
            if self.corner_age > cfg.corner_memory_frames:
                self.corner_dir, self.corner_pivot, self.corner_vote = 0, None, 0.0
        route.turn_dir = route.turn_dir or self.corner_dir
        return self._follow(route, heading, centre, limits)

    def _open_side(self, crossing, centre, along, cross_in):
        """Open-side evidence for this frame: positive opens left, negative right."""
        half = self.cfg.lane_width_m / 2
        _, lo, hi, _ = crossing
        score = 0.0
        for u, v_min, v_max, _ in along:
            side = 1 if u > centre else -1
            if abs(u - centre) > half + .35:
                continue  # a neighbouring lane
            if v_min < cross_in - .30 and v_max >= cross_in - .15:
                score -= 2 * side  # comes along our lane into the crossing: the outside of the corner
            elif v_min < cross_in - .30 and v_max < cross_in - .35:
                score += side      # stops short of it: the inside of the corner (or out of view)
            elif v_min >= cross_in - .15:
                score += side      # starts at the crossing and runs away: the next corner, past the open side
        # The camera's field of view clips the crossing line, so its reach only
        # counts when one end clearly stops at the lane edge and the other goes on.
        reach_left, reach_right = hi - centre, centre - lo
        if reach_left < half + .15 and reach_right > half + .30:
            score -= 1
        elif reach_right < half + .15 and reach_left > half + .30:
            score += 1
        return float(np.clip(score, -3, 3))

    def _commit_turn(self, route, heading, limits):
        self.turning = True
        self.heading = _wrap(heading + self.corner_dir * math.pi / 2)
        route.heading = self.heading
        self.corner_pivot = None
        return self._turn(route, self.heading, limits, "corner_turn")

    def _approach(self, route, heading, centre, pivot, limits):
        self.heading = heading
        d = np.array([math.sin(heading), math.cos(heading)])
        n = np.array([d[1], -d[0]])
        target = centre * n + pivot * d
        route.mode = "approach"
        return self._drive_to(route, target, limits, "corner_approach", heading)

    def _follow(self, route, heading, centre, limits):
        self.heading = heading
        if self.turning and abs(heading) > math.radians(100):
            # The view rotated the other way (wrong guess or manual move): start over.
            self.turning, self.corner_dir, self.corner_pivot, self.corner_vote = False, 0, None, 0.0
            self.heading = None
            return self._stop(route, "corner_turn_abandoned")
        if self.turning:
            if abs(heading) > limits.deadband_rad + math.radians(3):
                return self._turn(route, heading, limits, "corner_turn")
            self.turning = False
            self.corner_dir, self.corner_pivot, self.corner_vote = 0, None, 0.0
        d = np.array([math.sin(heading), math.cos(heading)])
        n = np.array([d[1], -d[0]])
        if self.obstacles is not None and route.obstacles is not None:
            inside = inside_course(route.obstacles.points, route.segments, heading)
            d, n = np.array([math.sin(heading), math.cos(heading)]), np.array([math.cos(heading), -math.sin(heading)])
            lateral_points = inside @ n if len(inside) else np.zeros(0)
            horizon = min(self.obstacles.max_range_m, route.cross_ahead) \
                if route.cross_ahead is not None else self.obstacles.max_range_m
            footprints = route.obstacles.footprints
            if footprints:
                active_hit = False
                for footprint in footprints:
                    point = np.array([[footprint.x_obs_mm, footprint.z_obs_mm]], float) / 1000
                    if not len(inside_course(point, route.segments, heading)):
                        continue
                    forward = point[0, 0] * d[0] + point[0, 1] * d[1]
                    lateral = (point[0, 0] * n[0] + point[0, 1] * n[1]) * 1000
                    if (0 < forward < horizon and
                            corridor_overlap(lateral, footprint.width_mm,
                                             self.obstacles.clearance_margin_m * 1000)):
                        active_hit = True
                        break
            else:
                memory_width = max(0., float(np.ptp(lateral_points)) - 2 * self.obstacles.cell_m) \
                    if len(lateral_points) else 0.
                memory_centre = float(np.median(lateral_points)) if len(lateral_points) else 0.
                memory_forward = inside @ d if len(inside) else np.zeros(0)
                active_hit = (bool(len(inside)) and
                              np.any((memory_forward > 0) & (memory_forward < horizon)) and
                              corridor_overlap(memory_centre * 1000, memory_width * 1000,
                                               self.obstacles.clearance_margin_m * 1000))
            corridor_points = inside if active_hit else np.zeros((0, 2))
            if self._avoidance.state != "CLEAR":
                corridor_points = inside
            lateral, side, status = lane_detour(inside, heading, centre, route.cross_ahead,
                                                self.obstacles, self._side) if len(corridor_points) else (
                                                    centre, 0, "clear")
            route.obstacle_status = status
            self._side = side
            if status == "blocked":
                route.mode = "blocked"
                return self._stop(route, "obstacle_blocked")
            if self.mirrored_return:
                info = self._avoidance.update(centre, lateral if status == "detour" else None,
                                              status == "detour")
                route.avoidance_state = info["state"]
                route.avoidance_initial_offset = info["initial_lane_offset"]
                route.avoidance_target = info["target_lateral"]
                route.avoidance_side = info["side"]
                if route.avoidance_state == "AVOID_SHIFT":
                    route.detour = lateral if status == "detour" else route.avoidance_target
                    return self._detour(route, heading, route.detour, d, n, limits)
            elif status == "detour":
                route.detour = lateral
                return self._detour(route, heading, route.detour, d, n, limits)
        if abs(heading) > self.cfg.drive_heading_rad:
            return self._turn(route, heading, limits, "align_with_lane")
        target = centre * n + self.cfg.aim_m * d
        route.mode = "follow"
        return self._drive_to(route, target, limits, "lane_follow", heading)

    def _detour(self, route, heading, lateral, d, n, limits):
        """Head for the clear sideways offset, aiming closer in when the far aim would clip the obstacle."""
        points = route.obstacles.points
        options = []
        for aim in sorted({self.cfg.aim_m, .6, .45, .35}, reverse=True):
            target = lateral * n + aim * d
            angle = math.atan2(target[0], target[1])
            wanted = min(float(np.hypot(*target)), limits.max_step_m)
            options.append((min(drive_clearance(points, angle, self.obstacles), wanted) / wanted, -aim, target))
            if options[-1][0] >= 1:
                break
        _, _, target = max(options, key=lambda o: (o[0], -o[1]))  # most room, then the gentler aim
        route.mode = "avoid"
        return self._drive_to(route, target, limits, "obstacle_detour", heading)

    def _drive_to(self, route, target, limits, reason, heading):
        angle = math.atan2(target[0], target[1])
        if target[1] <= 0:
            return self._turn(route, heading, limits, reason)
        distance = min(float(np.hypot(*target)), limits.max_step_m)
        if abs(angle) > self.cfg.drive_heading_rad:
            # Too far off to drive straight there: face it first.
            return self._turn(route, angle, limits, reason)
        turn = 0.0 if abs(angle) <= limits.deadband_rad else angle
        points = self._obstacle_points(route)
        if points is not None:
            # Never drive the front into an obstacle: stop short by the clearance.
            room = drive_clearance(points, turn, self.obstacles)
            if room < distance:
                distance = room
                if distance < limits.min_step_m:
                    route.mode = "blocked"
                    return self._stop(route, "obstacle_ahead")
                angle = turn
                target = (distance * math.sin(angle), distance * math.cos(angle))
        if distance < limits.min_step_m:
            return self._stop(route, "step_too_short")
        route.target = (distance * math.sin(angle), distance * math.cos(angle))
        route.actions = (Turn(turn), Drive(distance))
        route.reason = reason
        return route

    def _turn(self, route, angle, limits, reason):
        if abs(angle) <= limits.deadband_rad:
            return self._stop(route, "aligned")
        if not self._turn_clear(route):
            route.mode = "blocked"
            return self._stop(route, "obstacle_too_close_to_turn")
        route.mode = "turn"
        route.actions = (Turn(math.copysign(min(abs(angle), limits.max_turn_rad), angle)),)
        route.reason = reason
        return route

    def _no_lines(self, route, limits):
        route.status = "no_reliable_tape"
        if self.turning and self.heading is not None and abs(self.heading) > limits.deadband_rad:
            if not self._turn_clear(route):
                route.mode = "blocked"  # keep the corner plan; wait rather than swing into it
                return self._stop(route, "obstacle_too_close_to_turn")
            # Mid-turn with nothing in view: finish the commanded turn by dead reckoning.
            step = math.copysign(min(abs(self.heading), limits.max_turn_rad), self.heading)
            self.heading = _wrap(self.heading - step)
            route.mode = "turn"
            route.actions, route.reason = (Turn(step),), "corner_turn_blind"
            route.turn_dir = self.corner_dir
            return route
        self.reset()
        route.mode = "lost"
        return self._stop(route, "no_reliable_tape")

    def _stop(self, route, reason):
        route.actions, route.reason, route.target = (), reason, None
        return route


# ---------------------------------------------------------------- integration

def to_proposal(base, route: GroundRoute, projector: Projector | None):
    """Proposal for the existing sinks (mock preview or ESP32)."""
    from dataclasses import replace
    result = replace(base, detection=f"ground_{route.mode}")
    if base.calibration != "valid":
        return result.stop("calibration_" + base.calibration)
    if not route.actions:
        return result.stop(route.reason or route.status)
    target_px = None
    if route.target is not None and projector is not None:
        target_px = projector.robot_to_image(route.target)
    return replace(result, status="PROPOSED", reason=route.reason, actions=route.actions,
                   target_left_forward_m=route.target, target_px=target_px)


def to_tape_route(route: GroundRoute, projector: Projector | None):
    """Image-space view of the plan so the existing preview and log can show it."""
    from tape import TapeRoute
    shown = TapeRoute(route.status, route.mask, route.mask.copy(),
                      turn_direction=-route.turn_dir)  # TapeRoute uses -1 left, +1 right
    if projector is None or route.heading is None:
        return shown
    d = np.array([math.sin(route.heading), math.cos(route.heading)])
    n = np.array([d[1], -d[0]])
    end = route.cross_ahead - projector.cfg.lane_width_m / 2 if route.cross_ahead else projector.cfg.max_forward_m
    path = [route.centre * n + v * d for v in np.linspace(.3, max(.31, end), 12)]
    pixels = [projector.robot_to_image(p) for p in path]
    shown.points = tuple(p for p in pixels if p is not None and np.all(np.abs(p) < 1e4))
    if route.target is not None:
        shown.image_target = projector.robot_to_image(route.target)
    return shown


def render_birdseye(route: GroundRoute, projector: Projector, limits: StepLimits, body=None):
    """Top-down debug map: tape, segments, lane centre, pivot and planned move."""
    cfg = projector.cfg
    w, h = projector.size
    if route.birdseye is None:
        image = np.zeros((h, w, 3), np.uint8)
    else:
        image = cv2.cvtColor(route.birdseye // 3, cv2.COLOR_GRAY2BGR)
    to_px = lambda p: tuple(np.rint(projector.robot_to_map([p])[0]).astype(int))
    for f in np.arange(.5, cfg.max_forward_m, .5):
        y = to_px((0, f))[1]
        cv2.line(image, (0, y), (w - 1, y), (60, 60, 60), 1)
        cv2.putText(image, f"{f:.1f}m", (3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, .35, (120, 120, 120), 1)
    heading = route.heading
    for s in route.segments:
        colour = (0, 220, 0)
        if heading is not None and abs(_fold(s.angle - heading)) > math.radians(70):
            colour = (255, 0, 255)
        cv2.line(image, to_px(s.a), to_px(s.b), colour, 2, cv2.LINE_AA)
    if heading is not None and route.centre is not None:
        d = np.array([math.sin(heading), math.cos(heading)])
        n = np.array([d[1], -d[0]])
        far = route.cross_ahead - cfg.lane_width_m / 2 if route.cross_ahead else cfg.max_forward_m
        cv2.line(image, to_px(route.centre * n), to_px(route.centre * n + max(far, .05) * d),
                 (0, 255, 255), 1, cv2.LINE_AA)
        if route.cross_ahead:
            cv2.drawMarker(image, to_px(route.centre * n + far * d), (0, 165, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
    if route.obstacles is not None:
        view = route.obstacles
        size = max(1, int(round(.015 / cfg.resolution_m)))
        for p in view.points:
            cv2.circle(image, to_px(p), size + 1, (0, 0, 255), -1)
        for p in view.contacts:
            cv2.circle(image, to_px(p), 1, (0, 200, 255), -1)
        if route.detour is not None and heading is not None:
            d = np.array([math.sin(heading), math.cos(heading)])
            n = np.array([d[1], -d[0]])
            cv2.line(image, to_px(route.detour * n), to_px(route.detour * n + 1.5 * d), (0, 140, 255), 1, cv2.LINE_AA)
        hw, front = body or (ObstacleSettings.robot_half_width_m, ObstacleSettings.front_reach_m)
        body = [(hw, front), (-hw, front), (-hw, -.10), (hw, -.10)]  # robot outline (rear not measured)
        cv2.polylines(image, [np.array([to_px(p) for p in body], np.int32)], True, (200, 200, 200), 1)
    origin = to_px((0, 0))
    cv2.circle(image, (origin[0], min(origin[1], h - 4)), 5, (255, 255, 255), -1)
    if route.target is not None:
        cv2.arrowedLine(image, (origin[0], min(origin[1], h - 4)), to_px(route.target), (255, 0, 255), 2,
                        tipLength=.15)
    elif route.actions and route.actions[0].kind == "TURN":
        a = route.actions[0].angle_rad
        tip = (origin[0] - int(60 * math.sin(a)), min(origin[1], h - 4) - int(60 * math.cos(a)))
        cv2.arrowedLine(image, (origin[0], min(origin[1], h - 4)), tip, (255, 0, 255), 2, tipLength=.2)
    label = route.mode + (f" / corner {'LEFT' if route.turn_dir > 0 else 'RIGHT'}" if route.turn_dir else "")
    if route.obstacle_status != "off":
        label += f" / obstacles {route.obstacle_status}"
    cv2.putText(image, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
    return image
