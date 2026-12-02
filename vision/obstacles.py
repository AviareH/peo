"""Camera-only obstacle detection on the floor plane, and detour checks.

Nothing is known in advance about the obstacles, so detection does not look
for a colour or shape. It looks for two things that only objects standing on
the floor do:

1. **Not floor, and upright.** The floor's colour is learned from the strip
   just in front of the robot. A patch that does not look like floor counts
   only when it rises in the picture like a standing object: from the floor
   toward the horizon (an upright edge projects far across the floor), not
   when it is a flat mark such as dirt, a crack or a shadow edge.
2. **Does not move like the floor.** In the top-down view the floor moves as
   one rigid sheet when the robot drives or turns. That motion is measured
   from the floor texture (it is also the robot's visual odometry). Anything
   above the floor is stretched differently from one view to the next, so it
   stands out after the floor motion is removed. This catches objects that
   are the same colour as the floor.

For every image column the lowest obstacle pixel is where the object meets
the floor, and the calibration turns that into metres. Those contact points
go into a small map that moves with the robot (using the visual odometry),
so an obstacle is remembered after the camera can no longer see it, for
example while driving past it.

Planning helpers then pick a sideways offset in the lane that keeps the
robot's body (32.5 cm wide, front 24 cm ahead of the turn centre) clear of the
remembered obstacles, and check that each drive or turn in place is clear.

Robot coordinates are [left_m, forward_m] from the turn centre, as in the
ground planner.
"""

from dataclasses import dataclass
import math
import warnings

import cv2
import numpy as np


ROBOT_WIDTH_MM = 325.0
HALF_WIDTH_MM = ROBOT_WIDTH_MM / 2
CLEARANCE_MARGIN_MM = 0.0


def corridor_overlap(x_obs_mm, width_mm=0., margin_mm=CLEARANCE_MARGIN_MM):
    """Whether an obstacle footprint overlaps the robot-width forward corridor."""
    if not all(math.isfinite(value) for value in (x_obs_mm, width_mm, margin_mm)):
        return False
    if width_mm < 0 or margin_mm < 0:
        raise ValueError("Obstacle width and clearance margin must be non-negative")
    return abs(x_obs_mm) - width_mm / 2 < HALF_WIDTH_MM + margin_mm


@dataclass(frozen=True)
class ObstacleSettings:
    # Robot body, including a configurable obstacle-trigger margin.
    robot_half_width_m: float = HALF_WIDTH_MM / 1000
    front_reach_m: float = .24           # front edge ahead of the middle-wheel axle
    rear_reach_m: float = .24            # pass is not complete until the rear clears the obstacle
    clearance_m: float = .06             # extra gap kept from obstacles (bumping is penalized)
    clearance_margin_m: float = CLEARANCE_MARGIN_MM / 1000
    # Course.
    lane_width_m: float = .90
    lane_margin_m: float = .10           # objects this far past the tape still count as in the lane
    tape_overrun_m: float = .08          # how far the body may go past the tape's inner edge in a detour
    max_range_m: float = 1.2             # calibration is measured to 1.13 m; further out it is unreliable
    # Image analysis.
    analysis_width: int = 320
    reference_fraction: float = .15      # bottom part of the floor view used to learn floor colour
    floor_learn_rate: float = .05
    novelty: float = .06                 # floor-likelihood ratio below which a pixel is "not floor"
    min_upright_m: float = .30           # upright test: floor stretch from bottom to top of a patch
    min_blob_px: int = 30                # at analysis width
    min_blob_rows: int = 5
    odometry_resolution_m: float = .005
    # Parallax (off until it is checked on real footage: false detections on plain floor in tests).
    use_parallax: bool = False
    parallax_min_move_m: float = .04
    parallax_min_turn_rad: float = .05
    parallax_reset_m: float = .30
    parallax_diff: float = 20.
    contact_margin_m: float = .04        # parallax first shows a little above the floor contact
    # Obstacle memory (log-odds per cell).
    cell_m: float = .05
    hit: float = .8
    miss: float = .35
    occupied: float = 2.0               # two to three sightings (neighbouring cells count half)
    max_evidence: float = 4.
    decay: float = .998                  # per frame: about 7 s from sure to forgotten out of view
    forget_m: float = 2.5

    def __post_init__(self):
        if not (0 < self.robot_half_width_m < self.lane_width_m / 2 and self.front_reach_m > 0
                and self.rear_reach_m >= 0
                and self.clearance_m >= 0 and self.clearance_margin_m >= 0
                and self.max_range_m > .5 and self.analysis_width >= 80
                and 0 < self.reference_fraction < .5 and 0 < self.floor_learn_rate <= 1
                and 0 < self.novelty < 1 and self.cell_m > 0 and 0 < self.decay <= 1
                and self.occupied > 0 and self.max_evidence >= self.occupied):
            raise ValueError("Invalid obstacle settings")

    @property
    def radius_m(self):
        """Half the width the robot needs, including clearance."""
        return self.robot_half_width_m + self.clearance_m

    @property
    def turn_radius_m(self):
        """Reach of the front corners when turning in place."""
        return math.hypot(self.front_reach_m, self.robot_half_width_m)


@dataclass
class ObstacleView:
    points: np.ndarray                      # remembered obstacle cells, robot frame (N, 2)
    contacts: np.ndarray                    # this frame's floor contacts, robot frame (M, 2)
    contact_px: np.ndarray                  # same contacts as processed-image pixels (M, 2)
    mask: np.ndarray                        # obstacle pixels at analysis size (uint8)
    moved: tuple | None = None              # this frame's measured motion (dx_left, dy_forward, dyaw)
    odometry: str = "none"                  # ok, lost, none
    parallax: bool = False                  # a parallax comparison ran this frame
    status: str = "clear"
    footprints: tuple = ()                  # current frame: metric image-space obstacle bounds


@dataclass(frozen=True)
class ObstacleFootprint:
    x_obs_mm: float
    z_obs_mm: float
    width_mm: float
    height_mm: float
    bbox_px: tuple[int, int, int, int]


def _lab_bins(lab):
    return (lab[..., 0] >> 5).astype(np.intp), (lab[..., 1] >> 4).astype(np.intp), (lab[..., 2] >> 4).astype(np.intp)


def _smooth3(hist):
    out = hist.copy()
    for axis in range(3):
        padded = np.pad(out, [(1, 1) if a == axis else (0, 0) for a in range(3)], mode="edge")
        sl = lambda k: tuple(slice(k, k + out.shape[axis]) if a == axis else slice(None) for a in range(3))
        out = .25 * padded[sl(0)] + .5 * padded[sl(1)] + .25 * padded[sl(2)]
    return out


def _rigid(matrix):
    """Nearest rotation + translation of a 3x3 robot-frame transform."""
    angle = math.atan2(matrix[1, 0] - matrix[0, 1], matrix[0, 0] + matrix[1, 1])
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, matrix[0, 2]], [s, c, matrix[1, 2]], [0, 0, 1]])


def _apply(matrix, points):
    p = np.asarray(points, float).reshape(-1, 2)
    return p @ matrix[:2, :2].T + matrix[:2, 2]


class ObstacleDetector:
    """Per-frame detection plus a short memory. Never sends motion itself."""

    def __init__(self, cfg: ObstacleSettings | None = None):
        self.cfg = cfg or ObstacleSettings()
        self.reset()

    def reset(self):
        self.floor_hist = None
        self.pose = np.eye(3)            # robot -> world (world = first frame's robot frame)
        self.cells: dict[tuple[int, int], float] = {}
        self._prev_bev = None
        self._key = None                 # (bev, pose) of the last parallax comparison
        self._last_mask = None
        self._geometry_key = None

    # ------------------------------------------------------------ geometry cache

    def _geometry(self, projector, shape):
        key = (id(projector), shape)
        if key == self._geometry_key:
            return
        cfg = self.cfg
        h, w = shape[:2]
        self.scale = cfg.analysis_width / w
        sw, sh = cfg.analysis_width, max(2, round(h * self.scale))
        self.small_size = (sw, sh)
        ys, xs = np.mgrid[:sh, :sw].astype(np.float64)
        full = np.stack((xs / self.scale, ys / self.scale, np.ones_like(xs)), -1)
        cal = projector.cal
        g = full @ cal.matrix.T
        horizon = projector.floor_mask((h, w))
        below = cv2.resize(horizon.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            ground = g[..., :2] / g[..., 2:] + cal.offset
        ground[~below] = np.nan
        forward = ground[..., 1]
        self.ground = ground                                   # robot-frame floor point per small pixel
        # Floor view: below the horizon and not absurdly far (the far floor is a few compressed rows).
        self.view = below & np.isfinite(forward) & (forward > 0) & (forward < 4.)
        self.near = self.view & (forward <= cfg.max_range_m)
        # Reference strip: the nearest floor the camera sees.
        rows = np.where(self.near.any(1))[0]
        bottom = rows.max() if rows.size else sh - 1
        top = int(bottom - cfg.reference_fraction * sh)
        self.reference = self.near.copy()
        self.reference[:max(0, top)] = False
        # Top-down map for odometry. It is finer than the planner's 1 cm map:
        # at 1 cm the floor texture aliases and the measured motion reads 5-40 % short.
        r, lateral = cfg.odometry_resolution_m, .9
        self.robot_to_map = np.array([[-1 / r, 0, lateral / r], [0, -1 / r, cfg.max_range_m / r], [0, 0, 1]])
        self.map_to_robot = np.linalg.inv(self.robot_to_map)
        self.map_size = (int(round(2 * lateral / r)), int(round(cfg.max_range_m / r)))
        image_to_robot = np.array([[1, 0, cal.offset[0]], [0, 1, cal.offset[1]], [0, 0, 1]]) @ cal.matrix
        self.image_to_map = self.robot_to_map @ image_to_robot
        self.small_to_map = self.image_to_map @ np.diag([1 / self.scale, 1 / self.scale, 1])
        ones = np.full((h, w), 255, np.uint8)
        ones[~horizon] = 0
        self.map_valid = cv2.warpPerspective(ones, self.image_to_map, self.map_size, flags=cv2.INTER_NEAREST) > 0
        self._geometry_key = key

    # ------------------------------------------------------------------- update

    def update(self, frame, tape_mask, projector, tape_segments=()) -> ObstacleView:
        cfg = self.cfg
        self._geometry(projector, frame.shape)
        small = cv2.resize(frame, self.small_size, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        bluish = (hsv[..., 0] >= 88) & (hsv[..., 0] <= 140) & (hsv[..., 1] >= 30)
        blue_full = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        blue_full = (((blue_full[..., 0] >= 88) & (blue_full[..., 0] <= 140)
                      & (blue_full[..., 1] >= 30)) | (tape_mask > 0)).astype(np.uint8)
        line_mask = self._line_exclusion(projector, frame.shape[:2], blue_full, tape_segments)
        tape = cv2.resize(line_mask, self.small_size, interpolation=cv2.INTER_NEAREST) > 0
        tape = cv2.dilate(tape.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

        moved, odometry = self._odometry(frame)
        appearance = self._appearance(small, tape, bluish)
        if cfg.use_parallax:
            parallax, compared = self._parallax(small)
        else:
            parallax, compared = np.zeros(appearance.shape, bool), False
        mask = (appearance | parallax) & self.view
        self._last_mask = mask.astype(np.uint8)
        contacts, contact_px, free = self._contacts(mask, parallax & ~appearance, small)
        self._remember(contacts, free)
        points = self.points()
        footprints = self._footprints(mask)
        status = "obstacles" if len(points) else "clear"
        return ObstacleView(points, contacts, contact_px / self.scale if len(contact_px) else contact_px,
                            (mask * 255).astype(np.uint8), moved, odometry, compared, status, footprints)

    def _line_exclusion(self, projector, shape, blue, tape_segments):
        """Exclude only calibrated, tape-width ground strips, never whole blue blobs."""
        h, w = shape
        lines = np.zeros((h, w), np.uint8)
        half_width = (projector.cfg.tape_width_m + .02) / 2
        for segment in tape_segments:
            a, b = np.asarray(segment.a, float), np.asarray(segment.b, float)
            delta = b - a
            length = np.linalg.norm(delta)
            if length < .15:
                continue
            normal = np.array([delta[1], -delta[0]]) / length
            corners = [a + normal * half_width, b + normal * half_width,
                       b - normal * half_width, a - normal * half_width]
            pixels = [projector.robot_to_image(point) for point in corners]
            if all(point is not None for point in pixels):
                cv2.fillConvexPoly(lines, np.rint(pixels).astype(np.int32), 255)
        if not tape_segments:
            # Fallback for direct detector users: classify strips in bird's-eye
            # coordinates by calibrated width and longitudinal continuity.
            bev = projector.birdseye(blue)
            close = cv2.morphologyEx(
                bev, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1)))
            close = cv2.morphologyEx(
                close, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9)))
            count, labels, stats, _ = cv2.connectedComponentsWithStats((close > 0).astype(np.uint8))
            line_map = np.zeros_like(close)
            for index in range(1, count):
                x, y, width, height = stats[index, :4]
                long_side, short_side = max(width, height), min(width, height)
                centre = projector.map_to_robot([[x + width / 2, y + height / 2]])[0]
                expected = projector.cfg.lane_width_m / 2 + projector.cfg.tape_width_m / 2
                on_boundary = min(abs(centre[0] - expected), abs(centre[0] + expected)) <= .15
                longitudinal = height >= width
                if (on_boundary and longitudinal
                        and long_side >= .18 / projector.cfg.resolution_m
                        and short_side <= .10 / projector.cfg.resolution_m):
                    line_map[labels == index] = 255
            if line_map.any():
                inverse = np.linalg.inv(projector.image_to_map)
                lines = cv2.warpPerspective(line_map, inverse, (w, h), flags=cv2.INTER_NEAREST)
        floor = projector.floor_mask(shape).astype(np.uint8) * 255
        return cv2.bitwise_and(lines, floor)

    def _footprints(self, mask):
        cfg = self.cfg
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        footprints = []
        for index in range(1, count):
            x, y, width, height, area = stats[index]
            if area < cfg.min_blob_px or height < cfg.min_blob_rows:
                continue
            component = labels[y:y + height, x:x + width] == index
            rows, cols = np.where(component)
            rows, cols = rows + y, cols + x
            bottom = rows.max()
            bottom_cols = cols[rows == bottom]
            ground = self.ground[bottom, bottom_cols]
            ground = ground[np.isfinite(ground).all(axis=1)]
            if len(ground) < 2:
                continue
            left, right = float(ground[:, 0].min()), float(ground[:, 0].max())
            centre_px = (x + (x + width - 1)) / 2
            centre_col = int(np.clip(round(centre_px), 0, self.ground.shape[1] - 1))
            bottom_ground = self.ground[bottom, centre_col]
            if not np.isfinite(bottom_ground).all():
                bottom_ground = np.median(ground, axis=0)
            top_ground = self.ground[y, centre_col]
            height_m = abs(float(top_ground[1] - bottom_ground[1])) if np.isfinite(top_ground).all() else 0.
            footprints.append(ObstacleFootprint(
                x_obs_mm=(left + right) * 500,
                z_obs_mm=float(bottom_ground[1] * 1000),
                width_mm=(right - left) * 1000,
                height_mm=height_m * 1000,
                bbox_px=(int(round(x / self.scale)), int(round(y / self.scale)),
                         int(round(width / self.scale)), int(round(height / self.scale)))))
        return tuple(footprints)

    def points(self):
        """Remembered obstacle cells in the current robot frame."""
        cfg = self.cfg
        cells = [k for k, v in self.cells.items() if v >= cfg.occupied]
        if not cells:
            return np.zeros((0, 2))
        world = (np.asarray(cells, float) + .5) * cfg.cell_m
        return _apply(np.linalg.inv(self.pose), world)

    # --------------------------------------------------------------- odometry

    def _bev(self, frame):
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.warpPerspective(grey, self.image_to_map, self.map_size, flags=cv2.INTER_LINEAR)

    def _track(self, a, b, exclude=None):
        """Rigid floor motion from top-down image a to b, as a robot-frame transform (static points a->b)."""
        allowed = self.map_valid if exclude is None else self.map_valid & ~exclude
        corners = cv2.goodFeaturesToTrack(a, 300, .01, 5, mask=allowed.astype(np.uint8))
        if corners is None or len(corners) < 20:
            return None
        moved, status, _ = cv2.calcOpticalFlowPyrLK(a, b, corners, None, winSize=(21, 21), maxLevel=3)
        ok = status.ravel() == 1
        if ok.sum() < 20:
            return None
        matrix, inliers = cv2.estimateAffinePartial2D(corners[ok], moved[ok], method=cv2.RANSAC,
                                                      ransacReprojThreshold=1.5)
        if matrix is None or inliers.sum() < 15:
            return None
        scale = math.hypot(matrix[0, 0], matrix[1, 0])
        if abs(scale - 1) > .06:
            return None
        full = np.vstack((matrix, (0, 0, 1)))
        return _rigid(self.map_to_robot @ full @ self.robot_to_map)

    def _odometry(self, frame):
        bev = self._bev(frame)
        prev, self._prev_bev = self._prev_bev, bev
        if prev is None:
            return None, "none"
        exclude = None
        if self._last_mask is not None and self._last_mask.any():
            # Obstacles (and the floor they hide) do not move like the floor: track around them.
            grown = cv2.dilate(self._last_mask, np.ones((7, 7), np.uint8))
            exclude = cv2.warpPerspective(grown, self.small_to_map, self.map_size,
                                          flags=cv2.INTER_NEAREST) > 0
        step = self._track(prev, bev, exclude)
        if step is None:
            return None, "lost"
        # Static points: robot_cur = step @ robot_prev, so the robot moved by inv(step).
        self.pose = self.pose @ np.linalg.inv(step)
        motion = np.linalg.inv(step)
        return (float(motion[0, 2]), float(motion[1, 2]), math.atan2(motion[1, 0], motion[0, 0])), "ok"

    # ------------------------------------------------------------- appearance

    def _appearance(self, small, tape, blue):
        cfg = self.cfg
        lab = cv2.cvtColor(cv2.GaussianBlur(small, (3, 3), 0), cv2.COLOR_BGR2Lab)
        # Floor brightness changes smoothly with distance and lighting (glare, falloff).
        # Compare each pixel's brightness with the rest of its row, which is mostly floor,
        # so only local differences count.
        lightness = lab[..., 0].astype(np.float32)
        masked = np.where(self.view & ~tape & ~blue, lightness, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # rows with no floor view
            row = np.nanmedian(masked, axis=1)
        row = np.where(np.isfinite(row), row, 128)
        lab[..., 0] = np.clip(lightness - row[:, None] + 128, 0, 255).astype(np.uint8)
        bins = _lab_bins(lab)
        reference = self.reference & ~tape & ~blue
        if self.floor_hist is None:
            # First frame: the robot starts on clear floor, so learn from all of the near floor.
            self.floor_hist = self._histogram(bins, self.near & ~tape & ~blue)
        likelihood = self.floor_hist[bins]
        typical = np.median(likelihood[reference]) if reference.any() else likelihood.max()
        novel = (likelihood < cfg.novelty * typical) & self.view & ~tape
        novel = cv2.morphologyEx(novel.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        novel = cv2.morphologyEx(novel, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        novel &= self.view
        upright = self._upright(novel)
        # Keep learning the floor from the near strip, but not where something stands.
        learn = reference & ~cv2.dilate(upright.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        if learn.sum() > 200:
            self.floor_hist = ((1 - cfg.floor_learn_rate) * self.floor_hist
                               + cfg.floor_learn_rate * self._histogram(bins, learn))
        return upright

    @staticmethod
    def _histogram(bins, where):
        hist = np.zeros((8, 16, 16))
        np.add.at(hist, (bins[0][where], bins[1][where], bins[2][where]), 1)
        hist = _smooth3(hist)
        return hist / max(hist.sum(), 1)

    def _upright(self, novel):
        """Keep patches that rise like standing objects; drop flat marks on the floor."""
        cfg = self.cfg
        count, labels, stats, _ = cv2.connectedComponentsWithStats(novel.astype(np.uint8), connectivity=8)
        keep = np.zeros(count, bool)
        forward = self.ground[..., 1]
        for i in range(1, count):
            if stats[i, cv2.CC_STAT_AREA] < cfg.min_blob_px:
                continue
            x, y, w, h = stats[i, :4]
            if h < cfg.min_blob_rows:
                continue  # a thin streak: far tape, a crack or a shadow line
            ys, xs = np.where(labels[y:y + h, x:x + w] == i)
            ys, xs = ys + y, xs + x
            bottom = ys.max()
            near = forward[bottom, xs[ys == bottom]]
            if not np.isfinite(near).any() or np.nanmin(near) > cfg.max_range_m:
                continue
            # Top of the patch in each of its columns; "reaches the horizon" if the pixel above
            # it is no longer floor view.
            tops = {}
            for cx, cy in zip(xs, ys):
                if cy < tops.get(cx, 10 ** 9):
                    tops[cx] = cy
            cols = np.fromiter(tops.keys(), int)
            rows = np.fromiter(tops.values(), int)
            reaches = (rows == 0) | ~self.view[np.maximum(rows - 1, 0), cols]
            stretch = np.nanmax(forward[rows, cols]) - np.nanmin(near)
            if reaches.mean() > .5 or stretch >= cfg.min_upright_m:
                keep[i] = True
        return keep[labels]

    # --------------------------------------------------------------- parallax

    def _parallax(self, small):
        """Pixels that do not move like the floor between this frame and an earlier one.

        The earlier picture is warped as if everything in it lay on the floor,
        using the measured motion. The floor then lines up; anything standing
        up does not, most of all near the horizon, where its sides shift
        against far floor.
        """
        cfg = self.cfg
        grey = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        empty = np.zeros(grey.shape, bool)
        if self._key is None:
            self._key = (grey, self.pose.copy())
            return empty, False
        key_grey, key_pose = self._key
        relative = np.linalg.inv(self.pose) @ key_pose   # key robot frame -> current robot frame
        shift = math.hypot(relative[0, 2], relative[1, 2])
        turn = abs(math.atan2(relative[1, 0], relative[0, 0]))
        if shift > cfg.parallax_reset_m:
            self._key = (grey, self.pose.copy())
            return empty, False
        if shift < cfg.parallax_min_move_m and turn < cfg.parallax_min_turn_rad:
            return empty, False
        self._key = (grey, self.pose.copy())
        small_to_robot = self.map_to_robot @ self.small_to_map
        warp = np.linalg.inv(small_to_robot) @ relative @ small_to_robot   # key pixel -> current pixel
        size = grey.shape[::-1]
        warped = cv2.warpPerspective(key_grey, warp, size, flags=cv2.INTER_LINEAR)
        valid = cv2.warpPerspective(self.view.astype(np.uint8), warp, size, flags=cv2.INTER_NEAREST) > 0
        valid &= self.view
        valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if valid.sum() < 500:
            return empty, False
        a, b = warped.astype(np.float32), grey.astype(np.float32)
        # Auto exposure changes overall brightness between frames.
        gain = (b[valid].mean() + 1) / (a[valid].mean() + 1)
        diff = cv2.blur(np.abs(b - a * gain), (3, 3))
        moving = (diff > cfg.parallax_diff) & valid
        moving = cv2.morphologyEx(moving.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(moving, connectivity=8)
        small_blobs = stats[:, cv2.CC_STAT_AREA] < cfg.min_blob_px // 2
        small_blobs[0] = True
        return ~small_blobs[labels], True

    # ---------------------------------------------------------------- contacts

    def _contacts(self, mask, parallax_only, small):
        """Lowest obstacle pixel per column (the floor contact), and the floor seen clear below it."""
        cfg = self.cfg
        h, w = mask.shape
        hit = mask & self.view
        any_hit = hit.any(0)
        # Lowest (largest row) obstacle pixel in each column.
        lowest = h - 1 - np.argmax(hit[::-1], axis=0)
        late_cols = np.where(any_hit & parallax_only[lowest, np.arange(w)])[0]
        if len(late_cols):
            # Parallax is strongest high up on an object and fades to nothing where it
            # meets the floor. Below such a pixel, walk down to the first strong
            # horizontal edge (the object's bottom edge or its contact shadow) and use
            # that as the contact. It is never further than where parallax showed.
            grey = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
            edge = np.abs(cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3))
            for c in late_cols:
                below = np.arange(lowest[c], h)
                below = below[self.near[below, c] | (below == lowest[c])]
                strength = edge[below, c]
                if len(below) > 1 and strength.max() > 24:
                    lowest[c] = below[np.argmax(strength >= .6 * strength.max())]
        cols = np.where(any_hit)[0]
        rows = lowest[cols]
        ground = self.ground[rows, cols]
        within = np.isfinite(ground).all(1) & (ground[:, 1] <= cfg.max_range_m)
        cols, rows, ground = cols[within], rows[within], ground[within]
        # What is left of parallax-only contacts still errs far: bring them closer.
        late = np.isin(cols, late_cols)
        if late.any():
            dist = np.linalg.norm(ground[late], axis=1)
            ground[late] *= (np.maximum(dist - cfg.contact_margin_m, .05) / dist)[:, None]
        # Free floor: near floor below each column's contact (or the whole column if none).
        limit = np.where(any_hit, lowest, -1)
        rr, cc = np.mgrid[:h:3, :w:2]
        free = self.near[rr, cc] & (rr > limit[cc] + 2) & ~mask[rr, cc]
        free_ground = self.ground[rr[free], cc[free]]
        return ground, np.column_stack((cols, rows)).astype(float), free_ground

    # ------------------------------------------------------------------ memory

    def _remember(self, contacts, free):
        cfg = self.cfg
        cells = self.cells
        for key in cells:
            cells[key] *= cfg.decay
        hits = set()
        if len(contacts):
            for c in np.floor(_apply(self.pose, contacts) / cfg.cell_m).astype(int):
                hits.add((int(c[0]), int(c[1])))
        # A contact jitters by a few centimetres from frame to frame, so a sighting also
        # counts, at half weight, for the cells around it. Without this a box seen on
        # every frame from 0.9 m was only confirmed at 0.43 m and the robot hit it.
        near = {(x + dx, y + dy) for x, y in hits for dx in (-1, 0, 1) for dy in (-1, 0, 1)} - hits
        for key in hits:
            cells[key] = min(cells.get(key, 0.) + cfg.hit, cfg.max_evidence)
        for key in near:
            cells[key] = min(cells.get(key, 0.) + cfg.hit / 2, cfg.max_evidence)
        if len(free):
            seen = {(int(c[0]), int(c[1])) for c in np.floor(_apply(self.pose, free) / cfg.cell_m).astype(int)}
            for key in seen - hits - near:
                if key in cells:
                    cells[key] -= cfg.miss
        here = self.pose[:2, 2]
        for key in [k for k, v in cells.items()
                    if v <= 0 or math.dist(((k[0] + .5) * cfg.cell_m, (k[1] + .5) * cfg.cell_m), here) > cfg.forget_m]:
            del cells[key]


# ------------------------------------------------------------------- planning

def lane_detour(points, heading, centre, cross_ahead, cfg: ObstacleSettings, previous_side=0):
    """Sideways position in the lane that keeps the robot clear of obstacles.

    Returns (lateral offset in metres + left, side +1/-1/0, status) where status
    is "clear" (no obstacle in the lane), "detour" or "blocked".
    """
    if points is None or not len(points):
        return centre, 0, "clear"
    d = np.array([math.sin(heading), math.cos(heading)])
    n = np.array([d[1], -d[0]])
    u, v = points @ n, points @ d
    half = cfg.lane_width_m / 2
    horizon = min(cfg.max_range_m, cross_ahead) if cross_ahead else cfg.max_range_m
    relevant = (v > -cfg.rear_reach_m) & (v < horizon) & (np.abs(u - centre) <= half + cfg.lane_margin_m)
    if not relevant.any():
        return centre, 0, "clear"
    r = cfg.radius_m
    intervals = sorted(zip(u[relevant] - r, u[relevant] + r))
    merged = [list(intervals[0])]
    for lo, hi in intervals[1:]:
        if lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    inside = lambda x: any(lo < x < hi for lo, hi in merged)
    band = half - cfg.robot_half_width_m
    reach = band + cfg.tape_overrun_m
    candidates = [centre] + [x for lo, hi in merged for x in (lo - .005, hi + .005)]
    best, best_cost = None, math.inf
    for x in candidates:
        offset = x - centre
        if abs(offset) > reach + 1e-9 or inside(x):
            continue
        side = 0 if abs(offset) < 1e-9 else int(math.copysign(1, offset))
        cost = abs(offset) + 2 * max(0., abs(offset) - band)
        if previous_side and side and side != previous_side:
            cost += .15  # keep going round the same side
        if cost < best_cost:
            best, best_cost = x, cost
    if best is None:
        return None, 0, "blocked"
    if abs(best - centre) < 1e-9:
        return centre, 0, "clear"
    return best, int(math.copysign(1, best - centre)), "detour"


def drive_clearance(points, angle, cfg: ObstacleSettings):
    """How far the turn centre may drive along `angle` before the front comes within the clearance."""
    if points is None or not len(points):
        return math.inf
    d = np.array([math.sin(angle), math.cos(angle)])
    n = np.array([d[1], -d[0]])
    along, across = points @ d, points @ n
    # Points inside the body's own outline are noise or memory drift, not something ahead.
    ahead = (np.abs(across) < cfg.radius_m) & (along > cfg.front_reach_m - .05)
    if not ahead.any():
        return math.inf
    return float(along[ahead].min() - cfg.front_reach_m - cfg.clearance_m)


def turn_is_clear(points, cfg: ObstacleSettings):
    """Turning in place sweeps a circle through the front corners."""
    if points is None or not len(points):
        return True
    dist = np.hypot(points[:, 0], points[:, 1])
    inside_body = (np.abs(points[:, 0]) < cfg.robot_half_width_m) & (points[:, 1] < cfg.front_reach_m - .05)
    return not ((dist < cfg.turn_radius_m + cfg.clearance_m / 2) & ~inside_body).any()
