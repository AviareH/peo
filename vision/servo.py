"""Continuous camera-feedback steering for the ground planner (`--servo`).

Instead of executing the planner's discrete Turn/Drive moves, every fresh
`GroundRoute` is turned into a pair of signed side PWMs (-255..255, positive
forward) for the skid-steered robot. Only these route fields are read:
`mode`, `reason`, `heading`, `centre`, `cross_ahead`, `turn_dir`, `target`.

* follow / approach: Stanley steering. The steering angle is
  `k_heading * heading + atan(k_offset * e / (v + soft_mps))`, where `e` is the
  lane centre's offset from the robot's front. The angle becomes a curvature
  (tan(angle) / front_m) and the curvature a side-speed split for a skid-steer
  track (`effective_track_m`). The inner side never drops below
  `min_drive_pwm`; a large error turns in place instead (with hysteresis).
  Speed falls toward `min_drive_pwm` as the pivot (half a lane before the
  crossing line) comes closer, and the robot stops within
  `pivot_tolerance_m` plus the distance it covers during the latency.
* corner / U-turn: every corner is a quarter turn, so at the pivot the robot
  turns in place at `turn_pwm` toward `turn_dir` for the time that angle takes
  at the measured rate for that direction (`left_turn_dps`, `right_turn_dps`),
  less the coast. The camera is not used mid-turn (the old and new lanes look
  alike halfway round); lane following corrects the rest afterwards. A U-turn
  around the island is two such corners.
* safety latches (stay stopped until re-armed): a corner that overruns its
  time by `corner_margin_s`, or an in-place spin outside a corner longer than
  `max_spin_s`.
* anything else (lost, blocked, stale, disarmed, unknown modes, planner
  stops): zero, immediately.

Increases are rate-limited (`slew_pwm_per_s`); stops are never delayed.
"""

from dataclasses import dataclass, field
import math


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _sign(x):
    # float() first: planner values can be NumPy scalars, whose booleans cannot be subtracted.
    x = float(x)
    return (x > 0) - (x < 0)


@dataclass(frozen=True)
class ServoSettings:
    cruise_pwm: int = 210            # straight lane; raised from 170: the motors have a lot of friction
    min_drive_pwm: int = 170         # slowest side PWM that still rolls forward (raised from 130 for friction)
    max_pwm: int = 255
    turn_pwm: int = 255              # in place needs near full power (200 gave only ~7 deg/s)
    min_turn_pwm: int = 240          # turns in place start here (skips the ramp through no motion)
    mps_per_pwm: float = .22 / 180   # forward speed model, linear through zero
    # Turning in place at turn_pwm, measured on the course on 2026-11-29 (the bench gave
    # 42 deg/s; left and right differ on the robot).
    left_turn_dps: float = 33.
    right_turn_dps: float = 17.
    command_latency_s: float = .05   # laptop to motors, for stopping a timed turn
    latency_s: float = .15           # camera capture to motor command
    front_m: float = .24             # front of the robot ahead of the turn centre
    effective_track_m: float = .45   # skid steer: side speed difference per yaw rate (> 0.31 m body)
    k_heading: float = 1.0           # steering angle per radian of heading error
    k_offset: float = 1.0            # Stanley cross-track gain, 1/s
    max_cross_deg: float = 20.       # cap on the cross-track part, so an offset alone never turns in place
    max_detour_cross_deg: float = 35.  # ... raised while going round an obstacle
    soft_mps: float = .10            # keeps the cross-track term finite at low speed
    max_steer_deg: float = 35.
    spin_enter_deg: float = 25.      # steering angle above which follow turns in place
    spin_exit_deg: float = 12.       # ... until it is back under this
    lane_half_m: float = .45         # pivot = cross_ahead - lane_half_m
    slow_zone_m: float = .40         # start slowing this far before the pivot stop point
    pivot_tolerance_m: float = .04   # pivot this close counts as reached (plus latency travel)
    max_creep_m: float = .35         # drive on at most this far to a pivot the planner turned before
    turn_coast_deg: float = 3.       # rotation after the stop command, besides latency
    min_corner_deg: float = 60.      # timed corner turn: the planner's quarter turn, kept within these
    max_corner_deg: float = 110.
    corner_margin_s: float = 3.      # a corner that takes this much longer than planned is stopped
    corner_align_after_deg: float = 30.  # camera may end a corner once the timer says this much has turned
    corner_align_deg: float = 10.    # ... when it sees a lane within this of straight ahead
    corner_align_frames: int = 2     # ... on this many frames in a row
    corner_extend: float = 1.6       # turn up to this times the timed amount while waiting for that
    max_spin_s: float = 3.           # longest in-place spin outside a corner
    post_corner_s: float = 1.5       # after a corner, read +-90 deg planner headings as the new lane
    no_corner_after_s: float = 1.5   # ... and for this much longer, never start another corner
    slew_pwm_per_s: float = 600.     # largest increase per second on each side
    max_dt_s: float = .25            # longer gaps between updates count as this for ramps

    def __post_init__(self):
        ints = (self.cruise_pwm, self.min_drive_pwm, self.max_pwm, self.turn_pwm, self.min_turn_pwm)
        if not (all(isinstance(v, int) for v in ints)
                and 0 < self.min_drive_pwm <= self.cruise_pwm <= self.max_pwm <= 255
                and 0 < self.min_turn_pwm <= self.turn_pwm <= self.max_pwm
                and all(math.isfinite(v) for v in vars(self).values())
                and self.mps_per_pwm > 0 and self.left_turn_dps > 0 and self.right_turn_dps > 0
                and self.command_latency_s >= 0 and self.latency_s >= 0
                and self.front_m > 0 and self.effective_track_m > 0
                and self.k_heading >= 0 and self.k_offset >= 0 and self.soft_mps > 0
                and 0 <= self.max_cross_deg < 80 and 0 <= self.max_detour_cross_deg < 80
                and 0 < self.spin_exit_deg <= self.spin_enter_deg
                and 0 < self.max_steer_deg < 80 and self.lane_half_m > 0
                and self.slow_zone_m > 0 and self.pivot_tolerance_m >= 0 and self.max_creep_m >= 0
                and self.turn_coast_deg >= 0 and 0 < self.min_corner_deg <= 90 <= self.max_corner_deg < 180
                and self.corner_margin_s > 0 and self.max_spin_s > 0
                and 0 <= self.corner_align_after_deg < 80 and 0 < self.corner_align_deg < 30
                and self.corner_align_frames >= 1 and self.corner_extend >= 1
                and self.post_corner_s >= 0 and self.slew_pwm_per_s > 0 and self.max_dt_s > 0):
            raise ValueError("Invalid servo settings")

    @property
    def turn_lead_rad(self):
        """A planner turn smaller than this is finished by steering while driving."""
        return math.radians(max(self.left_turn_dps, self.right_turn_dps) * self.latency_s + self.turn_coast_deg)

    @property
    def pivot_stop_m(self):
        return self.pivot_tolerance_m + self.latency_s * self.mps_per_pwm * self.min_drive_pwm


@dataclass(frozen=True)
class WheelCommand:
    left: int
    right: int
    phase: str                       # follow, approach, avoid, spin, creep, corner, blind, realign, stop
    reason: str
    steer_deg: float | None = None
    remaining_deg: float | None = None   # corner: new lane heading still to turn
    pivot_m: float | None = None
    avoidance_state: str | None = None
    avoidance_index: int | None = None
    mirrored: bool = False
    duration_s: float | None = None
    executed_index: int | None = None
    executed_left_pwm: int | None = None
    executed_right_pwm: int | None = None
    executed_duration_s: float | None = None

    @property
    def moving(self):
        return bool(self.left or self.right)

    def summary(self):
        return dict(left_pwm=self.left, right_pwm=self.right, servo_phase=self.phase, servo_reason=self.reason,
                    steer_deg=None if self.steer_deg is None else round(self.steer_deg, 2),
                    remaining_deg=None if self.remaining_deg is None else round(self.remaining_deg, 2),
                    pivot_m=None if self.pivot_m is None else round(self.pivot_m, 3),
                    avoidance_state=self.avoidance_state, avoidance_index=self.avoidance_index,
                    mirrored=self.mirrored,
                    duration_s=None if self.duration_s is None else round(self.duration_s, 4),
                    executed_index=self.executed_index, executed_left_pwm=self.executed_left_pwm,
                    executed_right_pwm=self.executed_right_pwm,
                    executed_duration_s=(None if self.executed_duration_s is None
                                         else round(self.executed_duration_s, 4)))


# Planner modes and reasons that never move the robot.
STOP_MODES = ("lost", "blocked")
CORNER_REASONS = ("corner_turn", "corner_turn_blind")


@dataclass
class _Corner:
    direction: int
    started: float
    creep_m: float = 0.              # still to drive before turning in place
    angle_deg: float = 90.           # quarter turn to make
    spin_needed: float = 0.          # seconds of spinning for that angle
    spin_s: float = 0.               # seconds spun so far
    allowed_s: float = 10.           # stop and latch if the whole corner takes longer
    aligned: int = 0                 # frames in a row the camera has seen a lane lined up


@dataclass
class ServoController:
    cfg: ServoSettings = field(default_factory=ServoSettings)
    _left: int = field(default=0, init=False)
    _right: int = field(default=0, init=False)
    _last_t: float | None = field(default=None, init=False)
    _dt: float = field(default=0., init=False)
    _spinning: bool = field(default=False, init=False)
    _corner: _Corner | None = field(default=None, init=False)
    _pivot: float | None = field(default=None, init=False)   # pivot distance, dead-reckoned between sightings
    _pivot_t: float | None = field(default=None, init=False)
    _settle_until: float = field(default=-math.inf, init=False)
    _spin_since: float | None = field(default=None, init=False)
    _fault: str | None = field(default=None, init=False)     # latched stop until reset (re-arm)
    _avoidance_state: str = field(default="CLEAR", init=False)
    _avoidance_commands: list = field(default_factory=list, init=False, repr=False)
    _mirror_index: int = field(default=-1, init=False)
    _mirror_remaining: float = field(default=0., init=False)

    # ---------------------------------------------------------------- public

    def reset(self):
        """Forget corner and pivot state and any latched fault (disarm, new run)."""
        self._corner, self._pivot, self._pivot_t, self._spinning = None, None, None, False
        self._settle_until = -math.inf
        self._spin_since, self._fault = None, None
        self._avoidance_state, self._avoidance_commands = "CLEAR", []
        self._mirror_index, self._mirror_remaining = -1, 0.

    def stop(self, reason, now=None, keep_state=True):
        """Zero both sides now. Corner state survives a brief stale frame unless told otherwise."""
        if not keep_state:
            self.reset()
        self._advance(now)
        return self._halt(reason)

    def update(self, route, now):
        """Side PWMs for one fresh route (a GroundRoute or anything with the same fields)."""
        dt = self._advance(now)
        if self._fault:
            # A corner or spin went wrong: stay stopped until the operator re-arms.
            return self._halt(self._fault)
        if route is None:
            return self.stop("no_route", None)
        self._dead_reckon(dt)
        if self._corner is not None:
            return self._corner_step(route, now, dt)
        mode, reason = route.mode, route.reason
        if mode in STOP_MODES or route.heading is None:
            return self.stop(reason or mode)
        avoidance_state = getattr(route, "avoidance_state", "CLEAR")
        if avoidance_state in ("AVOID_SHIFT", "PASS_OBSTACLE", "MIRROR_RETURN"):
            return self._avoidance(route, now, avoidance_state)
        if self._avoidance_state != "CLEAR":
            self._avoidance_state, self._avoidance_commands = "CLEAR", []
            self._mirror_index, self._mirror_remaining = -1, 0.
        if mode == "turn" and reason == "corner_turn" and now < self._settle_until + self.cfg.no_corner_after_s:
            # Just finished a corner: the planner's leftover turn is the timed turn's error,
            # not another corner. Lane following corrects it.
            return self._follow(route, now, track_pivot=False)
        if mode == "turn" and reason == "corner_turn":
            direction = route.turn_dir or _sign(route.heading)
            if direction and direction * route.heading > self.cfg.turn_lead_rad:
                return self._start_corner(direction, route.heading, now)
            # Nearly lined up already: finish by steering while driving.
            return self._follow(route, now, track_pivot=False)
        if mode == "turn" and reason in CORNER_REASONS:
            return self.stop(reason)  # blind turn we did not start: never guess
        if mode in ("follow", "approach") or (mode == "turn" and route.centre is not None):
            return self._follow(route, now)
        if mode == "avoid" and getattr(route, "detour", None) is not None and route.centre is not None:
            return self._follow(route, now, track_pivot=False)
        if mode == "avoid" and route.target is not None:
            return self._avoid(route)
        return self.stop(reason or f"mode_{mode}")

    # --------------------------------------------------------------- helpers

    def _advance(self, now):
        if now is None:
            return 0.
        dt = 0. if self._last_t is None else min(max(now - self._last_t, 0.), self.cfg.max_dt_s)
        self._last_t = now
        self._dt = dt
        return dt

    def _speed(self, pwm):
        return self.cfg.mps_per_pwm * pwm

    def _dead_reckon(self, dt):
        if self._pivot is not None and self._left > 0 and self._right > 0:
            self._pivot -= self._speed((self._left + self._right) / 2) * dt

    def _output(self, left, right, phase, reason, **extra):
        cfg = self.cfg
        step = cfg.slew_pwm_per_s * self._dt
        start = cfg.min_turn_pwm if _sign(left) != _sign(right) else cfg.min_drive_pwm
        self._left = self._slew(self._left, left, step, start)
        self._right = self._slew(self._right, right, step, start)
        return WheelCommand(self._left, self._right, phase, reason, **extra)

    def _slew(self, current, target, step, start):
        """Rate-limit increases; drops and stops are immediate. The dead band below
        `start` is skipped so a start is not wasted creeping up through it."""
        cfg = self.cfg
        target = int(round(max(-cfg.max_pwm, min(cfg.max_pwm, target))))
        if target == 0:
            return 0
        if _sign(current) != _sign(target):
            current = _sign(target) * min(abs(target), start)
        if abs(target) <= abs(current):
            return target
        return _sign(target) * int(min(abs(target), abs(current) + step))

    def _spin(self, direction, phase, reason, **extra):
        p = self.cfg.turn_pwm
        return self._output(-direction * p, direction * p, phase, reason, **extra)

    def _steer_angle(self, heading, centre, base, cross_cap_deg=None):
        cfg = self.cfg
        if centre is None:
            cross = 0.
        else:
            e = centre + cfg.front_m * math.sin(heading)   # lane centre relative to the robot's front
            cross = math.atan2(cfg.k_offset * e, self._speed(base) + cfg.soft_mps)
            cap = math.radians(cfg.max_cross_deg if cross_cap_deg is None else cross_cap_deg)
            cross = max(-cap, min(cap, cross))
        limit = math.radians(cfg.max_steer_deg)
        return max(-limit, min(limit, cfg.k_heading * heading + cross))

    def _split(self, base, delta):
        """Side PWMs for a steering angle at a base speed, inner side kept moving."""
        cfg = self.cfg
        s = math.tan(delta) / cfg.front_m * cfg.effective_track_m / 2  # (right - left) / (right + left)
        diff = 2 * base * abs(s)
        inner = max(cfg.min_drive_pwm, base - diff / 2)
        outer = min(cfg.max_pwm, inner + diff)
        return (inner, outer) if delta >= 0 else (outer, inner)

    def _follow(self, route, now, track_pivot=True, centre_override=False):
        cfg = self.cfg
        heading, centre, cross = route.heading, route.centre, route.cross_ahead
        if centre_override is not False:
            centre = centre_override
        phase = "approach" if route.mode == "approach" else "follow"
        if now < self._settle_until and abs(heading) > math.pi / 4:
            # Just out of a corner and the planner still reports the old lane: the
            # robot's lane is the nearest quarter turn of it. Steer on heading only.
            heading = _wrap(heading - math.copysign(math.pi / 2, heading))
            centre = cross = None
            phase = "realign"
        pivot = None
        if track_pivot and cross is not None:
            self._pivot, self._pivot_t = cross - cfg.lane_half_m, now
        if track_pivot and self._pivot is not None:
            if cross is not None or (route.turn_dir and now - self._pivot_t < 1.5):
                pivot = self._pivot  # seen, or dead-reckoned since the crossing line left the view
            elif now - self._pivot_t >= 1.5:
                self._pivot = self._pivot_t = None
        cross_cap = None
        detour = getattr(route, "detour", None)
        if detour is not None and getattr(route, "obstacle_status", None) == "detour" and phase != "realign":
            # Going round an obstacle: steer for the planner's sideways offset, not the lane
            # centre, and allow a sharper cut to get there in time. (A live run planned a
            # detour but kept steering for the centre and drove into the box.)
            centre, phase, cross_cap = detour, "avoid", cfg.max_detour_cross_deg
        base = cfg.cruise_pwm
        delta = self._steer_angle(heading, centre, base, cross_cap)
        base -= (cfg.cruise_pwm - cfg.min_drive_pwm) * min(1., abs(delta) / math.radians(cfg.max_steer_deg))
        extra = dict(steer_deg=math.degrees(delta), pivot_m=pivot)
        if pivot is not None:
            stop_m = cfg.pivot_stop_m
            if pivot <= stop_m:
                direction = route.turn_dir
                if not direction:
                    return self._halt("pivot_direction_unknown", **extra)
                # Reached the pivot before the planner turned: the new lane is a quarter turn over.
                return self._start_corner(direction, _wrap(route.heading + direction * math.pi / 2), now)
            ramp = min(1., (pivot - stop_m) / cfg.slow_zone_m)
            base = min(base, cfg.min_drive_pwm + (cfg.cruise_pwm - cfg.min_drive_pwm) * ramp)
        spin_limit = math.radians(cfg.spin_exit_deg if self._spinning else cfg.spin_enter_deg)
        self._spinning = abs(delta) > spin_limit
        if self._spinning:
            if self._spin_since is None:
                self._spin_since = now
            elif now - self._spin_since > cfg.max_spin_s:
                return self._latch("spin_timeout", **extra)
            return self._spin(_sign(delta), "spin", route.reason or "align_with_lane", **extra)
        self._spin_since = None
        left, right = self._split(base, delta)
        return self._output(left, right, phase, route.reason or phase, **extra)

    def _avoidance(self, route, now, state):
        if state == "MIRROR_RETURN" and route.obstacle_status == "detour":
            return self._halt("obstacle_during_mirror_return", avoidance_state=state)
        executed = None
        if self._avoidance_state == "AVOID_SHIFT" and self._dt > 0:
            self._avoidance_commands.append((self._left, self._right, self._dt))
            executed = (len(self._avoidance_commands) - 1, self._left, self._right, self._dt)
        if state == "AVOID_SHIFT":
            if self._avoidance_state != state:
                self._avoidance_commands = []
            self._avoidance_state = state
            command = self._follow(route, now, track_pivot=False)
            return self._avoidance_command(command, state, len(self._avoidance_commands), False, executed)
        if state == "PASS_OBSTACLE":
            self._avoidance_state = state
            command = self._follow(route, now, track_pivot=False, centre_override=None)
            return self._avoidance_command(command, state, len(self._avoidance_commands), False, executed)
        if self._avoidance_state != "MIRROR_RETURN":
            self._avoidance_state = state
            self._mirror_index = len(self._avoidance_commands) - 1
            self._mirror_remaining = (self._avoidance_commands[self._mirror_index][2]
                                      if self._mirror_index >= 0 else 0.)
        elif self._dt > 0 and self._mirror_index >= 0:
            self._mirror_remaining -= self._dt
            if self._mirror_remaining < -.025:
                return self._latch("mirror_return_timing_gap", avoidance_state=state,
                                   avoidance_index=self._mirror_index)
        if self._mirror_index >= 0 and self._mirror_remaining <= 1e-9:
            self._mirror_index -= 1
            if self._mirror_index >= 0:
                self._mirror_remaining = self._avoidance_commands[self._mirror_index][2]
        if self._mirror_index < 0:
            self._left = self._right = 0
            return WheelCommand(0, 0, "return", "mirror_return_complete",
                                avoidance_state=state, avoidance_index=0, mirrored=True, duration_s=0.)
        left, right, duration = self._avoidance_commands[self._mirror_index]
        self._left, self._right = right, left
        return WheelCommand(self._left, self._right, "return", "mirrored_avoidance",
                            avoidance_state=state, avoidance_index=self._mirror_index, mirrored=True,
                            duration_s=duration)

    def _avoidance_command(self, command, state, index, mirrored, executed=None):
        return WheelCommand(command.left, command.right, command.phase, command.reason,
                            command.steer_deg, command.remaining_deg, command.pivot_m,
                            state, index, mirrored, self._dt,
                            *(executed if executed is not None else (None, None, None, None)))

    def _avoid(self, route):
        left_m, forward_m = route.target
        delta = math.atan2(left_m, forward_m)
        limit = math.radians(self.cfg.max_steer_deg)
        if abs(delta) > limit:
            self._spinning = True
            return self._spin(_sign(delta), "spin", route.reason or "obstacle_detour",
                              steer_deg=math.degrees(delta))
        self._spinning = False
        base = (self.cfg.min_drive_pwm + self.cfg.cruise_pwm) / 2
        left, right = self._split(base, delta)
        return self._output(left, right, "avoid", route.reason or "obstacle_detour", steer_deg=math.degrees(delta))

    def _halt(self, reason, **extra):
        self._left = self._right = 0
        self._spinning = False
        return WheelCommand(0, 0, "stop", reason, **extra)

    # --------------------------------------------------------------- corners

    def _start_corner(self, direction, remaining, now):
        cfg = self.cfg
        creep = 0.
        if self._pivot is not None and self._pivot_t is not None and now - self._pivot_t < 1.5:
            # The planner can commit while the pivot is still ahead (crossing line in the
            # blind zone); drive the rest first so the robot turns at the pivot.
            creep = min(cfg.max_creep_m, max(0., self._pivot - cfg.pivot_stop_m))
        # Turn the quarter turn the planner sees (a robot slightly askew turns a little more
        # or less than 90), kept within sensible bounds, and stop early for the coast.
        angle = min(cfg.max_corner_deg, max(cfg.min_corner_deg, direction * math.degrees(remaining)))
        rate = math.degrees(self._turn_rate(direction))
        spin_needed = max(0., (angle - cfg.turn_coast_deg) / rate - cfg.command_latency_s)
        allowed = spin_needed * cfg.corner_extend + cfg.corner_margin_s + creep / self._speed(cfg.min_drive_pwm)
        self._corner = _Corner(direction, now, creep, angle_deg=angle, spin_needed=spin_needed, allowed_s=allowed)
        self._pivot = self._pivot_t = None
        self._spinning = False
        return self._corner_step(None, now, 0.)

    def _corner_step(self, route, now, dt):
        """Timed quarter turn, then lane following corrects what is left.

        Every corner is 90 degrees. The camera is reliable before and after a turn but
        not in the middle (the old and new lanes look alike halfway round; on 2026-11-29
        that froze the reading and the robot spun for 17 s). So the turn itself is timed
        from the measured turning rate for that direction, and the camera only takes
        over again once the turn is done.
        """
        cfg, c = self.cfg, self._corner
        moving_forward = self._left > 0 and self._right > 0
        spinning = _sign(self._right) == c.direction and _sign(self._left) == -c.direction
        if now - c.started > c.allowed_s:
            return self._latch("corner_turn_timeout")
        if route is not None:
            if route.mode == "blocked" or route.reason in ("camera_blocked", "calibration_required"):
                return self._halt(route.reason or route.mode)   # pause; the timeout still runs
            if moving_forward and c.creep_m > 0:
                c.creep_m -= self._speed((self._left + self._right) / 2) * dt
            if spinning:
                c.spin_s += dt
        rate = self._turn_rate(c.direction)
        extra = dict(remaining_deg=c.direction * max(0., c.angle_deg - math.degrees(rate) * c.spin_s))
        if c.creep_m > 0:
            if route is not None and route.heading is None:
                return self._halt("corner_creep_blind", **extra)
            p = cfg.min_drive_pwm
            return self._output(p, p, "creep", "corner_creep", pivot_m=c.creep_m, **extra)
        turned = math.degrees(rate) * c.spin_s
        if route is not None and route.heading is not None and turned >= cfg.corner_align_after_deg:
            # The camera sees a lane lined up straight ahead only at 0, 90, 180 ... degrees of
            # turn, and at 0 it is ignored (turned < corner_align_after_deg). So the first
            # lined-up view once the turn is under way is the new lane, whether the turning
            # rate setting is too fast or too slow. A live right turn saw the new lane at
            # about 60 % of its timed turn, ignored it, and finished 130 degrees off.
            fold = (math.degrees(route.heading) + 45) % 90 - 45
            c.aligned = c.aligned + 1 if abs(fold) <= cfg.corner_align_deg else 0
            if c.aligned >= cfg.corner_align_frames:
                return self._finish_corner(now, "corner_aligned", **extra)
        if c.spin_s >= c.spin_needed:
            # Turned the timed amount. If the camera sees tape but not yet the new lane,
            # the turn is running slow: keep going, up to corner_extend times the timed
            # amount. With no tape in view, never turn blind past the timer.
            camera_has_lines = route is not None and route.heading is not None
            if not camera_has_lines or c.spin_s >= c.spin_needed * cfg.corner_extend:
                return self._finish_corner(now, "corner_done", **extra)
        return self._spin(c.direction, "corner", "corner_turn", **extra)

    def _finish_corner(self, now, reason, **extra):
        self._corner = None
        self._settle_until = now + self.cfg.post_corner_s
        return self._halt(reason, **extra)

    def _turn_rate(self, direction):
        """Measured turning rate in place (rad/s); left and right differ on this robot."""
        return math.radians(self.cfg.left_turn_dps if direction > 0 else self.cfg.right_turn_dps)

    def _end_corner(self, reason):
        self._corner = None
        return self._halt(reason)

    def _latch(self, reason, **extra):
        """Stop and stay stopped until re-armed: a turn that went wrong must not restart."""
        self._corner = None
        self._fault = reason
        return self._halt(reason, **extra)
