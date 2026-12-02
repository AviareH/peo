import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import cv2

from cli import parse_args
from esp32_drive import Esp32VelocitySink
from servo import ServoController, ServoSettings, WheelCommand
from tape_proposal import Proposal
from tape_run import run_tape, servo_command
from test_tape import lane, synthetic_calibration


def _sign_of(x):
    return (x > 0) - (x < 0)


def route(mode="follow", heading=0., centre=0., cross_ahead=None, turn_dir=0, reason=None, target=None):
    return SimpleNamespace(mode=mode, heading=heading, centre=centre, cross_ahead=cross_ahead,
                           turn_dir=turn_dir, reason=reason if reason is not None else {
                               "follow": "lane_follow", "approach": "corner_approach",
                               "turn": "corner_turn"}.get(mode, mode), target=target)


class ServoTests(unittest.TestCase):
    def setUp(self):
        self.cfg = ServoSettings()
        self.servo = ServoController(self.cfg)
        self.t = 0.

    def step(self, r, dt=.06):
        self.t += dt
        return self.servo.update(r, self.t)

    def settle(self, r, frames=20):
        for _ in range(frames):
            command = self.step(r)
        return command

    def test_straight_and_centred_drives_both_sides_at_cruise(self):
        command = self.settle(route())
        self.assertEqual((command.left, command.right), (self.cfg.cruise_pwm, self.cfg.cruise_pwm))
        self.assertEqual(command.phase, "follow")

    def test_start_is_rate_limited_but_skips_the_dead_band(self):
        first = self.step(route())
        self.assertEqual((first.left, first.right), (self.cfg.min_drive_pwm,) * 2)
        second = self.step(route())
        self.assertLessEqual(second.left, self.cfg.min_drive_pwm + self.cfg.slew_pwm_per_s * .06 + 1)

    def test_heading_and_offset_steer_toward_the_lane(self):
        for kwargs, left_turn in ((dict(heading=math.radians(8)), True), (dict(heading=math.radians(-8)), False),
                                  (dict(centre=.10), True), (dict(centre=-.10), False)):
            with self.subTest(**kwargs):
                self.servo = ServoController(self.cfg)
                command = self.settle(route(**kwargs))
                self.assertEqual(command.phase, "follow")
                self.assertGreaterEqual(min(command.left, command.right), self.cfg.min_drive_pwm)
                if left_turn:
                    self.assertGreater(command.right, command.left)
                else:
                    self.assertGreater(command.left, command.right)

    def test_large_error_turns_in_place_with_hysteresis(self):
        command = self.settle(route(mode="turn", heading=math.radians(35), reason="align_with_lane"))
        self.assertEqual(command.phase, "spin")
        self.assertEqual((command.left, command.right), (-self.cfg.turn_pwm, self.cfg.turn_pwm))
        # Still above the exit threshold: keeps spinning.
        self.assertEqual(self.step(route(heading=math.radians(18))).phase, "spin")
        self.assertEqual(self.step(route(heading=math.radians(5))).phase, "follow")

    def test_approach_slows_and_stops_at_the_pivot(self):
        speeds = []
        for pivot in (1.0, .6, .4, .25, .15):
            self.servo = ServoController(self.cfg)
            command = self.settle(route("approach", cross_ahead=pivot + .45, turn_dir=1), frames=15)
            speeds.append(command.left)
            self.assertEqual(command.left, command.right)
        self.assertEqual(speeds[0], self.cfg.cruise_pwm)
        self.assertEqual(speeds, sorted(speeds, reverse=True))
        self.assertGreater(speeds[0], speeds[-1])
        self.assertGreaterEqual(speeds[-1], self.cfg.min_drive_pwm)
        # At the pivot the robot stops driving and turns toward the open side.
        command = self.step(route("approach", cross_ahead=.45 + .02, turn_dir=-1))
        self.assertEqual(command.phase, "corner")
        self.assertGreater(command.left, 0)
        self.assertLess(command.right, 0)

    def test_numpy_values_from_the_planner_work_in_every_phase(self):
        # The real planner returns NumPy scalars; a live run crashed on them at the first corner.
        import numpy as np
        f = np.float64
        frames = ([route(heading=f(.05), centre=f(.08))] * 5
                  + [route("approach", heading=f(.02), centre=f(.03), cross_ahead=f(d), turn_dir=-1)
                     for d in (1.2, .9, .7, .55, .47)]
                  + [route("turn", heading=f(-1.2), centre=f(.0), cross_ahead=f(.5), turn_dir=-1)] * 5
                  + [route(heading=f(-.03), centre=f(-.02))] * 5)
        for r in frames:
            command = self.step(r)
            self.assertIsInstance(command.left, int)
            self.assertIsInstance(command.right, int)
            json.dumps(command.summary(), allow_nan=False)

    def run_corner(self, direction, heading_deg=90, dt=.06, reading=None, lines=True):
        """Start a corner from a planner turn and step until it ends; return (command, seconds)."""
        command = self.step(route("turn", heading=direction * math.radians(heading_deg), turn_dir=direction))
        self.assertEqual(command.phase, "corner")
        start = self.t
        for _ in range(400):
            if command.phase != "corner":
                break
            # Mid-turn readings are ignored: feed nonsense to prove it.
            heading = (reading if reading is not None else math.radians(-43)) if lines else None
            command = self.step(route("turn", heading=heading, turn_dir=direction), dt=dt)
        return command, self.t - start

    def test_corner_is_a_timed_quarter_turn_at_the_rate_for_that_direction(self):
        for direction, rate in ((1, self.cfg.left_turn_dps), (-1, self.cfg.right_turn_dps)):
            with self.subTest(direction=direction):
                self.servo, self.t = ServoController(self.cfg), 0.
                command, seconds = self.run_corner(direction, lines=False)  # pure timer: no tape in view
                self.assertEqual((command.left, command.right, command.reason), (0, 0, "corner_done"))
                expected = (90 - self.cfg.turn_coast_deg) / rate - self.cfg.command_latency_s
                self.assertAlmostEqual(seconds, expected, delta=.15)

    def test_corner_spins_toward_the_turn_at_full_power(self):
        for direction in (1, -1):
            with self.subTest(direction=direction):
                self.servo, self.t = ServoController(self.cfg), 0.
                command = self.step(route("turn", heading=direction * math.radians(90), turn_dir=direction))
                self.assertEqual((command.left, command.right),
                                 (-direction * self.cfg.min_turn_pwm, direction * self.cfg.min_turn_pwm))
                for _ in range(5):
                    command = self.step(route("turn", heading=0., turn_dir=direction))
                self.assertEqual((command.left, command.right),
                                 (-direction * self.cfg.turn_pwm, direction * self.cfg.turn_pwm))

    def test_corner_ignores_frozen_mid_turn_readings(self):
        # Live, the reading froze at -43 degrees for 4 s and the robot spun for 17 s. Now the
        # turn ends by the timer, waiting at most corner_extend times as long for the camera.
        command, seconds = self.run_corner(-1, reading=math.radians(-43))
        self.assertEqual(command.reason, "corner_done")
        self.assertLess(seconds, 90 / self.cfg.right_turn_dps * self.cfg.corner_extend + .5)

    def simulate_corner(self, direction, speed_factor):
        """A robot turning speed_factor times the configured rate; the planner reports the
        lane folded to +-45 degrees as the camera sees it. Returns (reason, degrees off)."""
        self.servo, self.t = ServoController(self.cfg), 0.
        rate = self.cfg.left_turn_dps if direction > 0 else self.cfg.right_turn_dps
        turned = 0.
        fold = lambda d: (d + 45) % 90 - 45
        command = self.step(route("turn", heading=direction * math.radians(90), turn_dir=direction))
        for _ in range(400):
            if command.phase != "corner":
                break
            if _sign_of(command.right) == direction and _sign_of(command.left) == -direction:
                turned += rate * speed_factor * .06
            seen = fold(direction * (90 - turned))
            command = self.step(route("turn", heading=math.radians(seen), turn_dir=direction))
        return command.reason, 90 - turned

    def test_camera_ends_the_turn_when_the_new_lane_lines_up(self):
        # Turning far faster or slower than the setting still ends within 15 degrees of the
        # new lane (the live right turn was set to 17 deg/s and ran much faster).
        for direction in (1, -1):
            for factor in (2.0, 1.0, .65):
                with self.subTest(direction=direction, factor=factor):
                    reason, off = self.simulate_corner(direction, factor)
                    self.assertIn(reason, ("corner_aligned", "corner_done"))
                    self.assertLess(abs(off), 15)

    def test_askew_robot_turns_what_the_planner_sees_within_bounds(self):
        _, near = self.run_corner(1, heading_deg=75, lines=False)
        self.servo, self.t = ServoController(self.cfg), 0.
        _, far = self.run_corner(1, heading_deg=100, lines=False)
        self.assertLess(near, far)
        self.servo, self.t = ServoController(self.cfg), 0.
        _, capped = self.run_corner(1, heading_deg=170, lines=False)
        self.assertLessEqual(capped, (self.cfg.max_corner_deg - self.cfg.turn_coast_deg) / self.cfg.left_turn_dps + .1)

    def test_after_the_corner_lane_following_lines_up_the_rest(self):
        command, _ = self.run_corner(1)
        self.assertEqual(command.reason, "corner_done")
        command = self.settle(route("follow", heading=math.radians(8), centre=.05), 5)
        self.assertEqual(command.phase, "follow")
        self.assertGreater(command.right, command.left)        # still steering left a little

    def test_a_short_timed_turn_is_corrected_not_turned_again(self):
        command, _ = self.run_corner(-1)
        self.assertEqual(command.reason, "corner_done")
        # The planner still reports 20 degrees of corner turn left: correct it, never a new quarter turn.
        for _ in range(10):
            command = self.step(route("turn", heading=math.radians(-20), turn_dir=-1))
            self.assertNotEqual(command.phase, "corner")
        self.assertGreater(command.left, command.right)   # turning right to finish

    def test_corner_paused_by_a_blocked_camera_overruns_and_latches(self):
        self.step(route("turn", heading=math.radians(90), turn_dir=1))
        blocked = route("lost", heading=None, reason="camera_blocked")
        for _ in range(int((90 / self.cfg.left_turn_dps + self.cfg.corner_margin_s + 1) / .2) + 5):
            command = self.step(blocked, dt=.2)
        self.assertEqual((command.left, command.right), (0, 0))
        self.assertEqual(self.step(route()).reason, "corner_turn_timeout")   # stays latched

    def test_latched_stop_holds_until_rearmed(self):
        self.servo._fault = "corner_turn_timeout"
        for r in (route("turn", heading=math.radians(80), turn_dir=1), route()):
            command = self.step(r)
            self.assertEqual((command.left, command.right), (0, 0))
        self.servo.reset()                          # disarm and arm again
        self.assertGreater(self.settle(route()).left, 0)

    def test_endless_spin_outside_a_corner_stops(self):
        r = route("turn", heading=math.radians(35), reason="align_with_lane")
        command = self.step(r)
        self.assertEqual(command.phase, "spin")
        for _ in range(int(self.cfg.max_spin_s / .06) + 3):
            command = self.step(r)
        self.assertEqual((command.left, command.right, command.reason), (0, 0, "spin_timeout"))

    def test_detour_steers_for_the_offset_not_the_lane_centre(self):
        # A live run planned a detour but steered for the lane centre and hit the box.
        for detour, mode in ((-.25, "turn"), (.25, "avoid"), (-.25, "follow")):
            with self.subTest(detour=detour, mode=mode):
                self.servo, self.t = ServoController(self.cfg), 0.
                r = route(mode, centre=0., reason="obstacle_detour")
                r.detour, r.obstacle_status = detour, "detour"
                command = self.settle(r, 8)
                self.assertTrue(command.moving)
                if detour < 0:
                    self.assertGreater(command.left, command.right)   # heading right of the box
                else:
                    self.assertGreater(command.right, command.left)
        plain = self.settle(route(centre=0.), 8)
        self.assertEqual(plain.left, plain.right)

    def test_mirror_return_replays_shift_wheels_in_reverse_with_swapped_sides(self):
        shifted = []
        for _ in range(5):
            r = route("avoid", heading=0., centre=0.)
            r.detour, r.obstacle_status, r.avoidance_state = .12, "detour", "AVOID_SHIFT"
            command = self.step(r)
            shifted.append((command.left, command.right))
        passing = route("follow", heading=0., centre=0.)
        passing.avoidance_state, passing.obstacle_status = "PASS_OBSTACLE", "detour"
        self.step(passing)
        recorded = list(self.servo._avoidance_commands)

        mirrored = []
        return_segments = []
        for _ in range(8):
            returning = route("follow", heading=0., centre=0.)
            returning.avoidance_state, returning.obstacle_status = "MIRROR_RETURN", "clear"
            command = self.step(returning)
            if command.reason == "mirror_return_complete":
                break
            mirrored.append((command.left, command.right))
            return_segments.append((command.left, command.right, command.duration_s))
        self.assertEqual(mirrored, [(right, left) for left, right in reversed(shifted)])
        shift_integral = sum((right - left) * duration for left, right, duration in recorded)
        return_integral = sum((right - left) * duration for left, right, duration in return_segments)
        self.assertAlmostEqual(shift_integral + return_integral, 0.)
        self.assertEqual(command.reason, "mirror_return_complete")

    def test_pivot_with_unknown_direction_stops(self):
        self.settle(route(cross_ahead=.8))
        command = self.step(route(cross_ahead=.47))
        self.assertEqual((command.left, command.right, command.reason), (0, 0, "pivot_direction_unknown"))

    def test_reaching_the_pivot_starts_the_corner(self):
        self.settle(route("approach", cross_ahead=.7, turn_dir=1))
        command = self.step(route("approach", cross_ahead=.46, turn_dir=1))
        self.assertEqual(command.phase, "corner")
        self.assertAlmostEqual(command.remaining_deg, 90, delta=1)

    def test_blind_turn_the_controller_did_not_start_stops(self):
        command = self.step(route("turn", heading=None, turn_dir=1, reason="corner_turn_blind"))
        self.assertFalse(command.moving)
    def test_planner_stops_and_unknown_modes_give_zero_immediately(self):
        for r in (route("lost", heading=None, reason="no_reliable_tape"),
                  route("lost", reason="corner_direction_unknown"),
                  route("blocked", reason="obstacle_ahead"),
                  route("none", reason="corner_turn_abandoned"),
                  route("follow", heading=None)):
            with self.subTest(reason=r.reason):
                self.servo = ServoController(self.cfg)
                self.assertTrue(self.settle(route()).moving)
                command = self.step(r)
                self.assertEqual((command.left, command.right), (0, 0))

    def test_post_corner_reads_old_lane_heading_as_the_new_lane(self):
        command, _ = self.run_corner(1)
        self.assertEqual(command.reason, "corner_done")
        command = self.step(route("follow", heading=math.radians(-86), centre=.3))
        self.assertEqual(command.phase, "realign")
        self.assertGreater(min(command.left, command.right), 0)

    def test_servo_command_stops_when_disarmed_stale_or_uncalibrated(self):
        self.settle(route())
        fresh = Proposal("r:1", 1, self.t, self.t + 2, "valid")
        self.assertTrue(servo_command(self.servo, route(), fresh, True, self.t + .05).moving)
        self.assertEqual(servo_command(self.servo, route(), fresh, True, self.t + .3).reason, "stale_frame")
        self.assertEqual(servo_command(self.servo, None, fresh, True, self.t + .06).reason, "stale_frame")
        bad = Proposal("r:1", 1, self.t, self.t + 2, "incompatible")
        self.assertFalse(servo_command(self.servo, route(), bad, True, self.t + .07).moving)
        self.servo.update(route("turn", heading=1.5, turn_dir=1), self.t + .08)
        command = servo_command(self.servo, route(), fresh, False, self.t + .09)
        self.assertEqual((command.left, command.reason), (0, "actuation_disarmed"))
        self.assertIsNone(self.servo._corner)

    def test_invalid_settings_raise(self):
        with self.assertRaises(ValueError):
            ServoSettings(min_drive_pwm=200, cruise_pwm=150)
        with self.assertRaises(ValueError):
            ServoSettings(cruise_pwm=170.5)


class VelocitySinkTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        self.incoming = []
        self.records = []
        socket_patch = patch("esp32_drive.socket.socket")
        self.socket = socket_patch.start().return_value
        self.addCleanup(socket_patch.stop)
        self.socket.recv.side_effect = self.receive
        self.sink = Esp32VelocitySink("board", lambda: self.now,
                                      recorder=lambda kind, **f: self.records.append((kind, f)))

    def receive(self, size):
        if self.incoming:
            return self.incoming.pop(0)
        raise BlockingIOError

    def publish(self, left=150, right=160, age=.01, calibration="valid"):
        self.now += .05
        proposal = Proposal("run:f", int(self.now * 100), self.now - age, self.now + 1, calibration)
        return self.sink.publish(proposal, WheelCommand(left, right, "follow", "lane_follow"))

    def sent(self):
        tag, *fields = self.socket.send.call_args.args[0].decode().split(",")
        self.assertEqual(tag, "VEL")
        return tuple(map(int, fields))

    def reply(self, state, session=100):
        self.incoming.append(f"CV,{self.sent()[0]},{session},0,{state}".encode())

    def test_polls_until_the_session_is_known_then_sends_speeds(self):
        self.publish()
        self.assertEqual(self.sent()[1:], (0, 0, 0))
        self.reply("MANUAL", session=0)
        self.publish()
        self.assertEqual(self.sent()[1:], (0, 0, 0))
        self.reply("IDLE")
        self.publish()
        self.assertEqual(self.sent()[1:], (100, 150, 160))
        first = self.sent()[0]
        self.reply("RUNNING")
        self.publish(-255, 255)
        self.assertEqual(self.sent()[1:], (100, -255, 255))
        self.assertGreater(self.sent()[0], first)
        self.reply("RUNNING")
        self.publish(0, 0)
        self.assertEqual(self.sent()[1:], (100, 0, 0))
        self.assertIn("IDLE", [f.get("state") for kind, f in self.records if kind == "reply"])
        self.assertEqual(self.records[-1][0], "send")
        self.assertEqual(self.records[-1][1]["left"], 0)

    def test_stale_uncalibrated_or_silent_board_sends_zero(self):
        self.publish()
        self.reply("IDLE")
        self.publish()
        self.reply("RUNNING")
        self.assertEqual(self.publish(age=.3).reason, "stale_frame")
        self.assertEqual(self.sent()[1:], (100, 0, 0))
        self.reply("RUNNING")
        self.publish(calibration="incompatible")
        self.assertEqual(self.sent()[1:], (100, 0, 0))
        self.now += .3  # no reply for longer than the board timeout
        self.publish()
        self.assertEqual(self.sent()[1:], (100, 0, 0))
        self.assertEqual(self.sink.status["state"], "UNKNOWN")

    def test_final_stop_and_close_send_zero(self):
        self.publish()
        self.reply("IDLE")
        self.publish()
        self.reply("RUNNING")
        self.sink.publish(Proposal("run:end", None, None, None, "valid", reason="user_exit"))
        self.assertEqual(self.sent()[1:], (100, 0, 0))
        self.publish()
        self.sink.close()
        self.assertEqual(self.sent()[1:], (100, 0, 0))
        self.socket.close.assert_called_once()
        self.assertEqual(self.records[-1][1]["reason"], "close")

    def test_udp_send_failure_is_reported_instead_of_silently_dropping_motion(self):
        self.socket.send.side_effect = OSError("network down")
        with self.assertRaisesRegex(OSError, "network down"):
            self.publish()
        self.assertEqual(self.sink.status["reason"], "udp_send_failed")
        self.assertEqual(self.records[-1][0], "send_error")
        self.socket.send.side_effect = None

    def test_transient_udp_send_failure_retries_the_current_wheel_command(self):
        self.socket.send.side_effect = [OSError("temporary"), None]
        self.publish()
        self.assertEqual(self.socket.send.call_count, 2)


class ServoCliTests(unittest.TestCase):
    common = ["run.py", "--method", "tape", "--stream", "http://camera/stream",
              "--calibration", "camera_calibration.json"]

    def test_servo_needs_ground_planner_and_excludes_other_actuation(self):
        for extra in (["--servo"], ["--servo", "--tape-planner", "ground", "--actuate-encoders"],
                      ["--servo", "--tape-planner", "ground", "--servo-min-pwm", "250"]):
            with self.subTest(extra=extra), patch.object(sys, "argv", self.common + extra), \
                    patch("sys.stderr"), self.assertRaises(SystemExit):
                parse_args()
        with patch.object(sys, "argv", self.common + ["--servo", "--tape-planner", "ground",
                                                      "--servo-k-offset", "2", "--servo-latency-ms", "200"]):
            args = parse_args()
        self.assertEqual(args.servo_settings.k_offset, 2)
        self.assertAlmostEqual(args.servo_settings.latency_s, .2)
        self.assertAlmostEqual(args.step_limits.max_step_m, .30)

    def test_live_servo_run_arms_from_preview_and_stops_at_the_end(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            config = path / "cal.json"
            config.write_text(json.dumps(synthetic_calibration()))
            argv = ["run", "--method", "tape", "--stream", "http://camera/stream", "--preview", "--servo",
                    "--tape-planner", "ground", "--calibration", str(config), "--output-dir", str(path)]
            with patch.object(sys, "argv", argv):
                args = parse_args()
            capture = MagicMock(received_at=10., frame_id=1, error="", drive_mode="AUTONOMOUS")
            capture.read.return_value = True, lane((80, 119), (80, 43))
            capture.get.side_effect = lambda prop: 30. if prop == cv2.CAP_PROP_FPS else 0.
            sink = MagicMock(status={"state": "RUNNING", "left_pwm": 0, "right_pwm": 0})
            sink.publish.side_effect = lambda proposal, command=None: proposal
            with (patch("tape_run.LiveCapture", return_value=capture),
                  patch("esp32_drive.Esp32VelocitySink", return_value=sink) as velocity,
                  patch("esp32_drive.Esp32DriveSink") as discrete,
                  patch("blackbox.BlackBox") as box,
                  patch("tape_run.time.monotonic", return_value=10.01),
                  patch("tape_run.open_preview"), patch("tape_run.cv2.imshow"),
                  patch("tape_run.cv2.destroyAllWindows"),
                  patch("tape_run.preview_key", side_effect=[255, ord("a"), ord("s"), ord("q")])):
                box.return_value.path = path / "bb.jsonl"
                run_tape(args, args.stream)
            velocity.assert_called_once()
            discrete.assert_not_called()
            calls = sink.publish.call_args_list
            commands = [c.args[1] if len(c.args) > 1 else None for c in calls]
            self.assertEqual(commands[0].reason, "actuation_disarmed")
            self.assertEqual(commands[2].reason, "actuation_disarmed")
            self.assertFalse(commands[0].moving or commands[2].moving)
            self.assertIsNone(commands[-1])  # final stop: zeros
            self.assertEqual(calls[-1].args[0].reason, "user_exit")
            records = [json.loads(line) for line in next(path.glob("*.jsonl")).read_text().splitlines()]
            frames = [r for r in records if r["type"] == "frame"]
            self.assertEqual([f["actuation_armed"] for f in frames], [False, True, False])
            self.assertEqual(frames[0]["servo"]["left_pwm"], 0)


if __name__ == "__main__":
    unittest.main()
