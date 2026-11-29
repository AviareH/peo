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

    def test_pivot_with_unknown_direction_stops(self):
        self.settle(route(cross_ahead=.8))
        command = self.step(route(cross_ahead=.47))
        self.assertEqual((command.left, command.right, command.reason), (0, 0, "pivot_direction_unknown"))

    def test_corner_turn_spins_and_stops_before_the_target(self):
        for direction in (1, -1):
            with self.subTest(direction=direction):
                self.servo = ServoController(self.cfg)
                lead = math.degrees(self.cfg.turn_lead_rad)
                command = self.step(route("turn", heading=direction * math.radians(90), turn_dir=direction))
                self.assertEqual(command.phase, "corner")
                self.assertEqual((command.left, command.right),
                                 (-direction * self.cfg.min_turn_pwm, direction * self.cfg.min_turn_pwm))
                for degrees in (85, 70, 40, lead + 3):
                    command = self.step(route("turn", heading=direction * math.radians(degrees), turn_dir=direction))
                    self.assertEqual(command.phase, "corner")
                    self.assertGreaterEqual(direction * command.right, self.cfg.min_turn_pwm)
                    self.assertEqual(command.left, -command.right)
                self.assertEqual(command.right, direction * self.cfg.turn_pwm)  # ramped up to full
                command = self.step(route("turn", heading=direction * math.radians(lead - 1), turn_dir=direction))
                self.assertEqual((command.left, command.right, command.reason), (0, 0, "corner_done"))
                # The planner still says turn with a small residual: steer while driving.
                command = self.settle(route("turn", heading=direction * math.radians(5), turn_dir=direction), 5)
                self.assertEqual(command.phase, "follow")
                self.assertGreater(min(command.left, command.right), 0)

    def test_corner_follows_the_new_lane_when_the_planner_still_reports_the_old_one(self):
        self.settle(route("approach", cross_ahead=.7, turn_dir=1))
        command = self.step(route("approach", cross_ahead=.46, turn_dir=1))
        self.assertEqual(command.phase, "corner")
        self.assertAlmostEqual(command.remaining_deg, 90, delta=1)
        # Rotating left, the old lane appears to the right; the new one is a quarter turn over.
        command = self.step(route("approach", heading=math.radians(-30), cross_ahead=.5, turn_dir=1))
        self.assertAlmostEqual(command.remaining_deg, 60, delta=.5)
        # Planner switches to the new lane: same estimate, no jump.
        command = self.step(route("turn", heading=math.radians(55), turn_dir=1))
        self.assertAlmostEqual(command.remaining_deg, 55, delta=.5)
        self.assertEqual(command.phase, "corner")

    def test_blind_turn_keeps_turning_then_gives_up(self):
        self.step(route("turn", heading=math.radians(90), turn_dir=1))
        blind = route("turn", heading=None, turn_dir=1, reason="corner_turn_blind")
        command = self.step(blind)
        self.assertEqual(command.phase, "blind")
        self.assertLess(command.remaining_deg, 90)
        lost = route("lost", heading=None, reason="no_reliable_tape")
        command = self.step(lost)
        self.assertEqual(command.phase, "blind")
        self.assertGreater(command.right, 0)
        # Lines reappear: tracking resumes from the dead-reckoned estimate.
        command = self.step(route("follow", heading=math.radians(80)))
        self.assertEqual(command.phase, "corner")
        self.assertAlmostEqual(command.remaining_deg, 80, delta=.5)
        for _ in range(int(self.cfg.blind_turn_s / .2) + 2):
            command = self.step(lost, dt=.2)
            if not command.moving:
                break
        self.assertFalse(command.moving)
        self.assertIn(command.reason, ("corner_blind_timeout", "corner_done", "corner_turn_timeout"))

    def test_corner_times_out(self):
        self.step(route("turn", heading=math.radians(90), turn_dir=1))
        for _ in range(30):
            command = self.step(route("turn", heading=math.radians(90), turn_dir=1), dt=.2)
            if not command.moving:
                break
        self.assertEqual(command.reason, "corner_turn_timeout")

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
        for degrees in (90, 60, 30, 5):
            command = self.step(route("turn", heading=math.radians(degrees), turn_dir=1))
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


class ServoCliTests(unittest.TestCase):
    common = ["run.py", "--method", "tape", "--stream", "http://camera/stream",
              "--calibration", "camera_calibration.json"]

    def test_servo_needs_ground_planner_and_excludes_other_actuation(self):
        for extra in (["--servo"], ["--servo", "--tape-planner", "ground", "--actuate-encoders"],
                      ["--servo", "--tape-planner", "ground", "--servo-min-pwm", "200"]):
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
