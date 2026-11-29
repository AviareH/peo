"""Top-down planner on rendered views of the 90 cm square-cornered course."""

import json
import math
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from tape import TapeSettings
from tape_benchmark import course, render
from tape_geometry import Calibration, StepLimits
from tape_ground import GroundPlanner, Projector, GroundSettings, extract_segments, tape_mask, to_proposal
from tape_proposal import Proposal

# Fixed copy of a measured mount so tests do not change when the robot is recalibrated.
CALIBRATION = {
    "version": 1, "source_size": [640, 480], "processed_size": [640, 480], "rotate": 0,
    "valid_image_quad_px": [[195, 218], [458, 221], [580, 274], [84, 263]],
    "ground_quad_left_forward_m": [[.46, 1.1275], [-.48, 1.0825], [-.465, .6275], [.46, .6525]],
    "camera_offset_left_forward_m": [0, 0],
}
LIMITS = StepLimits(max_step_m=.30)
# Rendered views lack real camera detail, so they would read as a covered lens.
SYNTH = GroundSettings(min_sharpness=0)


def view(cal, **scene):
    return render(cal, course(**scene), np.random.default_rng(0), False)


class GroundPlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.mkdtemp()
        path = Path(folder) / "cal.json"
        path.write_text(json.dumps(CALIBRATION))
        cls.cal = Calibration.load(path)

    def plan(self, planner=None, **scene):
        planner = planner or GroundPlanner(SYNTH)
        return planner, planner.update(view(self.cal, **scene), self.cal, TapeSettings(), LIMITS)

    def test_segments_are_measured_in_metres(self):
        projector = Projector(self.cal, GroundSettings())
        frame = view(self.cal, offset=0, heading=0)
        segments = extract_segments(projector.birdseye(tape_mask(frame, TapeSettings())), projector,
                                    GroundSettings())
        sides = sorted(np.mean([s.a[0], s.b[0]]) for s in segments if abs(s.angle) < math.radians(10))
        self.assertGreaterEqual(len(sides), 2)
        # Tape centres sit 45 cm + half a tape width from the lane centre.
        self.assertAlmostEqual(sides[0], -.474, delta=.04)
        self.assertAlmostEqual(sides[-1], .474, delta=.04)

    def test_centred_lane_drives_straight_and_offset_lane_steers_back(self):
        _, route = self.plan(offset=0, heading=0)
        self.assertEqual(route.reason, "lane_follow")
        turn, drive = route.actions
        self.assertLess(abs(turn.angle_rad), math.radians(3))
        self.assertAlmostEqual(drive.distance_m, .30)
        self.assertAlmostEqual(route.centre, 0, delta=.04)
        for offset in (.15, -.15):
            with self.subTest(offset=offset):
                _, route = self.plan(offset=offset, heading=0)
                self.assertAlmostEqual(route.centre, offset, delta=.04)
                self.assertGreater(route.actions[0].angle_rad * offset, 0)  # steer toward the centre

    def test_single_visible_line_still_finds_the_centre(self):
        # 35 cm right of centre: the left tape is outside the view near the robot.
        _, route = self.plan(offset=.35, heading=0)
        self.assertIsNotNone(route.centre)
        self.assertAlmostEqual(route.centre, .35, delta=.06)
        self.assertGreater(route.actions[0].angle_rad, 0)

    def test_corner_ahead_sets_direction_and_pivot(self):
        for direction in (1, -1):
            with self.subTest(direction=direction):
                planner = GroundPlanner(SYNTH)
                for _ in range(3):
                    _, route = self.plan(planner, offset=0, heading=0, corner_at=.6, corner_dir=direction)
                self.assertEqual(route.reason, "corner_approach")
                self.assertEqual(route.turn_dir, direction)
                self.assertAlmostEqual(route.cross_ahead - .45, .6, delta=.06)
                self.assertLessEqual(route.actions[-1].distance_m, .30)

    def test_right_corner_turns_in_place_until_the_new_lane_is_ahead(self):
        planner = GroundPlanner(SYNTH)
        for distance in (.6, .45, .3, .15):
            _, route = self.plan(planner, offset=0, heading=0, corner_at=distance, corner_dir=-1)
            self.assertEqual(route.turn_dir, -1)
        _, route = self.plan(planner, offset=0, heading=0, corner_at=.03, corner_dir=-1)
        self.assertEqual(route.reason, "corner_turn")
        self.assertEqual(len(route.actions), 1)
        self.assertLess(route.actions[0].angle_rad, 0)  # right, in place
        self.assertAlmostEqual(route.actions[0].angle_rad, -LIMITS.max_turn_rad)
        # Robot has turned right 40 and then 80 degrees (the renderer's heading
        # rotates the course clockwise, so a right turn is a negative heading).
        for turned, remaining in ((40, 50), (80, 10)):
            _, route = self.plan(planner, offset=0, heading=-math.radians(turned), corner_at=0, corner_dir=-1)
            self.assertEqual(route.reason, "corner_turn", turned)
            self.assertAlmostEqual(math.degrees(route.actions[0].angle_rad), -min(remaining, 40), delta=4)
        _, route = self.plan(planner, offset=0, heading=-math.radians(90), corner_at=0, corner_dir=-1)
        self.assertIn(route.reason, ("lane_follow", "aligned"))
        self.assertFalse(planner.turning)

    def test_no_tape_or_no_calibration_stops(self):
        planner = GroundPlanner(SYNTH)
        blank = np.full((480, 640, 3), 128, np.uint8)
        route = planner.update(blank, self.cal, TapeSettings(), LIMITS)
        self.assertEqual((route.reason, route.actions), ("no_reliable_tape", ()))
        route = planner.update(view(self.cal, offset=0, heading=0), None, TapeSettings(), LIMITS)
        self.assertFalse(route.actions)
        base = Proposal("r:1", 1, 0., 10., "incompatible")
        self.assertEqual(to_proposal(base, route, None).reason, "calibration_incompatible")

    def test_covered_lens_stops_without_moving_or_forgetting_the_corner(self):
        planner = GroundPlanner(SYNTH)
        for _ in range(3):
            route = planner.update(view(self.cal, offset=0, heading=0, corner_at=.6, corner_dir=-1),
                                   self.cal, TapeSettings(), LIMITS)
        self.assertEqual(planner.corner_dir, -1)
        planner.cfg = GroundSettings()  # real sharpness threshold
        rng = np.random.default_rng(1)
        finger = cv2.GaussianBlur(rng.integers(90, 160, (480, 640, 3), dtype=np.uint8), (0, 0), 25)
        route = planner.update(finger, self.cal, TapeSettings(), LIMITS)
        self.assertEqual((route.reason, route.actions), ("camera_blocked", ()))
        self.assertEqual(planner.corner_dir, -1)

    def test_a_few_specks_are_not_enough_to_steer(self):
        planner = GroundPlanner(SYNTH)
        frame = np.full((480, 640, 3), 128, np.uint8)
        cv2.line(frame, (300, 300), (318, 300), (200, 120, 40), 3)
        route = planner.update(frame, self.cal, TapeSettings(), LIMITS)
        self.assertFalse(route.actions)

    def test_proposal_carries_actions_and_target(self):
        planner, route = self.plan(offset=0, heading=0)
        proposal = to_proposal(Proposal("r:1", 1, 0., 10., "valid"), route, planner._projector)
        self.assertEqual(proposal.status, "PROPOSED")
        self.assertEqual(proposal.actions, route.actions)
        self.assertAlmostEqual(math.hypot(*proposal.target_left_forward_m), .30)
        self.assertIsNotNone(proposal.target_px)


if __name__ == "__main__":
    unittest.main()


class SegmentMergeTests(unittest.TestCase):
    def test_sideways_line_fragments_stay_in_front(self):
        # Two fragments of one crossing line on either side of the +-90 degree fold.
        cfg = GroundSettings()
        cal = GroundPlannerTests.cal if hasattr(GroundPlannerTests, "cal") else None
        if cal is None:
            GroundPlannerTests.setUpClass()
            cal = GroundPlannerTests.cal
        projector = Projector(cal, cfg)
        bev = np.zeros(projector.size[::-1], np.uint8)
        y = int(round((cfg.max_forward_m - .8) / cfg.resolution_m))
        bev[y - 2:y + 3, 40:200] = 255
        bev[y - 3:y + 2, 100:220] = 255
        segments = extract_segments(bev, projector, cfg)
        self.assertTrue(segments)
        for s in segments:
            self.assertAlmostEqual(s.a[1], .8, delta=.05)
            self.assertAlmostEqual(s.b[1], .8, delta=.05)
