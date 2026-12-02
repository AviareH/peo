"""Obstacle detection and detours on rendered 3D scenes of the taped lane."""

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from obstacle_sim import Box, Camera, Scene
from obstacles import (ObstacleDetector, ObstacleSettings, corridor_overlap, drive_clearance,
                       lane_detour, turn_is_clear)
from tape import TapeSettings
from tape_geometry import Calibration, StepLimits
from tape_ground import GroundPlanner, GroundSettings, Projector, tape_mask

LIMITS = StepLimits(max_step_m=.30)
SYNTH = GroundSettings(min_sharpness=0)  # rendered floors lack real camera detail
CFG = ObstacleSettings()


class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.mkdtemp()
        cls.cal = Calibration.load(Camera().calibration(Path(folder) / "cal.json"))
        cls.projector = Projector(cls.cal, GroundSettings())

    def drive(self, boxes, steps=20, step_m=.03, yaw=0.):
        """Drive straight up the lane; return the detector's last view and the true pose."""
        scene, rng, detector = Scene(boxes), np.random.default_rng(3), ObstacleDetector()
        view = pose = None
        for i in range(steps):
            pose = (0., i * step_m, yaw)
            frame = scene.render(pose, rng)
            view = detector.update(frame, tape_mask(frame, TapeSettings()), self.projector)
        return detector, view, pose

    def test_box_distance_and_width_are_measured(self):
        box = Box(.10, 1.3, .25, .20, .20)  # 10 cm right of centre, near face at 1.20 m
        detector, view, pose = self.drive([box])
        near = 1.20 - pose[1]
        self.assertGreater(len(view.points), 5)
        self.assertAlmostEqual(view.points[:, 1].min(), near, delta=.05)
        # Robot frame is + left, so the box spans -0.225 .. +0.025. Memory cells are 5 cm and a
        # sighting also counts for the cells around it, so edges may read up to a cell wider
        # (the safe side).
        self.assertAlmostEqual(view.points[:, 0].min(), -.225, delta=.07)
        self.assertAlmostEqual(view.points[:, 0].max(), .025, delta=.07)
        self.assertTrue(view.footprints)
        self.assertGreater(view.footprints[0].z_obs_mm, 0)

    def test_blue_obstacle_between_blue_lines_is_not_excluded_as_tape(self):
        blue_box = Box(.05, 1.3, .18, .20, .24, (200, 120, 40))
        _, view, _ = self.drive([blue_box])
        self.assertGreater(len(view.points), 0)
        self.assertTrue(any(footprint.width_mm > 50 for footprint in view.footprints))

    def test_clear_floor_and_flat_marks_are_not_obstacles(self):
        flat = Box(-.05, 1.1, .20, .15, .002, (40, 40, 40))  # a dark mark painted on the floor
        for boxes in ([], [flat]):
            with self.subTest(boxes=len(boxes)):
                _, view, _ = self.drive(boxes, steps=25)
                self.assertEqual(len(view.points), 0)

    def test_floor_motion_is_measured(self):
        detector, view, pose = self.drive([], steps=21)  # 0.60 m straight
        self.assertEqual(view.odometry, "ok")
        self.assertAlmostEqual(detector.pose[1, 2], pose[1], delta=.02)
        self.assertAlmostEqual(detector.pose[0, 2], 0, delta=.02)

    def test_obstacle_is_remembered_after_it_leaves_the_view(self):
        box = Box(-.28, 1.0, .12, .12, .20)  # beside the robot's path on the right
        scene, rng, detector = Scene([box]), np.random.default_rng(4), ObstacleDetector()
        for i in range(36):  # drive 1.05 m: the box ends up beside the robot, out of view
            frame = scene.render((0., i * .03, 0.), rng)
            view = detector.update(frame, tape_mask(frame, TapeSettings()), self.projector)
        self.assertGreater(len(view.points), 0)
        self.assertLess(view.points[:, 1].min(), .2)        # now alongside, not ahead
        self.assertAlmostEqual(np.median(view.points[:, 0]), .28, delta=.06)

    def plan(self, boxes, frames=12):
        planner = GroundPlanner(SYNTH, obstacles=CFG)
        scene, rng = Scene(boxes), np.random.default_rng(5)
        route = None
        for i in range(frames):  # stand still: detections build up over a few frames
            route = planner.update(scene.render((0., 0., 0.), rng), self.cal, TapeSettings(), LIMITS)
        return route

    def test_planner_steers_round_a_box_in_the_lane(self):
        for x, side in ((.10, 1), (-.10, -1)):  # box right of centre -> pass on the left, and back
            with self.subTest(box_x=x):
                route = self.plan([Box(x, 1.0, .25, .20, .25)])
                self.assertEqual(route.obstacle_status, "detour")
                self.assertEqual(route.reason, "obstacle_detour")
                self.assertGreater(route.actions[0].angle_rad * side, 0)
                self.assertGreater((route.detour - route.centre) * side, .2)

    def test_planner_drives_normally_without_obstacles(self):
        route = self.plan([], frames=4)
        self.assertEqual(route.obstacle_status, "clear")
        self.assertEqual(route.reason, "lane_follow")

    def test_planner_avoids_150_mm_footprint_but_ignores_200_mm_footprint(self):
        overlapping = self.plan([Box(.15, 1.0, .06, .20, .24)])
        outside = self.plan([Box(.20, 1.0, .06, .20, .24)])
        self.assertEqual(overlapping.obstacle_status, "detour")
        self.assertEqual(outside.obstacle_status, "clear")
        self.assertEqual(outside.reason, "lane_follow")


class DetourTests(unittest.TestCase):
    def test_metric_corridor_gate_triggers_at_150_mm_but_not_200_mm(self):
        self.assertTrue(corridor_overlap(150.))
        self.assertFalse(corridor_overlap(200.))
        self.assertTrue(corridor_overlap(200., width_mm=100.))

    def test_clear_lane_keeps_the_centre(self):
        self.assertEqual(lane_detour(np.zeros((0, 2)), 0., 0., None, CFG), (0., 0, "clear"))
        outside = np.array([[.70, .8]])  # beyond the tape, e.g. a chair leg
        self.assertEqual(lane_detour(outside, 0., 0., None, CFG)[2], "clear")

    def test_obstacle_pushes_the_path_to_the_side_with_room(self):
        lateral, side, status = lane_detour(np.array([[.10, .9], [.20, .9]]), 0., 0., None, CFG)
        self.assertEqual((side, status), (-1, "detour"))
        self.assertLessEqual(lateral, .10 - CFG.radius_m)  # body edge clears the obstacle
        lateral, side, _ = lane_detour(np.array([[-.15, .9]]), 0., 0., None, CFG)
        self.assertEqual(side, 1)
        self.assertGreaterEqual(lateral, -.15 + CFG.radius_m)

    def test_keeps_the_same_side_once_committed(self):
        centre_box = np.array([[.0, .9]])
        _, first, _ = lane_detour(centre_box, 0., 0., None, CFG)
        _, again, _ = lane_detour(centre_box + [.02 * first, 0], 0., 0., None, CFG, previous_side=first)
        self.assertEqual(again, first)

    def test_full_width_obstacle_blocks_the_lane(self):
        wall = np.column_stack((np.linspace(-.5, .5, 30), np.full(30, .9)))
        self.assertEqual(lane_detour(wall, 0., 0., None, CFG)[2], "blocked")

    def test_obstacles_past_the_corner_line_are_ignored(self):
        beyond = np.array([[0., 1.2]])
        self.assertEqual(lane_detour(beyond, 0., 0., 1.0, CFG)[2], "clear")

    def test_things_seen_through_the_tape_are_outside_the_course(self):
        from tape_ground import Segment, inside_course
        left_tape = Segment((.47, .40), (.47, 1.10), 0.)
        points = np.array([[.80, .70],    # wall beyond the left tape
                           [.20, .70],    # in the lane
                           [.75, .25]])   # beyond the tape, seen past its near end (blind zone)
        kept = inside_course(points, (left_tape,), heading=0.)
        self.assertEqual(kept.tolist(), [[.20, .70]])

    def test_drive_stops_short_by_the_clearance(self):
        box = np.array([[0., .80]])
        self.assertAlmostEqual(drive_clearance(box, 0., CFG), .80 - CFG.front_reach_m - CFG.clearance_m)
        self.assertEqual(drive_clearance(box, math.radians(40), CFG), math.inf)  # heading away from it

    def test_turning_needs_room_for_the_front_corners(self):
        self.assertTrue(turn_is_clear(np.array([[0., .60]]), CFG))
        self.assertFalse(turn_is_clear(np.array([[.15, .25]]), CFG))  # inside the front-corner circle


if __name__ == "__main__":
    unittest.main()
