from dataclasses import replace
import unittest

import numpy as np

from shadowless_ai.hand_belief import HandWorldBelief
from shadowless_ai.kinematics import rot_x
from shadowless_ai.occlusion import finger_points, fingers_blocked, palm_blocked
from shadowless_ai.pose_controller import PalmSidePoseController, PoseControllerConfig


class WorkpieceTests(unittest.TestCase):
    def setUp(self):
        self.ctrl = PalmSidePoseController()
        self.state = replace(HandWorldBelief().state(), valid=True,
                             position_world=np.array([.22, 0., .075]),
                             radial_dir_world=np.array([1., 0., 0.]),
                             palm_normal_world=np.array([0., 0., 1.]))

    def test_disk_and_capsule_intersections_are_finite_segments(self):
        target = np.zeros(3)
        sources = np.array([[0., 0., .2], [.2, 0., .2], [0., 0., .05]])
        center = np.array([0., 0., .1])
        normal = np.array([0., 0., 1.])
        np.testing.assert_array_equal(palm_blocked(target, sources, center, normal, .05),
                                      [True, False, False])
        joints = np.full((21, 3), 1.)
        joints[5:9] = [0., .025, .1]
        joints[5] = [0., -.025, .1]
        np.testing.assert_array_equal(fingers_blocked(target, sources, joints, .009),
                                      [True, False, False])
        # Parallel overlapping segments and a bone behind the target.
        joints[5:9] = [0., 0., .3]
        joints[5] = [0., 0., .1]
        self.assertTrue(fingers_blocked(target, sources[:1], joints, .009)[0])
        self.assertFalse(fingers_blocked(target, sources[:1], -joints, .009)[0])

    def test_tangency_coplanar_and_degenerate_rays(self):
        # Treat contact with the boundary as occlusion.
        joints = np.tile([0., 0., 1.], (21, 1))
        joints[5] = [0., 0., -1.]
        normal = np.array([0., 0., 1.])
        for y, blocked in ((0., True), (1.-1e-9, True), (1., True), (1.+1e-9, False)):
            start = np.array([-2., y, 0.])
            end = np.array([[2., y, 0.]])
            self.assertEqual(fingers_blocked(start, end, joints, 1.)[0], blocked)
            self.assertEqual(palm_blocked(start, end, np.zeros(3), normal, 1.)[0], blocked)
        point = np.array([1., 0., .5])
        self.assertTrue(fingers_blocked(point, point[None], joints, 1.)[0])
        self.assertTrue(fingers_blocked(np.array([0., 0., .5]), np.array([[0., 0., 2.5]]),
                                        joints, 1.)[0])

    def test_front_then_side_rechecks_previous_command(self):
        for angle, mode in [(0., "FRONT"), (np.pi, "SIDE"), (0., "FRONT")]:
            state = replace(self.state, palm_normal_world=rot_x(angle)[:, 2])
            out = self.ctrl.compute(state, np.zeros(4))
            self.assertEqual(out.mode, mode)
            self.assertTrue(out.active)
            self.assertLessEqual(abs(out.emitter_distance_m - .21), .02)
            self.assertLess(out.aim_error_deg, 1.)
            self.assertEqual(out.palm_alignment > 0, mode == "FRONT")
            self.assertFalse(palm_blocked(out.work_target_world, out.emitter_pos_world[None],
                                         state.position_world, state.palm_normal_world, .05)[0])

    def test_obstructed_or_unreachable_holds_current_pose(self):
        now = np.radians([5., 1., -2., 3.])
        self.assertTrue(self.ctrl.compute(self.state, now).active)
        points = finger_points(self.state)
        points[8] = self.ctrl.workpiece_point(self.state)
        for state in (replace(self.state, landmarks_world=points),
                      replace(self.state, position_world=np.array([2., 0., .06]))):
            out = self.ctrl.compute(state, now)
            self.assertEqual(out.mode, "HOLD")
            self.assertFalse(out.active)
            self.assertFalse(out.feasible)
            np.testing.assert_allclose(out.q_target_rad, now)

    def test_custom_distance(self):
        ctrl = PalmSidePoseController(PoseControllerConfig(target_distance_m=.25, distance_tolerance_m=.005))
        out = ctrl.compute(self.state, np.zeros(4))
        self.assertTrue(out.active)
        self.assertLessEqual(abs(out.emitter_distance_m-.25), .005)
