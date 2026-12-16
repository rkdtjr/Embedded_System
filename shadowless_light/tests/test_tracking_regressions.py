import threading
import unittest

import numpy as np

from shadowless_ai.camera import PiCamera2Source
from shadowless_ai.hand_belief import HandWorldBelief
from shadowless_ai.kinematics import PinholeCameraModel, forward_kinematics, rot_x
from shadowless_ai.pose_controller import PalmSidePoseController, WorldControlPipeline
from test_world_control import _synthetic_detection


class TestTrackingRegressions(unittest.TestCase):
    def setUp(self):
        self.fk = forward_kinematics(np.zeros(4), camera_yaw_deg=180)
        self.cam = PinholeCameraModel.from_fovy(640, 360)
        self.pos = np.array([.21, 0., .07])
        self.det = _synthetic_detection(self.pos, rot_x(-.85), self.fk, self.cam)

    def test_no_duplicate_frame(self):
        source = object.__new__(PiCamera2Source)
        source._cond = threading.Condition()
        source._running = True
        source._latest_rgb = np.zeros((2, 2, 3))
        source._latest_ts = 1.
        source._last_read_seq = 0
        source._seq = 1
        self.assertTrue(source.read()[0])
        self.assertEqual(source.read(), (False, None))

    def test_hold_and_watchdog(self):
        for gap, limit in ((.05, 1.5), (1., 9.)):
            pipe = WorldControlPipeline(handedness_mode='right', camera_yaw_deg=180, coast_timeout_sec=0.)
            def step(t, det=None):
                return pipe.step(det, frame_width=640, frame_height=360, t_capture_sec=t)
            self.assertTrue(step(0., self.det).control.active)
            hold = step(gap)
            self.assertFalse(hold.control.active)
            self.assertAlmostEqual(np.max(np.abs(np.degrees(hold.q_est_rad))), limit)
            np.testing.assert_allclose(hold.q_est_rad, step(gap + 1.).q_est_rad)

    def test_auto_palm_up_and_down(self):
        for hand in ('left', 'right'):
            for angle in (0., np.pi):
                rot = rot_x(angle)
                det = _synthetic_detection(self.pos, rot, self.fk, self.cam, handedness=hand)
                state = HandWorldBelief()
                for i in range(8):
                    belief = state.update(det, i/20, self.fk, self.cam)
                self.assertEqual(belief.handedness, hand)
                self.assertGreater(belief.palm_normal_world @ rot[:, 2], .95)

    def test_filtered_aim_matches_fk(self):
        ctrl = PalmSidePoseController()
        for y in (-.06, .06):
            det = _synthetic_detection(self.pos + [0., y, 0.], rot_x(np.pi), self.fk, self.cam)
            belief = HandWorldBelief(handedness_mode='right').update(det, 0., self.fk, self.cam)
            out = ctrl.compute(belief, np.zeros(4))
            self.assertTrue(out.active)
            fk = forward_kinematics(out.q_target_rad)
            np.testing.assert_allclose(out.emitter_pos_world, fk.p_emitter)
            v = out.work_target_world - fk.p_emitter
            self.assertAlmostEqual(out.aim_error_deg, np.degrees(np.arccos(fk.emitter_axis @ v / np.linalg.norm(v))))

    def test_jump_does_not_refresh_stale_position(self):
        state = HandWorldBelief(handedness_mode="right", coast_timeout_sec=0.)
        for i in range(61):
            state.update(self.det, i/30, self.fk, self.cam)
        moved = _synthetic_detection(self.pos + [0., .09, 0.], rot_x(-.85), self.fk, self.cam)
        first = state.update(moved, 2.033, self.fk, self.cam)
        self.assertFalse(first.valid)
        second = state.update(moved, 2.066, self.fk, self.cam)
        self.assertTrue(second.valid)
        self.assertAlmostEqual(second.position_world[1], .09, delta=.015)
