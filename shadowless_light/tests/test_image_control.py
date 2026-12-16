import unittest

import numpy as np

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.image_control import ImageController
from shadowless_ai.run import parse_args


class TestImageControl(unittest.TestCase):
    def test_defaults_and_optional_landmarker(self):
        base = ["--model-path", "detector", "--backend", "twostage"]
        opts = parse_args(base)
        self.assertEqual((opts.control_mode, opts.target_dist_mm), ("image2d", 336.))
        self.assertEqual(opts.backend, "twostage")
        hybrid = parse_args(base + ["--mp-hybrid", "--align", "--smooth-rotation",
                                    "--yolo-threads", "2"])
        self.assertEqual(hybrid.backend, "hybrid")
        self.assertEqual((hybrid.conf, hybrid.mp_presence_conf), (.30, .30))
        self.assertFalse(hybrid.smooth_rotation)
        world = parse_args(base + ["--control-mode", "world4axis"])
        self.assertEqual(world.target_dist_mm, 210.)

    def test_size_feedback_and_hold(self):
        ctrl = ImageController(target_mm=336., tolerance_mm=20., hand_scale=1.,
                               speed_deg_s=30., camera_yaw_deg=180.)
        points = np.zeros((21, 2))
        points[[5, 9, 17]] = np.array([[32., 90.], [4., 95.], [-42., 80.]]) * 2.
        det = HandDetection(np.zeros(4), .9, points, np.ones(21))
        center = np.array([291., 180.])
        t = 0.
        for _ in range(4):
            active, near = ctrl.step(center, det, 640, 360, t)
            t += .05
        self.assertTrue(active)
        self.assertGreater(near[1], 0.)  # too close: raise the arm
        self.assertLess(near[3], 0.)  # and pitch the wrist back onto the target
        # Spans become unreliable: the distance is held briefly, then dropped
        # and the arm stops climbing.
        det.landmarks_conf[:] = .1
        for _ in range(20):
            _, uncertain = ctrl.step(center, det, 640, 360, t)
            t += .05
        self.assertIsNone(ctrl.distance_mm)
        _, settled = ctrl.step(center, det, 640, 360, t)
        t += .05
        self.assertLess(abs(settled[1] - uncertain[1]), 1.)
        det.landmarks_conf[:] = 1.
        points *= .5
        for _ in range(10):
            _, far = ctrl.step(center, det, 640, 360, t)
            t += .05
        self.assertLess(far[1], settled[1])  # too far: lower the arm
        # A short dropout keeps following the plan; a long one holds still.
        active, _ = ctrl.step(None, None, 640, 360, t)
        self.assertTrue(active)
        active, hold = ctrl.step(None, None, 640, 360, t + 1.)
        self.assertFalse(active)
        active, again = ctrl.step(None, None, 640, 360, t + 1.05)
        self.assertFalse(active)
        np.testing.assert_array_equal(again, hold)
