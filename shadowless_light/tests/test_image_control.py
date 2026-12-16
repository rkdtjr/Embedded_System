import unittest

import numpy as np

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.image_control import SIZE_EMA, ImageController, palm_points_in_view
from shadowless_ai.run import parse_args


def palm(scale=1., centre=(320., 180.)):
    """Palm keypoints whose spans read about 481 * 95 / (95 * scale) mm away."""
    pts = np.tile(np.asarray(centre), (21, 1))
    offsets = {0: (0., 48.), 5: (24., -48.), 9: (0., -47.), 13: (-18., -45.), 17: (-36., -40.)}
    for i, (dx, dy) in offsets.items():
        pts[i] = np.asarray(centre) + np.array([dx, dy]) * scale
    return HandDetection(np.zeros(4), .9, pts, np.ones(21))


def controller():
    return ImageController(target_mm=336., tolerance_mm=20., hand_scale=1.,
                           speed_deg_s=45., camera_yaw_deg=180.)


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


class TestDistanceGuards(unittest.TestCase):
    def test_size_ema_weights_each_frame(self):
        ctrl = controller()
        centre = np.array([320., 180.])
        ctrl.step(centre, palm(1.), 640, 360, 0.)
        d0 = ctrl.distance_mm
        ctrl.step(centre, palm(1.2), 640, 360, .1)
        raw = d0 / 1.2
        expected = 1. / (1. / d0 + SIZE_EMA * (1. / raw - 1. / d0))
        self.assertAlmostEqual(ctrl.distance_mm, expected, places=6)

    def test_sudden_shrink_blocks_approach_until_size_returns(self):
        ctrl = controller()
        centre = np.array([320., 180.])
        t = 0.
        for _ in range(5):  # close hand, nearer than the goal
            ctrl.step(centre, palm(1.6), 640, 360, t)
            t += .05
        near = ctrl.distance_mm
        self.assertLess(near, 336.)
        for _ in range(5):  # suddenly reads as a hand far away
            ctrl.step(centre, palm(.6), 640, 360, t)
            t += .05
            self.assertTrue(ctrl.shrink_locked)
            self.assertLessEqual(ctrl.distance_mm, near + 1e-6)
        ctrl.step(centre, palm(1.5), 640, 360, t)
        self.assertFalse(ctrl.shrink_locked)

    def test_shrink_lock_expires(self):
        ctrl = controller()
        centre = np.array([320., 180.])
        ctrl.step(centre, palm(1.6), 640, 360, 0.)
        t = .05
        while t < 2.6:  # retriggers within the 0.3 s window, then 2 s
            ctrl.step(centre, palm(.6), 640, 360, t)
            t += .05
        self.assertFalse(ctrl.shrink_locked)
        self.assertGreater(ctrl.distance_mm, 336.)

    def test_cropped_palm_backs_off(self):
        self.assertEqual(palm_points_in_view(palm(), 640, 360), 5)
        edge = palm(centre=(645., 180.))
        self.assertEqual(palm_points_in_view(edge, 640, 360), 2)
        steady, cropped = controller(), controller()
        target = np.array([320., 180.])
        for k in range(10):
            _, a = steady.step(target, palm(1.), 640, 360, k * .05)
            _, b = cropped.step(target, edge, 640, 360, k * .05)
        self.assertTrue(cropped.palm_cropped)
        self.assertFalse(steady.palm_cropped)
        self.assertGreater(b[1], a[1])  # raises the arm away from the hand
