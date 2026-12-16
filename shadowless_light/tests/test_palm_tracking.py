import math
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.hardware_constants import CAMERA_FOVY_DEG
from shadowless_ai.image_control import ImageController, light_axis_camera, palm_normal_camera
from shadowless_ai.kinematics import forward_kinematics
from shadowless_ai.tracker import HybridTargetTracker


def hand(side="right", angle=-40.):
    # Right palm toward camera, index on the right of the unmirrored frame.
    pts = np.zeros((21, 3), np.float32)
    pts[5] = [.035, -.090, 0.]
    pts[17] = [-.035, -.090, 0.]
    pts[9] = [0., -.095, 0.]
    if side == "left":
        pts[:, 0] *= -1.
    rot = cv2.Rodrigues(np.array([0., math.radians(angle), 0.]))[0]
    xyz = pts @ rot.T
    return HandDetection(np.array([50, 50, 250, 250]), .98,
                         (xyz[:, :2]*1400 + [300, 230]).astype(np.float32),
                         np.ones(21), xyz, side)


class TestPalmTracking(unittest.TestCase):
    def test_mirrored_anatomy_and_degenerate(self):
        for side in ("left", "right"):
            n = palm_normal_camera(hand(side))
            self.assertGreater(n[0], .6)
            self.assertLess(n[2], -.7)
        d = hand()
        d.world_landmarks[:] = 0
        self.assertIsNone(palm_normal_camera(d))
        self.assertIsNone(palm_normal_camera(hand(None)))

    def test_tracking_preserves_metric_vectors(self):
        det = hand()
        tracker = HybridTargetTracker(track_mode="always", coast_timeout_sec=0.)
        frame = np.zeros((360, 640, 3), np.uint8)
        out = tracker.update(frame, [det], 0.)
        np.testing.assert_allclose(out.detection.world_landmarks, det.world_landmarks)
        self.assertEqual(out.detection.handedness, "right")
        self.assertFalse(tracker.update(frame, [], .03).valid)

    def test_lamp_moves_onto_palm_side(self):
        # The hand stays fixed in the world while the lamp moves; each frame is
        # rendered from the commanded joints.
        size, focal = (640, 360), 180 / math.tan(math.radians(CAMERA_FOVY_DEG) / 2)
        local = hand(angle=0.).world_landmarks.astype(float)
        work = np.array([.23, -.01, 0.])
        for tilt, mounting in [(-30., 180.), (30., 180.), (-30., 0.)]:
            rot = cv2.Rodrigues(np.array([math.radians(tilt), 0., 0.]))[0] @ np.diag([1., -1., -1.])
            normal = rot @ [0., 0., -1.]
            controller = ImageController(target_mm=260., tolerance_mm=20., hand_scale=1.,
                                         speed_deg_s=30., camera_yaw_deg=mounting)

            def render():
                fk = forward_kinematics(np.radians(controller.angles), camera_yaw_deg=mounting)
                cam = (work + local @ rot.T - fk.p_camera) @ fk.R_world_cam
                px = focal * cam[:, :2] / cam[:, 2:] + np.array(size) / 2
                det = HandDetection(np.zeros(4), .9, px.astype(np.float32), np.ones(21),
                                    (local @ rot.T) @ fk.R_world_cam, "right")
                return px[:9].mean(0), det, fk

            for i in range(2):
                _, q = controller.step(*render()[:2], *size, i * .05)
            self.assertLess(abs(q[0]), 1.)  # handedness not yet confirmed
            for i in range(2, 500):
                _, q = controller.step(*render()[:2], *size, i * .05)
            fk = render()[2]
            light = fk.p_emitter - work
            align = math.degrees(math.acos(light @ normal / np.linalg.norm(light)))
            # Tilting about -X turns the palm toward +Y, reached with positive J1.
            self.assertGreater(-np.sign(tilt) * q[0], 20.)
            self.assertLess(align, 15.)
            active, held = controller.step(None, None, *size, 30.)
            self.assertFalse(active)
            self.assertIsNone(controller.light_axis)
            np.testing.assert_array_equal(held, q)

    def test_radial_thumb_uses_knuckle_line_and_thumb_mcp(self):
        pts = np.zeros((21, 3))
        # Middle and ring MCPs sit off the index-little chord; the fitted line
        # stays along +x but passes 5 mm higher, so the little MCP's foot does too.
        pts[[17, 13, 9, 5]] = [[-.04, 0., 0.], [-.013, .01, 0.], [.013, .01, 0.], [.04, 0., 0.]]
        pts[2] = [-.04, .085, 0.]
        pts[4] = [.5, -.5, .5]  # thumb tip is ignored
        det = HandDetection(np.zeros(4), .9, None, None, pts, None)
        np.testing.assert_allclose(light_axis_camera(det, "radial-thumb"),
                                   np.array([1., 1., 0.]) / math.sqrt(2.), atol=1e-9)
        np.testing.assert_allclose(light_axis_camera(det, "ulnar"), [-1., 0., 0.])
        # Reversed point order still orients the line from little to index.
        flipped = pts.copy()
        flipped[:, 0] *= -1.
        det = HandDetection(np.zeros(4), .9, None, None, flipped, None)
        np.testing.assert_allclose(light_axis_camera(det, "radial-thumb"),
                                   np.array([-1., 1., 0.]) / math.sqrt(2.), atol=1e-9)

    def test_radial_axis_needs_no_handedness(self):
        size, focal = (640, 360), 180 / math.tan(math.radians(CAMERA_FOVY_DEG) / 2)
        local = hand(angle=0.).world_landmarks.astype(float)
        work = np.array([.23, -.01, 0.])
        # Palm up with the index side (local +x) turned toward world +Y.
        rot = cv2.Rodrigues(np.array([0., 0., math.pi / 2]))[0] @ np.diag([1., -1., -1.])
        for axis, sign, metric in (("radial", 1., True), ("ulnar", -1., True),
                                   ("radial", 1., False)):
            controller = ImageController(target_mm=260., tolerance_mm=20., hand_scale=1.,
                                         speed_deg_s=30., camera_yaw_deg=180., light_axis=axis)
            for i in range(500):
                fk = forward_kinematics(np.radians(controller.angles), camera_yaw_deg=180.)
                cam = (work + local @ rot.T - fk.p_camera) @ fk.R_world_cam
                px = focal * cam[:, :2] / cam[:, 2:] + np.array(size) / 2
                # Without metric landmarks the axis comes from 2D keypoints.
                det = HandDetection(np.zeros(4), .9, px.astype(np.float32), np.ones(21),
                                    (local @ rot.T) @ fk.R_world_cam if metric else None, None)
                _, q = controller.step(px[:9].mean(0), det, *size, i * .05)
                if i == 0 and metric:
                    np.testing.assert_allclose(fk.R_world_cam @ controller.light_axis,
                                               [0., sign, 0.], atol=1e-6)
            self.assertGreater(sign * q[0], 20.)
            self.assertLess(controller.align_error_deg, 25.)

    def test_hybrid_rejects_low_presence_and_undoes_crop_rotation(self):
        from shadowless_ai.backends.hybrid_backend import HybridYOLOMediaPipeBackend
        model = object.__new__(HybridYOLOMediaPipeBackend)
        model._yolo = Mock()
        model._yolo.detect.return_value = [hand()]
        model._presence_threshold = .3
        model._inp_idx, model._kpts_idx, model._presence_idx, model._side_idx, model._metric_idx = range(5)
        inv = np.array([[0., -2., 400.], [2., 0., 0.]], dtype=np.float32)
        model._compute_crop_affine = Mock(return_value=(cv2.invertAffineTransform(inv), inv))
        model._interp = Mock()
        outputs = {1: np.full((21, 3), 112.), 2: np.array([.29]),
                   3: np.array([.95]), 4: hand().world_landmarks}
        model._interp.get_tensor.side_effect = lambda idx: outputs[idx].copy()
        frame = np.zeros((360, 640, 3), np.uint8)
        self.assertEqual(model.detect(frame), [])
        outputs[2][0] = .30
        result, = model.detect(frame)
        n = palm_normal_camera(result)
        self.assertAlmostEqual(n[0], 0.)
        self.assertGreater(n[1], .6)
        self.assertAlmostEqual(n[2], palm_normal_camera(hand())[2])
        outputs[2][0] = .299
        self.assertEqual(model.detect(frame), [])
