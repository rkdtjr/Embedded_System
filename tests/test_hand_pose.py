import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.backends.twostage_backend import TwoStageAmodalBackend, _reliable_palm_angle_rad
from shadowless_ai.geometry import estimate_target
from shadowless_ai.observation import radial_thumb_axis_camera
from train.build_index import DTYPE, relative
from train.hand_pose import HandPose3D, HandPoseDataset, objective
from train.pose_data import AmodalSimCCLoss, IMAGENET_MEAN, IMAGENET_STD, camera_edge
from train.train_pose import export


class TestHandPose(unittest.TestCase):
    def test_3d_rotation_flip_and_camera_edge(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            path = base / "img.jpg"
            cv2.imwrite(str(path), np.random.default_rng(42).integers(256, size=(300, 300, 3), dtype=np.uint8))
            r = np.zeros(1, dtype=DTYPE)
            r["path"] = bytes(path)
            r["box"] = [0.2, 0.2, 0.8, 0.8]
            r["points"] = [0.5, 0.5, 2]
            r["points"][0, 9, 0] = 0.7
            xyz = np.tile([20, 10, 1000, 1], (21, 1))
            xyz[9] = [110, 10, 1020, 1]
            r["spatial"] = relative(xyz, np.arange(21), 0.001)
            np.save(base / "data.npy", r)
            ds = HandPoseDataset(base / "data.npy", False, True)
            _, _, _, target = ds[0]
            np.testing.assert_allclose(target[9], [0, -0.09, 0.02, 9 / 270], atol=1e-6)
            (flipped,) = ds.with_crop_targets((), 0, np.eye(2), True, 270)
            np.testing.assert_allclose(flipped[9], [-0.09, 0, 0.02, 9 / 270], atol=1e-6)

            np.random.seed(0)
            a, *orig = HandPoseDataset(base / "data.npy", True, False)[0]
            np.random.seed(0)
            b, *opt = HandPoseDataset(base / "data.npy", True, True)[0]
            norm = (b.numpy().astype("f") / 255 - IMAGENET_MEAN) / IMAGENET_STD
            np.testing.assert_allclose(a, norm.transpose(2, 0, 1), atol=1e-6)
            for before, after in zip(orig, opt, strict=True):
                torch.testing.assert_close(before, after)

        img = np.zeros((100, 100, 3), np.uint8)
        box = np.array([10, 10, 90, 90])
        pts = np.column_stack([np.arange(10, 91, 4)] * 2 + [np.full(21, 2.0)])
        pts[0, 2] = 0
        for edge in range(4):
            crop, bbox, shifted = camera_edge(img, box, pts, edge, 0.5)
            axis = edge % 2
            self.assertEqual(crop.shape[1 - axis], 50)
            self.assertEqual(bbox[axis + 2] - bbox[axis], 40)
            np.testing.assert_allclose(shifted[:, axis], pts[:, axis] - (50 if edge < 2 else 0))

    def test_3d_loss_mask_and_wrist_exclusion(self):
        out = [torch.zeros(2, 21, *shape, requires_grad=True) for shape in [(384,), (384,), (), (3,), ()]]
        spatial = torch.ones(2, 21, 4)
        spatial[0].fill_(float("nan"))
        loss = objective(out, torch.zeros(2, 21, 2), torch.full((2, 21), 2.0), spatial, AmodalSimCCLoss())
        loss.backward()
        for tensor in out:
            assert tensor.grad is not None
            self.assertTrue(torch.isfinite(tensor.grad).all())
        for tensor in out[3:]:
            assert tensor.grad is not None
            self.assertEqual(tensor.grad[0].abs().sum(), 0.0)
            self.assertGreater(tensor.grad[1].abs().sum(), 0.0)

        out0 = [torch.zeros(1, 21, 384), torch.zeros(1, 21, 384), torch.zeros(1, 21),
                torch.zeros(1, 21, 3), torch.zeros(1, 21)]
        target = torch.zeros(1, 21, 4)
        target[:, 1:, :3] = 0.1
        target[:, 1:, 3] = 0.5
        self.assertAlmostEqual(objective(out0, None, None, target, lambda *_a: (torch.zeros(()),)).item(), 1.0, places=6)

    def test_onnx_export_rotation_undo_and_guard(self):
        model = HandPose3D(pretrained=False).eval()
        with TemporaryDirectory() as folder, patch("shadowless_ai.backends.twostage_backend.YOLOHandBackend"):
            path = Path(folder) / "test.onnx"
            export(model, path)
            net = TwoStageAmodalBackend(Path("unused"), path, align=True, pose_threads=1)
            x = torch.randn(1, 3, 192, 192)
            got = cast(list[np.ndarray], net._pose_sess.run(None, {"image": x.numpy()}))
            with torch.no_grad():
                for a, b in zip(model(x), got, strict=True):
                    np.testing.assert_allclose(a.numpy(), b, atol=0.002, rtol=0.002)
            pts = np.zeros((21, 2), dtype="f")
            pts[9, 0] = 20
            box = np.array([60, 60, 140, 140], dtype="f")
            net._detector.detect.return_value = [HandDetection(box, 0.95, pts)]  # type: ignore[attr-defined]
            got[3][0, 9] = [0, -0.09, 0.02]
            got[4][0, 9] = 0.1
            with patch.object(net._pose_sess, "run", return_value=got):
                (det,) = net.detect(np.zeros((200, 200, 3), np.uint8))
                assert det.world_landmarks is not None and det.landmarks_z is not None
                np.testing.assert_allclose(det.world_landmarks[9], [0.09, 0, 0.02], atol=1e-6)
                self.assertAlmostEqual(float(det.landmarks_z[9]), 12.0, places=4)
            self.assertIsNone(_reliable_palm_angle_rad(pts, np.zeros(21, dtype="f")))
            self.assertIsNone(_reliable_palm_angle_rad(np.zeros((21, 2), dtype="f"), None))

    def test_radial_thumb_axis_and_geometry_conf_guard(self):
        pts3 = np.zeros((21, 3))
        pts3[[17, 13, 9, 5]] = [[-0.04, 0, 0], [-0.013, 0.01, 0], [0.013, 0.01, 0], [0.04, 0, 0]]
        pts3[2] = [-0.04, 0.085, 0]
        axis = radial_thumb_axis_camera(HandDetection(np.zeros(4, np.float32), 0.9, None, None, pts3))
        assert axis is not None
        np.testing.assert_allclose(axis, np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0), atol=1e-9)

        pts2 = np.full((21, 2), 100.0, dtype=np.float32)
        pts2[4], pts2[8] = [900.0, 900.0], [920.0, 920.0]
        conf = np.ones(21, dtype=np.float32)
        conf[[4, 8]] = 0.1
        est = estimate_target(HandDetection(np.array([80, 80, 120, 120], np.float32), 0.9, pts2, conf))
        assert est.target_xy is not None
        self.assertEqual(est.mode, "fallback")
        np.testing.assert_allclose(est.target_xy, [100.0, 100.0], atol=1e-4)

    def test_roi_tracking_interval_and_fallback(self):
        model = HandPose3D(pretrained=False).eval()
        with TemporaryDirectory() as folder, patch("shadowless_ai.backends.twostage_backend.YOLOHandBackend"):
            path = Path(folder) / "test.onnx"
            export(model, path)
            net = TwoStageAmodalBackend(Path("unused"), path, align=True, det_interval=3, pose_threads=1)
            frame = np.zeros((200, 200, 3), np.uint8)
            box = np.array([60, 60, 140, 140], dtype=np.float32)
            yolo_pts = np.full((21, 2), 100.0, dtype=np.float32)
            yolo_pts[9] = [100.0, 80.0]
            net._detector.detect.return_value = [HandDetection(box, 0.92, yolo_pts)]  # type: ignore[attr-defined]

            valid_kpts = np.linspace(70.0, 130.0, 21, dtype=np.float32)
            valid_kpts = np.stack([valid_kpts, valid_kpts], axis=-1)
            valid_conf = np.full(21, 0.9, dtype=np.float32)
            valid_world = np.zeros((21, 3), dtype=np.float32)
            valid_world[[5, 9, 17], 1] = -0.08
            valid_depth = np.zeros(21, dtype=np.float32)

            with patch.object(net, "_pose", return_value=(valid_kpts, valid_conf, valid_world, valid_depth)):
                r0 = net.detect(frame)
                r1 = net.detect(frame)
                r2 = net.detect(frame)
                r3 = net.detect(frame)
            self.assertEqual([r[0].source_tag for r in (r0, r1, r2, r3)],
                             ["Joint-3D", "Joint-3D track", "Joint-3D track", "Joint-3D"])
            self.assertEqual(net._detector.detect.call_count, 2)  # type: ignore[attr-defined]

            # Low-confidence tracked pose triggers immediate YOLO fallback on the same frame.
            low_conf = np.full(21, 0.1, dtype=np.float32)
            net._detector.detect.return_value = []  # type: ignore[attr-defined]
            with patch.object(net, "_pose", return_value=(valid_kpts, low_conf, valid_world, valid_depth)):
                r4 = net.detect(frame)
            self.assertEqual(r4, [])
            self.assertEqual(net._detector.detect.call_count, 3)  # type: ignore[attr-defined]

            # Implausible palm scale triggers fallback too, and toggle_tracking disables skipping.
            net._detector.detect.return_value = [HandDetection(box, 0.92, yolo_pts)]  # type: ignore[attr-defined]
            with patch.object(net, "_pose", return_value=(valid_kpts, valid_conf, valid_world, valid_depth)):
                net.detect(frame)
            net._detector.detect.return_value = []  # type: ignore[attr-defined]
            with patch.object(net, "_pose", return_value=(valid_kpts, valid_conf, np.zeros((21, 3), np.float32), valid_depth)):
                self.assertEqual(net.detect(frame), [])

            net.toggle_tracking()
            net._detector.detect.return_value = [HandDetection(box, 0.92, yolo_pts)]  # type: ignore[attr-defined]
            with patch.object(net, "_pose", return_value=(valid_kpts, valid_conf, valid_world, valid_depth)):
                self.assertEqual(net.detect(frame)[0].source_tag, "Joint-3D")
                self.assertEqual(net.detect(frame)[0].source_tag, "Joint-3D")
