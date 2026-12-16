from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.backends.twostage_backend import TwoStageAmodalBackend, _reliable_palm_angle_rad
from shadowless_ai.geometry import estimate_target
from shadowless_ai.tracker import HybridTargetTracker
from training.joint_index import DTYPE, relative
from training.joint_pose import JointPose, JointDataset, objective
from training.pose_data import IMAGENET_MEAN, IMAGENET_STD, AmodalSimCCLoss, seed_worker
from training.train_joint import export


class TestJointPose(unittest.TestCase):
    def test_data(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            path = base/'img.jpg'
            cv2.imwrite(str(path), np.random.default_rng(42).integers(256, size=(300,300,3),dtype=np.uint8))
            r = np.zeros(1,dtype=DTYPE)
            r['path'] = bytes(path)
            r['box'] = [.2,.2,.8,.8]
            r['points'] = [.5,.5,2]
            r['points'][0,9,0] = .7
            xyz = np.tile([20,10,1000,1],(21,1))
            xyz[9] = [110,10,1020,1]
            r['spatial'] = relative(xyz, np.arange(21), .001)
            np.save(base/'data.npy', r)
            ds = JointDataset(base/'data.npy',False,True)
            _, _, _, target = ds[0]
            np.testing.assert_allclose(target[9], [0,-.09,.02,9/270],atol=1e-6)
            flipped, = ds.with_crop_targets((),0,np.eye(2),True,270)
            np.testing.assert_allclose(flipped[9], [-.09,0,.02,9/270], atol=1e-6)
            for seed in range(12):
                np.random.seed(seed)
                a, *original = JointDataset(base/'data.npy',True,False)[0]
                np.random.seed(seed)
                b, *optimized = JointDataset(base/'data.npy',True,True)[0]
                norm = (b.numpy().astype('f')/255 - IMAGENET_MEAN)/IMAGENET_STD
                np.testing.assert_allclose(a,norm.transpose(2,0,1),atol=1e-6)
                for before,after in zip(original,optimized):
                    torch.testing.assert_close(before,after)

    def test_missing_labels(self):
        out = [torch.zeros(2,21,*shape,requires_grad=True) for shape in [(384,),(384,),(),(3,),()]]
        spatial = torch.ones(2,21,4)
        spatial[0].fill_(float('nan'))
        criterion = AmodalSimCCLoss()
        loss = objective(out,torch.zeros(2,21,2),torch.full((2,21),2.),spatial,criterion)
        loss.backward()
        for x in out:
            self.assertTrue(torch.isfinite(x.grad).all())
        for x in out[3:]:
            self.assertEqual(x.grad[0].abs().sum(),0.)
            self.assertGreater(x.grad[1].abs().sum(),0.)

    def test_export_and_rotation(self):
        model = JointPose(pretrained=False).eval()
        with TemporaryDirectory() as folder, patch('shadowless_ai.backends.twostage_backend.YOLOHandBackend'):
            path=Path(folder)/'test.onnx'
            export(model,path)
            net=TwoStageAmodalBackend('unused',path,align=True,pose_threads=1)
            self.assertTrue(net.has_joint_depth)
            x=torch.randn(1,3,192,192)
            got=net._pose_sess.run(None,{'image':x.numpy()})
            with torch.no_grad():
                for a,b in zip(model(x),got):
                    np.testing.assert_allclose(a.numpy(),b,atol=.001,rtol=.001)
            np.testing.assert_allclose(got[3][0,0],0.)
            pts=np.zeros((21,2),dtype='f')
            pts[9,0]=20
            box=np.array([60,60,140,140],dtype='f')
            net._detector.detect.return_value=[HandDetection(box,.95,pts)]
            got[3][0,9] = [0,-.09,.02]
            got[4][0,9] = .1
            with patch.object(net._pose_sess,'run',return_value=got):
                det,=net.detect(np.zeros((200,200,3),np.uint8))
                np.testing.assert_allclose(det.world_landmarks[9],[.09,0,.02],atol=1e-6)
                self.assertAlmostEqual(det.landmarks_z[9],12.,places=4)

            # Unreliable wrist/MCP9 (low conf, collapsed span, or missing landmarks) skips rotation safely.
            net.toggle_rotation()
            for bad_pts, bad_conf in [
                (None, None),
                (np.zeros((21, 2), dtype='f'), None),
                (pts, np.zeros(21, dtype='f')),
            ]:
                self.assertIsNone(_reliable_palm_angle_rad(bad_pts, bad_conf))
                net._detector.detect.return_value = [HandDetection(box, .95, bad_pts, bad_conf)]
                with patch.object(net._pose_sess, 'run', return_value=got):
                    det, = net.detect(np.zeros((200, 200, 3), np.uint8))
                    # Without rotation, crop axes equal camera axes so vector stays unchanged.
                    np.testing.assert_allclose(det.world_landmarks[9], [0, -.09, .02], atol=1e-6)

    def test_seed_worker_diverges(self):
        draws = []
        for s in (100, 101):
            torch.manual_seed(s)
            seed_worker(0)
            draws.append(np.random.rand())
        self.assertNotEqual(draws[0], draws[1])

    def test_objective_excludes_zero_wrist(self):
        out = [torch.zeros(1, 21, 384), torch.zeros(1, 21, 384), torch.zeros(1, 21),
               torch.zeros(1, 21, 3), torch.zeros(1, 21)]
        target = torch.zeros(1, 21, 4)
        target[:, 1:, :3] = 0.1
        target[:, 1:, 3] = 0.5
        simcc = lambda *a: (torch.zeros(()),)
        # All 20 non-wrist joints have unit normalized error across all 4 channels => exact 1.0.
        self.assertAlmostEqual(objective(out, None, None, target, simcc).item(), 1.0, places=6)

    def test_geometry_confidence_guard_and_tracker_hold(self):
        pts = np.full((21, 2), 100.0, dtype=np.float32)
        pts[4] = [900.0, 900.0]
        pts[8] = [920.0, 920.0]
        conf = np.ones(21, dtype=np.float32)
        conf[[4, 8]] = 0.1
        det = HandDetection(np.array([80, 80, 120, 120], np.float32), .9, pts, conf)
        est = estimate_target(det, prev_pinching=False, track_mode="always")
        self.assertEqual(est.mode, "fallback")
        np.testing.assert_allclose(est.target_xy, [100.0, 100.0], atol=1e-4)

        held_det = HandDetection(np.array([80, 80, 120, 120], np.float32), .9, pts, np.ones(21, np.float32), hold=True)
        out = HybridTargetTracker(track_mode="always").update(np.zeros((10, 10, 3), np.uint8), [held_det], 0.0)
        self.assertEqual(out.state, "HOLD")
        self.assertFalse(out.valid)
        self.assertTrue(out.detection.hold)
