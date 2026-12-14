import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from shadowless_ai.backends.twostage_backend import TwoStageAmodalBackend
from shadowless_ai.models.direct_pose import DirectLoss
from training.train_simcc_pose import AmodalHandCropDataset


class TestAlignedPose(unittest.TestCase):
    def test_depth_mask(self):
        target = torch.zeros(2,21,3)
        target[0,:,2] = torch.nan
        pred = torch.ones_like(target,requires_grad=True)
        loss = DirectLoss()(pred,torch.zeros(2,21),target,torch.full((2,21),2.))[0]
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue((pred.grad[0,:,2]==0).all())
        self.assertTrue((pred.grad[1,:,2]>0).all())
        self.assertTrue((pred.grad[:,:,:2]>0).all())

    def test_alignment_depth_and_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'00032560.jpg'
            cv2.imwrite(str(p),np.zeros((100,100,3),np.uint8))
            xy = np.linspace([.16,.55],[.72,.29],21,dtype='f')
            pts = np.column_stack((xy,np.full(21,2,'f')))
            box = np.array([.1,.1,.9,.9],'f')
            item = (p,box,pts)
            z = np.arange(21,dtype='f')[None]
            _,coords,_ = AmodalHandCropDataset([item],augment=False,align=True,depth_px=(p.parent,z))[0]
            self.assertAlmostEqual(coords[0,0].item(),coords[9,0].item(),places=5)
            self.assertLess(coords[9,1],coords[0,1])
            np.testing.assert_allclose(coords[:,2],z[0]/120,atol=1e-6)
            class Session:
                def run(self,*args):
                    return coords.numpy()[None],np.zeros((1,21))
            backend = object.__new__(TwoStageAmodalBackend)
            backend._align = backend._direct = True
            backend._pose_imgsz,backend._crop_scale = 192,1.5
            backend._pose_sess,backend._inp_name = Session(),'image'
            pred,_ = backend.pose_on_box(cv2.imread(str(p)),box*100,xy*100)
            np.testing.assert_allclose(pred,xy*100,atol=2e-5)

    def test_mix_keeps_epoch_size(self):
        from training.train_simcc_pose import mix_training_sources
        base = ['base'] * 100
        extra = [['real'] * 5, ['synthetic'] * 30]
        mixed = mix_training_sources(base,extra,42)
        self.assertEqual([mixed.count(k) for k in ['base','real','synthetic']],[60,20,20])
        self.assertEqual(mixed,mix_training_sources(base,extra,42))
        self.assertEqual(base,['base'] * 100)
