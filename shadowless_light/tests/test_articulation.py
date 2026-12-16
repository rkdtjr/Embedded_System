import unittest
import numpy as np
import torch
from benchmarks.articulation import angles
from training.train_amodal_hand_pose import normalized_smooth_l1


class TestBends(unittest.TestCase):
    def test_angles(self):
        pts = np.zeros((21,3))
        pts[5:9] = [[0,0,0],[1,0,0],[1,1,0],[1,2,0]]
        a,l = angles(pts)
        np.testing.assert_allclose(a[0],[90,0])
        self.assertEqual(l[1,0],0)

    def test_scale_and_large_errors(self):
        p = torch.tensor([[[-10.,0.],[20.,0.]]],requires_grad=True)
        box = torch.tensor([[0.,0.,10.,8.]])
        def loss(s):
            return normalized_smooth_l1(p*s, torch.zeros_like(p),box*s,torch.tensor([[True,False]]))
        torch.testing.assert_close(loss(1),loss(2))
        loss(1).backward()
        self.assertLess(p.grad[0,0,0],0)
        self.assertTrue((p.grad[0,1]==0).all())
