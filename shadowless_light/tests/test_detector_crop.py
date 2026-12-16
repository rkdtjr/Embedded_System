import unittest
from unittest.mock import patch
import numpy as np
from training.train_amodal_hand_pose import AmodalHandCrop, Instances


class TestCrop(unittest.TestCase):
    def test_resize(self):
        crop = AmodalHandCrop(1,0)
        for norm in [False, True]:
            pts = np.full((1,21,3),[120,80,2],dtype=np.float32)
            pts[0,0,0] = 20
            inst = Instances(np.array([[10,20,280,180]],dtype=np.float32),
                             np.zeros((0,1000,2),'f'),pts,bbox_format='xyxy',normalized=False)
            if norm:
                inst.normalize(320,240)
            with patch.object(crop,'_sample_closeup_box',return_value=(80,40,240,160)):
                out = crop(dict(img=np.zeros((240,320,3),'uint8'),instances=inst))
            self.assertEqual(out['img'].shape[:2],(240,320))
            if norm:
                inst.denormalize(320,240)
            np.testing.assert_allclose(inst.keypoints[0,:2],[[-120,80,1],[80,80,2]],atol=.001)
            np.testing.assert_allclose(inst.bboxes,[[0,0,320,240]])
