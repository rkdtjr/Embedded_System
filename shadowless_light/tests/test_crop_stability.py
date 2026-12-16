import unittest
from types import SimpleNamespace
import numpy as np
from benchmarks.crop_stability import CropFilter,response,replay


class StabilityTest(unittest.TestCase):
    def test_timing(self):
        phase = 2*np.pi*np.arange(15,75)/30
        wave = 100 + 24*np.sin(phase-2*np.pi*.04)
        y = np.tile(wave[:,None],(1,4))
        y[:3] = np.nan
        self.assertAlmostEqual(response(y)['raw']['lag_ms'],40)
        self.assertAlmostEqual(response(y)['crop']['gain'],1)
        y[:20] = np.nan
        self.assertNotIn('crop',response(y))

    def test_wrap(self):
        f = CropFilter()
        d = SimpleNamespace(bbox_xyxy=np.array([0,0,40,80]),landmarks_px=np.zeros((21,2)))
        d.landmarks_px[9]=[-1,.01]
        f.update(d,0)
        d.landmarks_px[9]=[-1,-.01]
        box,lm=f.update(d,.033)
        self.assertLess(lm[9,0],-.99)
        np.testing.assert_allclose(box,[-20,0,60,80])

    def test_reset_after_loss(self):
        model=SimpleNamespace(pose_on_box=lambda img,b,l:(np.full((21,2),img),None))
        d=SimpleNamespace(bbox_xyxy=np.array([0,0,40,80]),landmarks_px=np.zeros((21,2)))
        out=replay(model,[(1,d,0),(2,None,.03),(4,d,.06)],lambda p:None)
        self.assertTrue(np.isnan(out[1]).all())
        self.assertTrue((out[2]==4).all())
