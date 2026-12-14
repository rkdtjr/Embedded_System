import unittest
import numpy as np

from benchmarks.public_pose import Metrics


class PublicScores(unittest.TestCase):
    def test_single_visible_tip_miss_and_outside(self):
        scores = Metrics()
        gt = np.zeros((21, 2))
        visible = np.arange(21) == 12
        outside = np.arange(21) == 4
        pred = gt.copy()
        pred[12, 0] = 8
        scores.add(pred, gt, visible, outside, 100)
        scores.add(None, gt, visible, outside, 100)
        result = scores.report()
        self.assertEqual(result['tips'], {'n': 2, 'pck': [0., .5, .5]})
        self.assertEqual(result['outside']['pck'], [.5, .5, .5])
        self.assertEqual(result['with_prediction'], 1)

    def test_no_eligible_tips(self):
        scores = Metrics()
        zeros = np.zeros(21, bool)
        scores.add(None, np.zeros((21, 2)), zeros, zeros, 100)
        self.assertIsNone(scores.report()['tips']['pck'])
