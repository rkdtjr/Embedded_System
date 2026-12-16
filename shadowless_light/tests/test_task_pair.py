import unittest
from unittest.mock import Mock
import numpy as np
from benchmarks.task_pair import score, track, GRIPS
from benchmarks.task_report import summarize
from shadowless_ai.backends.base import HandDetection


class TaskPairTest(unittest.TestCase):
    def setUp(self):
        self.gt = np.full((21, 2), -50.)
        self.gt[7:9] = [[100,100],[120,120]]
        self.all = np.ones(21,bool)

    def f1(self, pred):
        return score(self.gt, self.all, pred, self.all, 5)

    def test_outside_points_and_excess_predictions(self):
        self.assertEqual(self.f1(self.gt), 1.)
        pred = self.gt.copy()
        pred[0] = 30
        self.assertAlmostEqual(self.f1(pred), 4/5)
        self.assertEqual(self.f1(None), 0.)

    def test_finger_identity(self):
        pred = self.gt.copy()
        pred[[7,8]] = pred[[8,7]]
        self.assertEqual(self.f1(pred), 0.)

    def test_hold_is_not_tracking(self):
        frame = np.zeros((360,640,3), np.uint8)
        net = Mock()
        net.detect.side_effect = [[HandDetection(np.array([0,0,150,150]),1.,self.gt)], []]
        self.assertEqual(track('MP',net,[frame,frame]), (None,None))

    def test_summary_includes_misses(self):
        rows = [dict(group=g, metrics={'test':dict(f1=v,missing=not v)})
                for g in ('grip','partial') for v in (0,1)]
        for r in summarize(rows):
            self.assertEqual((r['score'],r['missing'],r['n']), (50.,1,2))

    def test_fixed_grips(self):
        keys = GRIPS.read_text().splitlines()
        self.assertEqual(len(keys),40)
        self.assertEqual(len(set(keys)),40)
