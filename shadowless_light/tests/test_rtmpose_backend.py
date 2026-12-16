import importlib.util
import sys
import unittest
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np

if importlib.util.find_spec("rtmlib") is None:
    sys.modules["rtmlib"] = ModuleType("rtmlib")
    sys.modules["rtmlib"].Hand = None
from shadowless_ai.backends import rtmpose_backend  # noqa: E402
from shadowless_ai.run import parse_args  # noqa: E402


class TestRTMPoseBackend(unittest.TestCase):
    def test_low_keypoint_scores_are_not_hands(self):
        with patch.object(rtmpose_backend, "RTMLibHand", Mock()):
            backend = rtmpose_backend.RTMPoseHandBackend(det_conf=.3)
        hand = backend._hand
        self.assertEqual(hand.det_model.score_thr, .3)
        hand.det_model.return_value = np.array([[0., 0., 640., 360.], [10., 10., 90., 90.]])
        kpts = np.zeros((2, 21, 2))
        hand.pose_model.return_value = (kpts, np.array([np.full(21, .25), np.full(21, .8)]))
        dets = backend.detect(np.zeros((360, 640, 3), np.uint8))
        self.assertEqual(len(dets), 1)
        np.testing.assert_allclose(dets[0].landmarks_conf, .8)
        self.assertAlmostEqual(dets[0].score, .8, places=6)

    def test_cli_needs_no_model_path(self):
        args = parse_args(["--backend", "rtmpose", "--light-axis", "radial-thumb"])
        self.assertEqual((args.backend, args.model_path), ("rtmpose", None))
        with self.assertRaises(SystemExit):
            parse_args(["--backend", "yolo"])


if __name__ == "__main__":
    unittest.main()
