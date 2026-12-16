import unittest

import numpy as np

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.postproc import BONES, PostProcessor, bone_ratios


def _hand(scale: float = 1.0) -> HandDetection:
    pts = np.random.default_rng(0).uniform(0, 100, (21, 3)) * scale
    return HandDetection(
        np.zeros(4, dtype=np.float32),
        0.9,
        pts[:, :2].astype(np.float32),
        None,
        None,
        "MP",
        pts[:, 2].astype(np.float32),
    )


def _broken(det: HandDetection) -> HandDetection:
    assert det.landmarks_px is not None and det.landmarks_z is not None
    rng = np.random.default_rng(1)
    pts = det.landmarks_px + rng.uniform(-80, 80, det.landmarks_px.shape).astype(np.float32)
    z = det.landmarks_z + rng.uniform(-80, 80, det.landmarks_z.shape).astype(np.float32)
    return HandDetection(det.bbox_xyxy, det.score, pts, None, None, "MP", z)


class PostProcessorTest(unittest.TestCase):
    def test_bone_ratios_scale_invariant_and_gate_drops_broken(self):
        det = _hand()
        assert det.landmarks_px is not None and det.landmarks_z is not None
        pts = np.column_stack((det.landmarks_px, det.landmarks_z))
        np.testing.assert_allclose(bone_ratios(pts), bone_ratios(3 * pts), rtol=1e-6)
        self.assertEqual(len(bone_ratios(pts)), len(BONES))

        pp = PostProcessor(hold_frames=0)
        for i in range(10):
            self.assertEqual(len(pp([_hand(1 + 0.01 * i)], i / 30)), 1)
        self.assertEqual(pp([_broken(_hand())], 10 / 30), [])
        self.assertEqual(pp.stats["gated"], 1)

    def test_dropout_resets_bone_reference_and_breaks_deadlock(self):
        pp = PostProcessor(hold_frames=1, gate_warmup=2)
        for i in range(2):
            self.assertEqual(len(pp([_broken(_hand())], i / 30)), 1)
        held = pp([_hand()], 2 / 30)
        self.assertTrue(held[0].hold)
        self.assertEqual(pp([_hand()], 3 / 30), [])
        recovered = pp([_hand()], 4 / 30)
        self.assertEqual(len(recovered), 1)
        self.assertFalse(recovered[0].hold)


if __name__ == "__main__":
    unittest.main()
