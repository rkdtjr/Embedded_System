import unittest

import numpy as np

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.postproc import BONES, PostProcessor, bone_ratios


def hand(scale=1., z=True):
    pts = np.random.default_rng(0).uniform(0, 100, (21, 3)) * scale
    return HandDetection(np.zeros(4), .9, pts[:, :2].astype(np.float32), None, None, "right", "MP",
                         pts[:, 2].astype(np.float32) if z else None)


def broken(det):
    pts = det.landmarks_px.copy()
    z = det.landmarks_z.copy()
    rng = np.random.default_rng(1)
    pts += rng.uniform(-80, 80, pts.shape)
    z += rng.uniform(-80, 80, z.shape)
    return HandDetection(det.bbox_xyxy, det.score, pts, None, None, "right", "MP", z)


class PostProcessorTest(unittest.TestCase):
    def test_bone_ratios_ignore_scale(self):
        pts = np.column_stack((hand().landmarks_px, hand().landmarks_z))
        np.testing.assert_allclose(bone_ratios(pts), bone_ratios(3 * pts), rtol=1e-6)
        self.assertEqual(len(bone_ratios(pts)), len(BONES))

    def test_gate_drops_broken_skeleton_after_warmup(self):
        pp = PostProcessor(hold_frames=0)
        for i in range(10):
            self.assertEqual(len(pp([hand(scale=1 + .01 * i)], i / 30)), 1)
        self.assertEqual(pp([broken(hand())], 10 / 30), [])
        self.assertEqual(pp.stats["gated"], 1)
        self.assertEqual(len(pp([hand()], 11 / 30)), 1)

    def test_no_depth_skips_gate(self):
        pp = PostProcessor(hold_frames=0, gate_warmup=1)
        pp([hand(z=False)], 0.)
        bad = broken(hand())
        bad.landmarks_z = None
        self.assertEqual(len(pp([bad], .1)), 1)

    def test_hold_bridges_short_gap_then_drops(self):
        pp = PostProcessor(hold_frames=2)
        first = pp([hand()], 0.)[0]
        for i in (1, 2):
            held = pp([], i / 30)
            self.assertTrue(held[0].hold)
            np.testing.assert_allclose(held[0].landmarks_px, first.landmarks_px)
        self.assertEqual(pp([], 3 / 30), [])
        self.assertFalse(pp([hand()], 4 / 30)[0].hold)

    def test_smoothing_damps_jitter(self):
        pp = PostProcessor()
        rng = np.random.default_rng(2)
        out_px, out_world, out_z = [], [], []
        base_world = np.random.default_rng(3).uniform(-0.1, 0.1, (21, 3)).astype(np.float32)
        for i in range(60):
            det = hand()
            det.landmarks_px = det.landmarks_px + rng.normal(0, 3, det.landmarks_px.shape).astype(np.float32)
            det.world_landmarks = base_world + rng.normal(0, 0.01, base_world.shape).astype(np.float32)
            det.landmarks_z = det.landmarks_z + rng.normal(0, 3, det.landmarks_z.shape).astype(np.float32)
            res = pp([det], i / 30)[0]
            out_px.append(res.landmarks_px)
            out_world.append(res.world_landmarks)
            out_z.append(res.landmarks_z)
        self.assertLess(float((np.array(out_px[20:]) - hand().landmarks_px).std()), .6 * 3)
        self.assertLess(float((np.array(out_world[20:]) - base_world).std()), .6 * 0.01)
        self.assertLess(float((np.array(out_z[20:]) - hand().landmarks_z).std()), .6 * 3)

    def test_dropout_resets_bone_reference_and_breaks_deadlock(self):
        pp = PostProcessor(hold_frames=1, gate_warmup=2)
        for i in range(2):
            self.assertEqual(len(pp([broken(hand())], i / 30)), 1)
        # First clean frame is gated against poisoned ref (bridges via hold), second drops & resets ref.
        held = pp([hand()], 2 / 30)
        self.assertTrue(held[0].hold)
        self.assertEqual(pp([hand()], 3 / 30), [])
        # Next clean frame re-initializes the bone reference cleanly instead of staying locked out.
        recovered = pp([hand()], 4 / 30)
        self.assertEqual(len(recovered), 1)
        self.assertFalse(recovered[0].hold)

    def test_smooth_disabled_passes_raw_points(self):
        pp = PostProcessor(smooth=False)
        d0 = hand()
        d1 = hand(scale=1.5)
        pp([d0], 0.0)
        out = pp([d1], 1 / 30)[0]
        np.testing.assert_allclose(out.landmarks_px, d1.landmarks_px)

if __name__ == "__main__":
    unittest.main()
