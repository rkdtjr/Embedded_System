"""Clean up detector output before tracking: drop implausible skeletons, bridge
short gaps, then smooth the points.

Follows hand_tracking/postproc.py on the lamp-control branch.
"""
from dataclasses import replace

import numpy as np

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.filters import OneEuroFilterArray

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (0, 17), (13, 17), (17, 18), (18, 19),
         (19, 20)]
PALM = [4, 8, 16, 17]  # indices into BONES: 0-5, 5-9, 0-17, 13-17


def bone_ratios(pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, np.float64)
    lengths = np.array([np.linalg.norm(p[a] - p[b]) for a, b in BONES])
    return lengths / max(float(lengths[PALM].mean()), 1e-6)


class PostProcessor:
    def __init__(self, *, min_cutoff: float = 1.5, beta: float = .06, hold_frames: int = 5,
                 gate: float = .45, gate_warmup: int = 10, smooth: bool = True):
        """Drop implausible 3D skeletons, bridge short gaps, and smooth 2D/3D landmarks."""
        self._filter = OneEuroFilterArray(min_cutoff=min_cutoff, beta=beta)
        self._world_filter = OneEuroFilterArray(min_cutoff=min_cutoff, beta=beta)
        self._z_filter = OneEuroFilterArray(min_cutoff=min_cutoff, beta=beta)
        self.smooth_enabled = smooth
        self.hold_frames, self.gate, self.gate_warmup = hold_frames, gate, gate_warmup
        self._ref = None
        self._n_ref = 0
        self._last = None
        self._miss = 0
        self.stats = {"out": 0, "hold": 0, "gated": 0, "none": 0}

    def _reset_filters(self) -> None:
        self._filter.reset()
        self._world_filter.reset()
        self._z_filter.reset()

    def _plausible(self, det: HandDetection) -> bool:
        if not self.gate or det.landmarks_z is None or det.landmarks_px is None:
            return True
        # 3D keeps bone lengths when the hand is turned edge-on to the camera.
        ratios = bone_ratios(np.column_stack((det.landmarks_px[:, :2], det.landmarks_z)))
        if self._ref is None:
            self._ref, self._n_ref = ratios, 1
            return True
        dev = float(np.median(np.abs(np.log((ratios + 1e-6) / (self._ref + 1e-6)))))
        if self._n_ref >= self.gate_warmup and dev > self.gate:
            return False
        blend = .05 if self._n_ref >= self.gate_warmup else .3
        self._ref = (1 - blend) * self._ref + blend * ratios
        self._n_ref += 1
        return True

    def __call__(self, detections: list[HandDetection], t_sec: float) -> list[HandDetection]:
        det = max(detections, key=lambda d: d.score) if detections else None
        if det is not None and not self._plausible(det):
            self.stats["gated"] += 1
            det = None
        if det is None:
            self._miss += 1
            if self._last is not None and self._miss <= self.hold_frames:
                self.stats["hold"] += 1
                return [replace(self._last, hold=True, source_tag=f"{self._last.source_tag} hold")]
            self._reset_filters()
            # Reset bone-ratio reference on full dropout so a poisoned warmup never deadlocks recovery.
            self._ref = None
            self._n_ref = 0
            self._last = None
            self.stats["none"] += 1
            return []
        self._miss = 0
        if not self.smooth_enabled:
            self._reset_filters()
        else:
            updates = {}
            if det.landmarks_px is not None:
                updates["landmarks_px"] = self._filter.filter(det.landmarks_px[:, :2], t_sec)
            if det.world_landmarks is not None:
                updates["world_landmarks"] = self._world_filter.filter(det.world_landmarks, t_sec)
            if det.landmarks_z is not None:
                updates["landmarks_z"] = self._z_filter.filter(det.landmarks_z, t_sec)
            if updates:
                det = replace(det, **updates)
        self._last = replace(det, hold=False)
        self.stats["out"] += 1
        return [self._last]
