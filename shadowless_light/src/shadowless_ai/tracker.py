from dataclasses import dataclass

import numpy as np

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.filters import OneEuroFilterArray
from shadowless_ai.geometry import estimate_target


@dataclass(slots=True)
class TrackerOutput:
    state: str
    valid: bool
    target_xy: np.ndarray | None
    hand_scale: float
    detection: HandDetection | None


class HybridTargetTracker:
    """Selects the primary hand, computes work target, and optionally smooths 2D-only landmarks."""

    def __init__(self, *, kpt_min_cutoff: float = 1.0, kpt_beta: float = 0.007) -> None:
        self._kpt_filter = OneEuroFilterArray(min_cutoff=kpt_min_cutoff, beta=kpt_beta)
        self._bbox_filter = OneEuroFilterArray(min_cutoff=kpt_min_cutoff, beta=kpt_beta)
        self.smooth_kpts_enabled = True

    def _reset(self) -> None:
        self._kpt_filter.reset()
        self._bbox_filter.reset()

    def update(
        self,
        frame_rgb: np.ndarray,
        detections: list[HandDetection],
        t_sec: float,
    ) -> TrackerOutput:
        if not self.smooth_kpts_enabled:
            self._reset()
        if detections:
            raw_det = max(detections, key=lambda d: d.score)
            if raw_det.hold:
                return TrackerOutput(
                    state="HOLD",
                    valid=False,
                    target_xy=None,
                    hand_scale=0.0,
                    detection=raw_det,
                )
            if self.smooth_kpts_enabled:
                smooth_bbox = self._bbox_filter.filter(raw_det.bbox_xyxy, t_sec)
                smooth_kpts = (
                    self._kpt_filter.filter(raw_det.landmarks_px, t_sec)
                    if raw_det.landmarks_px is not None
                    else None
                )
            else:
                smooth_bbox = raw_det.bbox_xyxy
                smooth_kpts = raw_det.landmarks_px
            det = HandDetection(
                bbox_xyxy=smooth_bbox,
                score=raw_det.score,
                landmarks_px=smooth_kpts,
                landmarks_conf=raw_det.landmarks_conf,
                world_landmarks=raw_det.world_landmarks,
                handedness=raw_det.handedness,
                source_tag=raw_det.source_tag,
                landmarks_z=raw_det.landmarks_z,
                hold=raw_det.hold,
            )
            est = estimate_target(det)
            return TrackerOutput(
                state="TRACKING" if est.valid else "HOLD",
                valid=est.valid,
                target_xy=est.target_xy,
                hand_scale=est.hand_scale,
                detection=det,
            )

        self._reset()
        return TrackerOutput(
            state="HOLD",
            valid=False,
            target_xy=None,
            hand_scale=0.0,
            detection=None,
        )
