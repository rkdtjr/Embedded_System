from dataclasses import dataclass

import numpy as np

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.filters import OneEuroFilter2D, OneEuroFilterArray
from shadowless_ai.geometry import estimate_target


@dataclass(slots=True)
class TrackerOutput:
    state: str
    valid: bool
    target_xy: np.ndarray | None
    light_dir_xy: np.ndarray | None
    pinching: bool
    pinch_ratio: float
    hand_scale: float
    detection: HandDetection | None


class HybridTargetTracker:
    """Target state machine with optional One Euro smoothing when PostProcessor is inactive."""

    def __init__(
        self,
        *,
        track_mode: str = "pinch",
        min_cutoff: float = 1.2,
        beta: float = 0.04,
        kpt_min_cutoff: float = 1.0,
        kpt_beta: float = 0.007,
    ) -> None:
        self._track_mode = track_mode
        self._filter = OneEuroFilter2D(min_cutoff=min_cutoff, beta=beta)
        self._kpt_filter = OneEuroFilterArray(min_cutoff=kpt_min_cutoff, beta=kpt_beta)
        self._bbox_filter = OneEuroFilterArray(min_cutoff=kpt_min_cutoff, beta=kpt_beta)
        self.smooth_kpts_enabled = True
        self._pinching = False

    def _reset(self) -> None:
        self._filter.reset()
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
                    light_dir_xy=None,
                    pinching=self._pinching,
                    pinch_ratio=1.0,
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
            est = estimate_target(
                det,
                prev_pinching=self._pinching,
                track_mode=self._track_mode,
            )
            self._pinching = est.pinching

            if est.valid and est.target_xy is not None:
                filtered = self._filter.filter(est.target_xy, t_sec) if self.smooth_kpts_enabled else est.target_xy
                return TrackerOutput(
                    state="TRACKING",
                    valid=True,
                    target_xy=filtered,
                    light_dir_xy=est.light_dir_xy,
                    pinching=est.pinching,
                    pinch_ratio=est.pinch_ratio,
                    hand_scale=est.hand_scale,
                    detection=det,
                )

            self._filter.reset()
            return TrackerOutput(
                state="IDLE",
                valid=False,
                target_xy=None,
                light_dir_xy=None,
                pinching=est.pinching,
                pinch_ratio=est.pinch_ratio,
                hand_scale=est.hand_scale,
                detection=det,
            )

        self._pinching = False
        self._reset()
        return TrackerOutput(
            state="HOLD",
            valid=False,
            target_xy=None,
            light_dir_xy=None,
            pinching=False,
            pinch_ratio=1.0,
            hand_scale=0.0,
            detection=None,
        )
