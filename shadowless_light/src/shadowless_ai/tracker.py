from dataclasses import dataclass

import cv2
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
    """State machine + One Euro Filter + Lucas-Kanade optical flow coasting on dropout."""

    def __init__(
        self,
        *,
        track_mode: str = "pinch",
        coast_timeout_sec: float = 0.30,
        min_cutoff: float = 1.2,
        beta: float = 0.04,
        kpt_min_cutoff: float = 1.0,
        kpt_beta: float = 0.007,
    ) -> None:
        self._track_mode = track_mode
        self._coast_timeout_sec = coast_timeout_sec
        self._filter = OneEuroFilter2D(min_cutoff=min_cutoff, beta=beta)
        self._kpt_filter = OneEuroFilterArray(min_cutoff=kpt_min_cutoff, beta=kpt_beta)
        self._bbox_filter = OneEuroFilterArray(min_cutoff=kpt_min_cutoff, beta=kpt_beta)
        self.smooth_kpts_enabled = True

        self._pinching = False
        self._last_valid_time: float | None = None
        self._last_target_xy: np.ndarray | None = None
        self._last_light_dir: np.ndarray | None = None
        self._last_hand_scale: float = 0.0
        self._prev_gray: np.ndarray | None = None

    def _coast_optical_flow(self, gray: np.ndarray, pt: np.ndarray) -> np.ndarray | None:
        if self._prev_gray is None:
            return pt
        p0 = np.array([[[float(pt[0]), float(pt[1])]]], dtype=np.float32)
        p1, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            gray,
            p0,
            None,
            winSize=(21, 21),
            maxLevel=3,
        )
        if status is None or status[0, 0] != 1:
            return None
        h, w = gray.shape[:2]
        x, y = float(p1[0, 0, 0]), float(p1[0, 0, 1])
        if 0.0 <= x < w and 0.0 <= y < h:
            return np.array([x, y], dtype=np.float32)
        return None

    def update(
        self,
        frame_rgb: np.ndarray,
        detections: list[HandDetection],
        t_sec: float,
    ) -> TrackerOutput:
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)

        if not self.smooth_kpts_enabled:
            self._filter.reset()
            self._bbox_filter.reset()
            self._kpt_filter.reset()
        if detections:
            # Pick highest-confidence hand and apply One Euro Filter to bbox & 21 keypoints
            raw_det = max(detections, key=lambda d: d.score)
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
                self._last_valid_time = t_sec
                self._last_target_xy = filtered
                self._last_light_dir = est.light_dir_xy
                self._last_hand_scale = est.hand_scale
                self._prev_gray = gray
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
            self._last_valid_time = None
            self._last_target_xy = None
            self._prev_gray = gray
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

        # No AI detection: coast smoothly via optical flow before dropping to HOLD
        if (
            self._last_valid_time is not None
            and self._last_target_xy is not None
            and (t_sec - self._last_valid_time) <= self._coast_timeout_sec
        ):
            tracked_pt = self._coast_optical_flow(gray, self._last_target_xy)
            if tracked_pt is not None:
                filtered = self._filter.filter(tracked_pt, t_sec) if self.smooth_kpts_enabled else tracked_pt
                self._last_target_xy = filtered
                self._prev_gray = gray
                return TrackerOutput(
                    state="COASTING",
                    valid=True,
                    target_xy=filtered,
                    light_dir_xy=self._last_light_dir,
                    pinching=self._pinching,
                    pinch_ratio=0.0,
                    hand_scale=self._last_hand_scale,
                    detection=None,
                )

        self._pinching = False
        self._filter.reset()
        self._kpt_filter.reset()
        self._bbox_filter.reset()
        self._last_valid_time = None
        self._last_target_xy = None
        self._prev_gray = gray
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
