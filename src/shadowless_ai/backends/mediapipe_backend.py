from pathlib import Path
import time

import mediapipe as mp
import numpy as np

from shadowless_ai.backends.base import HandDetection


class MediaPipeHandBackend:
    """Standalone MediaPipe HandLandmarker (.task) backend."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        name: str = "mediapipe",
        num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        video_mode: bool = True,
    ) -> None:
        self.name = name
        self._video_mode = video_mode
        self._last_ts_ms = 0
        running_mode = (
            mp.tasks.vision.RunningMode.VIDEO
            if video_mode
            else mp.tasks.vision.RunningMode.IMAGE
        )
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=running_mode,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=0.5,
        )
        self._detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]:
        h, w = frame_rgb.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        if self._video_mode:
            ts_ms = max(self._last_ts_ms + 1, int(time.monotonic() * 1000.0))
            self._last_ts_ms = ts_ms
            result = self._detector.detect_for_video(mp_image, ts_ms)
        else:
            result = self._detector.detect(mp_image)
        if not result.hand_landmarks:
            return []

        detections: list[HandDetection] = []
        for idx, hand_lms in enumerate(result.hand_landmarks):
            pts = np.array([[lm.x * w, lm.y * h] for lm in hand_lms], dtype=np.float32)
            depth = np.array([lm.z * w for lm in hand_lms], dtype=np.float32)
            bbox = np.array(
                [pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()],
                dtype=np.float32,
            )
            world_pts = None
            if result.hand_world_landmarks and idx < len(result.hand_world_landmarks):
                world_pts = np.array(
                    [[lm.x, lm.y, lm.z] for lm in result.hand_world_landmarks[idx]],
                    dtype=np.float32,
                )
            score = 1.0
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                score = float(result.handedness[idx][0].score)
            detections.append(
                HandDetection(
                    bbox_xyxy=bbox,
                    score=score,
                    landmarks_px=pts,
                    world_landmarks=world_pts,
                    landmarks_z=depth,
                )
            )
        return detections

    def close(self) -> None:
        self._detector.close()
