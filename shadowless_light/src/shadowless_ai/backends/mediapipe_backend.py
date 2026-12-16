from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from shadowless_ai.backends.base import HandDetection


class MediaPipeHandBackend:
    """MediaPipe HandLandmarker with optional zoom-out padding for close-up hands."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        name: str = "mediapipe",
        num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        pad_ratios: tuple[float, ...] = (0.0,),
        border_value: tuple[int, int, int] = (114, 114, 114),
    ) -> None:
        self.name = name
        self._pad_ratios = pad_ratios
        self._border_value = border_value

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=0.5,
        )
        self._detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def _run_once(self, frame_rgb: np.ndarray, pad_ratio: float) -> list[HandDetection]:
        h, w = frame_rgb.shape[:2]
        if pad_ratio > 0.0:
            pad_x = int(round(w * pad_ratio))
            pad_y = int(round(h * pad_ratio))
            canvas = cv2.copyMakeBorder(
                frame_rgb,
                pad_y,
                pad_y,
                pad_x,
                pad_x,
                cv2.BORDER_CONSTANT,
                value=self._border_value,
            )
        else:
            pad_x = 0
            pad_y = 0
            canvas = np.ascontiguousarray(frame_rgb)

        ch, cw = canvas.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=canvas)
        result = self._detector.detect(mp_image)
        if not result.hand_landmarks:
            return []

        detections: list[HandDetection] = []
        for idx, hand_lms in enumerate(result.hand_landmarks):
            pts = np.array(
                [[lm.x * cw - pad_x, lm.y * ch - pad_y] for lm in hand_lms],
                dtype=np.float32,
            )
            depth = np.array([lm.z * cw for lm in hand_lms], dtype=np.float32)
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
            handedness = None
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                score = float(cat.score)
                handedness = cat.category_name

            detections.append(
                HandDetection(
                    bbox_xyxy=bbox,
                    score=score,
                    landmarks_px=pts,
                    world_landmarks=world_pts,
                    handedness=handedness,
                    landmarks_z=depth,
                )
            )
        return detections

    def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]:
        for pad_ratio in self._pad_ratios:
            detections = self._run_once(frame_rgb, pad_ratio)
            if detections:
                return detections
        return []

    def close(self) -> None:
        self._detector.close()
