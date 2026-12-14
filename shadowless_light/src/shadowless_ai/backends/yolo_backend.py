from pathlib import Path

import numpy as np
from ultralytics import YOLO
from ultralytics.utils import ops as ultralytics_ops

from shadowless_ai.backends.base import HandDetection


def _disable_keypoint_clipping() -> None:
    """Keep amodal out-of-frame keypoint coordinates unclipped in Ultralytics postprocessing."""
    ultralytics_ops.clip_coords = lambda coords, shape: coords


class YOLOHandBackend:
    """Ultralytics YOLO hand detector (supports detect and pose models)."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        name: str = "yolo_hand",
        imgsz: int = 320,
        conf: float = 0.25,
        device: str = "cpu",
        amodal: bool = True,
    ) -> None:
        self.name = name
        self._imgsz = imgsz
        self._conf = conf
        self._device = device
        if amodal:
            _disable_keypoint_clipping()
        self._model = YOLO(str(model_path))

    def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]:
        # Ultralytics expects BGR numpy arrays
        frame_bgr = frame_rgb[:, :, ::-1]
        preds = self._model.predict(
            frame_bgr,
            imgsz=self._imgsz,
            conf=self._conf,
            device=self._device,
            verbose=False,
        )
        if not preds:
            return []

        res = preds[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        boxes_xyxy = res.boxes.xyxy.cpu().numpy().astype(np.float32)
        confs = res.boxes.conf.cpu().numpy().astype(np.float32)
        kpts_xy = (
            res.keypoints.xy.cpu().numpy().astype(np.float32)
            if res.keypoints is not None
            else None
        )
        kpts_conf = (
            res.keypoints.conf.cpu().numpy().astype(np.float32)
            if res.keypoints is not None and res.keypoints.conf is not None
            else None
        )

        detections: list[HandDetection] = []
        for i in range(len(boxes_xyxy)):
            landmarks = kpts_xy[i] if kpts_xy is not None and i < len(kpts_xy) else None
            lm_conf = kpts_conf[i] if kpts_conf is not None and i < len(kpts_conf) else None
            detections.append(
                HandDetection(
                    bbox_xyxy=boxes_xyxy[i],
                    score=float(confs[i]),
                    landmarks_px=landmarks,
                    landmarks_conf=lm_conf,
                )
            )
        return detections

    def close(self) -> None:
        pass
