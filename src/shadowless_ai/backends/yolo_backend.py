from pathlib import Path
from typing import Any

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
        threads: int | None = None,
    ) -> None:
        self.name = name
        self._imgsz = imgsz
        self._conf = conf
        self._device = device
        if amodal:
            _disable_keypoint_clipping()
        self._model = YOLO(str(model_path))
        self.threads = threads
        self._path = Path(model_path)
        if threads is not None:
            self._model.add_callback("on_predict_start", self._configure_threads)

    def _configure_threads(self, predictor):
        # NCNN packs convolution weights for the thread count at load time.
        backend = predictor.model.backend
        if not hasattr(backend, "net") or not hasattr(backend, "pyncnn"):
            raise ValueError("Detector thread tuning requires an NCNN model")
        if backend.net.opt.num_threads == self.threads:
            return
        path = next(self._path.glob("*.param")) if self._path.is_dir() else self._path
        net = backend.pyncnn.Net()
        net.opt.num_threads = self.threads
        net.opt.use_vulkan_compute = False
        if net.load_param(str(path)) or net.load_model(str(path.with_suffix(".bin"))):
            raise RuntimeError(f"Could not load {path}")
        backend.net = net

    def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]:
        # Ultralytics expects BGR numpy arrays
        frame_bgr = frame_rgb[:, :, ::-1]
        preds: list[Any] = list(self._model.predict(
            frame_bgr,
            imgsz=self._imgsz,
            conf=self._conf,
            device=self._device,
            verbose=False,
        ))
        if not preds:
            return []

        res: Any = preds[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        boxes_xyxy = np.asarray(res.boxes.xyxy.cpu(), dtype=np.float32)
        confs = np.asarray(res.boxes.conf.cpu(), dtype=np.float32)
        kpts_xy = (
            np.asarray(res.keypoints.xy.cpu(), dtype=np.float32)
            if res.keypoints is not None
            else None
        )
        kpts_conf = (
            np.asarray(res.keypoints.conf.cpu(), dtype=np.float32)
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
