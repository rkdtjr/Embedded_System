from pathlib import Path
import time

from shadowless_ai.filters import OneEuroFilter

import cv2
import numpy as np
import onnxruntime as ort

from shadowless_ai.backends.base import HandDetection, HandDetectorBackend
from shadowless_ai.backends.yolo_backend import YOLOHandBackend
from shadowless_ai.models.amodal_range import AMODAL_MAX, AMODAL_MIN

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _softmax(logits: np.ndarray, temperature: float = 0.25) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=-1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / (exp_z.sum(axis=-1, keepdims=True) + 1e-8)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class TwoStageAmodalBackend(HandDetectorBackend):
    """Straight-through 2-stage pipeline (no fallback branching): YOLO Detector -> Amodal SimCC Pose."""

    def __init__(
        self,
        detector_model_path: Path,
        pose_onnx_path: Path,
        *,
        name: str = "twostage_simcc",
        det_imgsz: int = 256,
        pose_imgsz: int = 192,
        conf: float = 0.25,
        align: bool = False,
        crop_scale: float = 1.50,
        device: str = "cpu",
        pose_threads: int = 4,
        detector_threads: int | None = None,
    ) -> None:
        self.rotation_filter = False
        self._theta = None
        self._rotation = OneEuroFilter(min_cutoff=1., beta=.007)
        self._name = name
        self._pose_imgsz = pose_imgsz
        self._align = align
        self._crop_scale = crop_scale
        self._detector = YOLOHandBackend(
            detector_model_path,
            name=f"{name}_det",
            imgsz=det_imgsz,
            conf=conf,
            device=device,
            threads=detector_threads,
        )
        if Path(pose_onnx_path).suffix == ".param":
            from shadowless_ai.backends.ncnn_pose import NCNNPose
            self._pose_sess = NCNNPose(Path(pose_onnx_path), pose_threads)
            self._inp_name = self._pose_sess.input_name
            self._direct = False
            num_bins = pose_imgsz * 2
        else:
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = pose_threads
            self._pose_sess = ort.InferenceSession(
                str(pose_onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
            )
            self._inp_name = self._pose_sess.get_inputs()[0].name
            self._direct = self._pose_sess.get_outputs()[0].name == "coords"
            num_bins = int(self._pose_sess.get_outputs()[0].shape[-1])
        self._bins = np.linspace(AMODAL_MIN, AMODAL_MAX, num_bins, dtype=np.float32)

    @property
    def name(self) -> str:
        return self._name + (" | rot ON [r]" if self.rotation_filter else "")

    def toggle_rotation(self):
        self.rotation_filter = not self.rotation_filter
        self._rotation.reset()
        self._theta = None

    def _smooth_direction(self, landmarks, timestamp):
        dx, dy = landmarks[9,:2] - landmarks[0,:2]
        angle = np.arctan2(dy,dx) if dx or dy else -np.pi/2
        if self._theta is not None:
            angle = self._theta + np.angle(np.exp(1j*(angle-self._theta)))
        self._theta = angle
        # Same 160 px reference radius as the paired replay experiment.
        a = self._rotation.filter(float(angle)*160, timestamp)/160
        direction = np.zeros((10,2),dtype=np.float32)
        direction[9] = [np.cos(a),np.sin(a)]
        return direction

    def pose_on_box(self, image_rgb: np.ndarray, bbox_xyxy: np.ndarray, landmarks=None) -> tuple[np.ndarray, np.ndarray]:
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        side = max(x2 - x1, y2 - y1, 24.0) * self._crop_scale
        scale = self._pose_imgsz / side

        angle = 0.
        if self._align:
            if landmarks is None:
                raise ValueError("Aligned pose requires landmark coordinates")
            dx, dy = landmarks[9, :2] - landmarks[0, :2]
            if dx or dy:
                angle = float(np.degrees(np.arctan2(dy, dx))) + 90.
        M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
        M[:, 2] += self._pose_imgsz * .5 - np.array([cx, cy])
        M = M.astype(np.float32)
        crop = cv2.warpAffine(
            image_rgb,
            M,
            (self._pose_imgsz, self._pose_imgsz),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        x = ((crop.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
        outputs = self._pose_sess.run(None, {self._inp_name: x})
        if self._direct:
            coords, vis_logits = outputs
            xy = coords[0, :, :2]
        else:
            simcc_x, simcc_y, vis_logits = outputs
            nx = (_softmax(simcc_x[0]) * self._bins).sum(axis=-1)
            ny = (_softmax(simcc_y[0]) * self._bins).sum(axis=-1)
            xy = np.stack([nx, ny], axis=-1)
        vis = _sigmoid(vis_logits[0]).astype(np.float32)
        inv = cv2.invertAffineTransform(M)
        kpts_px = (xy * self._pose_imgsz) @ inv[:, :2].T + inv[:, 2]
        return kpts_px, vis

    def detect(self, image_rgb: np.ndarray) -> list[HandDetection]:
        timestamp = time.monotonic()
        dets = self._detector.detect(image_rgb)
        if not dets:
            self._rotation.reset()
            self._theta = None
            return []
        primary = max(dets, key=lambda d: d.score) if self.rotation_filter else None

        results: list[HandDetection] = []
        for det in dets:
            landmarks = det.landmarks_px
            if det is primary and self._align:
                landmarks = self._smooth_direction(landmarks, timestamp)
            kpts_px, kpts_conf = self.pose_on_box(image_rgb, det.bbox_xyxy, landmarks)
            results.append(
                HandDetection(
                    bbox_xyxy=det.bbox_xyxy,
                    score=det.score,
                    landmarks_px=kpts_px,
                    landmarks_conf=kpts_conf,
                    source_tag="Direct-S2" if self._direct else "SimCC-S2",
                )
            )
        return results

    def close(self) -> None:
        self._detector.close()
