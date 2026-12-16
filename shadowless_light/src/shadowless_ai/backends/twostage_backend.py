import math
from pathlib import Path
import time
from typing import cast

from shadowless_ai.filters import OneEuroFilter

import cv2
import numpy as np
import onnxruntime as ort

from shadowless_ai.backends.base import HandDetection, HandDetectorBackend
from shadowless_ai.backends.yolo_backend import YOLOHandBackend
from shadowless_ai.models.amodal_range import AMODAL_MAX, AMODAL_MIN

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ALIGN_MIN_CONF = 0.4
ALIGN_MIN_SPAN_PX = 8.0


def _softmax(logits: np.ndarray, temperature: float = 0.25) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=-1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / (exp_z.sum(axis=-1, keepdims=True) + 1e-8)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _reliable_palm_angle_rad(
    landmarks: np.ndarray | None,
    landmarks_conf: np.ndarray | None = None,
) -> float | None:
    """Return wrist->middle-MCP angle in radians when both joints are reliable and non-collapsed."""
    if landmarks is None or len(landmarks) < 10:
        return None
    if landmarks_conf is not None and (
        float(landmarks_conf[0]) < ALIGN_MIN_CONF or float(landmarks_conf[9]) < ALIGN_MIN_CONF
    ):
        return None
    dx = float(landmarks[9, 0] - landmarks[0, 0])
    dy = float(landmarks[9, 1] - landmarks[0, 1])
    if not (math.isfinite(dx) and math.isfinite(dy)) or math.hypot(dx, dy) <= ALIGN_MIN_SPAN_PX:
        return None
    return math.atan2(dy, dx)


class TwoStageAmodalBackend(HandDetectorBackend):
    """Straight-through 2-stage pipeline: YOLO Detector -> ONNX Amodal SimCC / Joint-3D Pose."""

    has_joint_depth = False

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
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = pose_threads
        self._pose_sess = ort.InferenceSession(
            str(pose_onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self._inp_name = self._pose_sess.get_inputs()[0].name
        self.has_joint_depth = [o.name for o in self._pose_sess.get_outputs()] == [
            "simcc_x", "simcc_y", "vis_logits", "world_xyz_m", "relative_z"]
        num_bins = int(self._pose_sess.get_outputs()[0].shape[-1])
        self._bins = np.linspace(AMODAL_MIN, AMODAL_MAX, num_bins, dtype=np.float32)

    @property
    def name(self) -> str:
        return self._name + (" | rot ON [r]" if self.rotation_filter else "")

    def toggle_rotation(self):
        self.rotation_filter = not self.rotation_filter
        self._rotation.reset()
        self._theta = None

    def _smooth_angle_deg(self, angle_rad: float | None, timestamp: float) -> float:
        if angle_rad is None:
            return 0.0 if self._theta is None else math.degrees(self._theta) + 90.0
        angle = angle_rad
        if self._theta is not None:
            angle = self._theta + float(np.angle(np.exp(1j * (angle - self._theta))))
        self._theta = angle
        # Same 160 px reference radius as the paired replay experiment.
        smoothed = self._rotation.filter(float(angle) * 160.0, timestamp) / 160.0
        return math.degrees(smoothed) + 90.0

    def pose_on_box(
        self,
        image_rgb: np.ndarray,
        bbox_xyxy: np.ndarray,
        landmarks=None,
        landmarks_conf=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._pose(image_rgb, bbox_xyxy, landmarks, landmarks_conf)[:2]

    def _pose(self, image_rgb, bbox_xyxy, landmarks, landmarks_conf=None, *, angle_deg: float | None = None):
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        side = max(x2 - x1, y2 - y1, 24.0) * self._crop_scale
        scale = self._pose_imgsz / side

        angle = 0.0
        if self._align:
            if angle_deg is not None:
                angle = angle_deg
            else:
                angle_rad = _reliable_palm_angle_rad(landmarks, landmarks_conf)
                if angle_rad is not None:
                    angle = math.degrees(angle_rad) + 90.0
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
        outputs = cast(list[np.ndarray], self._pose_sess.run(None, {self._inp_name: x}))
        simcc_x, simcc_y, vis_logits = outputs[:3]
        nx = (_softmax(simcc_x[0]) * self._bins).sum(axis=-1)
        ny = (_softmax(simcc_y[0]) * self._bins).sum(axis=-1)
        xy = np.stack([nx, ny], axis=-1)
        vis = _sigmoid(vis_logits[0]).astype(np.float32)
        inv = cv2.invertAffineTransform(M)
        kpts_px = (xy * self._pose_imgsz) @ inv[:, :2].T + inv[:, 2]
        world: np.ndarray | None = None
        depth: np.ndarray | None = None
        if self.has_joint_depth:
            # Metric vectors rotate back to camera axes without translation or scaling.
            w = outputs[3][0].copy()
            w[:, :2] = w[:, :2] @ (inv[:, :2] * scale).T
            world = w
            depth = outputs[4][0] * side
        return kpts_px, vis, world, depth

    def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]:
        timestamp = time.monotonic()
        dets = self._detector.detect(frame_rgb)
        if not dets:
            self._rotation.reset()
            self._theta = None
            return []
        primary = max(dets, key=lambda d: d.score) if self.rotation_filter else None

        results: list[HandDetection] = []
        for det in dets:
            angle_deg = None
            if det is primary and self._align:
                angle_deg = self._smooth_angle_deg(
                    _reliable_palm_angle_rad(det.landmarks_px, det.landmarks_conf),
                    timestamp,
                )
            kpts_px, kpts_conf, world, depth = self._pose(
                frame_rgb, det.bbox_xyxy, det.landmarks_px, det.landmarks_conf, angle_deg=angle_deg
            )
            if self.has_joint_depth and (
                world is None
                or depth is None
                or not all(np.isfinite(a).all() for a in (kpts_px, kpts_conf, world, depth))
            ):
                continue
            results.append(
                HandDetection(
                    bbox_xyxy=det.bbox_xyxy,
                    score=det.score,
                    landmarks_px=kpts_px,
                    landmarks_conf=kpts_conf,
                    world_landmarks=world,
                    landmarks_z=depth,
                    source_tag="Joint-3D" if self.has_joint_depth else "SimCC-S2",
                )
            )
        return results

    def close(self) -> None:
        self._detector.close()
