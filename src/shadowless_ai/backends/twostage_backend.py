import math
from pathlib import Path
from typing import cast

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
ROTATION_EMA = 0.35
TRACK_VIS_MIN = 0.45
TRACK_MIN_JOINTS = 4
TRACK_BOX_MARGIN = 0.08
TRACK_MIN_SIDE_PX = 20.0
TRACK_PALM_MIN_M = 0.025
TRACK_PALM_MAX_M = 0.20
DEFAULT_TRACK_INTERVAL = 6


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


JOINT_3D_OUTPUTS = ["simcc_x", "simcc_y", "vis_logits", "world_xyz_m", "relative_z"]


def _bbox_from_landmarks(
    kpts_px: np.ndarray | None,
    kpts_conf: np.ndarray | None,
    width: int,
    height: int,
) -> np.ndarray | None:
    if kpts_px is None or kpts_conf is None or len(kpts_px) < 21:
        return None
    if int((kpts_conf >= TRACK_VIS_MIN).sum()) < TRACK_MIN_JOINTS:
        return None
    if not np.isfinite(kpts_px).all():
        return None
    # Use all 21 clipped joints so self-occluded fist fingers do not shrink the ROI.
    cx_pts = np.clip(kpts_px[:, 0], 0.0, float(width))
    cy_pts = np.clip(kpts_px[:, 1], 0.0, float(height))
    x1, y1 = float(cx_pts.min()), float(cy_pts.min())
    x2, y2 = float(cx_pts.max()), float(cy_pts.max())
    # Keypoints sit on bone centers; small margin matches YOLO's skin-tight box.
    pad = max(x2 - x1, y2 - y1) * TRACK_BOX_MARGIN
    x1 = max(0.0, min(float(width), x1 - pad))
    y1 = max(0.0, min(float(height), y1 - pad))
    x2 = max(0.0, min(float(width), x2 + pad))
    y2 = max(0.0, min(float(height), y2 + pad))
    bw, bh = x2 - x1, y2 - y1
    side = max(bw, bh)
    if bw < 4.0 or bh < 4.0 or side < TRACK_MIN_SIDE_PX or side > max(width, height) * 1.4:
        return None
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def _palm_scale_plausible(world: np.ndarray) -> bool:
    palm_m = float(np.linalg.norm(world[[5, 9, 17]], axis=-1).mean())
    return TRACK_PALM_MIN_M <= palm_m <= TRACK_PALM_MAX_M


class TwoStageAmodalBackend(HandDetectorBackend):
    """2-stage pipeline: YOLO Detector -> ONNX Joint-3D Pose with optional ROI tracking."""

    def __init__(
        self,
        detector_model_path: Path,
        pose_onnx_path: Path,
        *,
        name: str = "twostage_simcc",
        det_imgsz: int = 320,
        pose_imgsz: int = 192,
        conf: float = 0.25,
        align: bool = False,
        crop_scale: float = 1.50,
        det_interval: int = DEFAULT_TRACK_INTERVAL,
        device: str = "cpu",
        pose_threads: int = 4,
        detector_threads: int | None = None,
    ) -> None:
        if det_interval < 1:
            raise ValueError(f"det_interval must be >= 1, got {det_interval}")
        self.rotation_filter = False
        self._theta: float | None = None
        self._det_interval = det_interval
        self._default_track_interval = det_interval if det_interval > 1 else DEFAULT_TRACK_INTERVAL
        self._tracks: list[HandDetection] = []
        self._track_age = 0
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
        out_names = [o.name for o in self._pose_sess.get_outputs()]
        if out_names != JOINT_3D_OUTPUTS:
            raise ValueError(f"Expected 5-output Joint-3D ONNX {JOINT_3D_OUTPUTS}, got {out_names}")
        num_bins = int(self._pose_sess.get_outputs()[0].shape[-1])
        self._bins = np.linspace(AMODAL_MIN, AMODAL_MAX, num_bins, dtype=np.float32)

    @property
    def name(self) -> str:
        tags = ""
        if self._det_interval > 1:
            tags += f" | track(1/{self._det_interval}) [t]"
        if self.rotation_filter:
            tags += " | rot ON [r]"
        return self._name + tags

    def toggle_rotation(self):
        self.rotation_filter = not self.rotation_filter
        self._theta = None

    def toggle_tracking(self) -> None:
        self._det_interval = 1 if self._det_interval > 1 else self._default_track_interval
        self._tracks = []
        self._track_age = 0

    def _smooth_angle_deg(self, angle_rad: float | None) -> float:
        if angle_rad is None:
            return 0.0 if self._theta is None else math.degrees(self._theta) + 90.0
        if self._theta is None:
            self._theta = angle_rad
        else:
            delta = math.atan2(math.sin(angle_rad - self._theta), math.cos(angle_rad - self._theta))
            self._theta += ROTATION_EMA * delta
        return math.degrees(self._theta) + 90.0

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
        simcc_x, simcc_y, vis_logits, world_out, depth_out = outputs
        nx = (_softmax(simcc_x[0]) * self._bins).sum(axis=-1)
        ny = (_softmax(simcc_y[0]) * self._bins).sum(axis=-1)
        xy = np.stack([nx, ny], axis=-1)
        vis = _sigmoid(vis_logits[0]).astype(np.float32)
        inv = cv2.invertAffineTransform(M)
        kpts_px = (xy * self._pose_imgsz) @ inv[:, :2].T + inv[:, 2]
        # Metric vectors rotate back to camera axes without translation or scaling.
        world = world_out[0].copy()
        world[:, :2] = world[:, :2] @ (inv[:, :2] * scale).T
        depth = depth_out[0] * side
        return kpts_px, vis, world, depth

    def _pose_batch(
        self,
        frame_rgb: np.ndarray,
        sources: list[HandDetection],
        *,
        source_tag: str,
        validate_track: bool,
    ) -> list[HandDetection]:
        h, w = frame_rgb.shape[:2]
        primary = max(sources, key=lambda d: d.score) if self.rotation_filter and sources else None
        results: list[HandDetection] = []
        for src in sources:
            angle_deg = None
            if src is primary and self._align:
                angle_deg = self._smooth_angle_deg(
                    _reliable_palm_angle_rad(src.landmarks_px, src.landmarks_conf),
                )
            kpts_px, kpts_conf, world, depth = self._pose(
                frame_rgb, src.bbox_xyxy, src.landmarks_px, src.landmarks_conf, angle_deg=angle_deg
            )
            if not all(np.isfinite(a).all() for a in (kpts_px, kpts_conf, world, depth)):
                continue
            bbox = src.bbox_xyxy
            if validate_track:
                tracked_box = _bbox_from_landmarks(kpts_px, kpts_conf, w, h)
                if tracked_box is None or not _palm_scale_plausible(world):
                    continue
                bbox = tracked_box
            results.append(
                HandDetection(
                    bbox_xyxy=bbox,
                    score=src.score,
                    landmarks_px=kpts_px,
                    landmarks_conf=kpts_conf,
                    world_landmarks=world,
                    landmarks_z=depth,
                    source_tag=source_tag,
                )
            )
        return results

    def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]:
        if self._det_interval > 1 and self._tracks and self._track_age < self._det_interval - 1:
            h, w = frame_rgb.shape[:2]
            seeded: list[HandDetection] = []
            for track in self._tracks:
                roi = _bbox_from_landmarks(track.landmarks_px, track.landmarks_conf, w, h)
                if roi is not None:
                    seeded.append(
                        HandDetection(
                            bbox_xyxy=roi,
                            score=track.score,
                            landmarks_px=track.landmarks_px,
                            landmarks_conf=track.landmarks_conf,
                        )
                    )
            if seeded:
                tracked = self._pose_batch(frame_rgb, seeded, source_tag="Joint-3D track", validate_track=True)
                if tracked:
                    self._tracks = tracked
                    self._track_age += 1
                    return tracked

        dets = self._detector.detect(frame_rgb)
        if not dets:
            self._theta = None
            self._tracks = []
            self._track_age = 0
            return []
        results = self._pose_batch(frame_rgb, dets, source_tag="Joint-3D", validate_track=False)
        self._tracks = results
        self._track_age = 0
        return results

    def close(self) -> None:
        self._detector.close()
