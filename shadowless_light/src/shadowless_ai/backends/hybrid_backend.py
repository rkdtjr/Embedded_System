import math
import zipfile
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

from shadowless_ai.backends.base import HandDetection, HandDetectorBackend
from shadowless_ai.backends.yolo_backend import YOLOHandBackend

LANDMARK_INPUT_SIZE = 224
WRIST_IDX = 0
MIDDLE_MCP_IDX = 9


def _ensure_tflite_model(model_path: Path) -> Path:
    if model_path.suffix == ".task":
        extracted = model_path.with_name("hand_landmarks_detector.tflite")
        if not extracted.exists():
            with zipfile.ZipFile(model_path, "r") as zf:
                extracted.write_bytes(zf.read("hand_landmarks_detector.tflite"))
        return extracted
    return model_path


class HybridYOLOMediaPipeBackend(HandDetectorBackend):
    """2-stage pipeline: YOLO supplies the crop, only MediaPipe supplies hand poses."""

    def __init__(
        self,
        yolo_model_path: Path,
        landmark_model_path: Path,
        *,
        name: str = "hybrid_yolo_mp",
        imgsz: int = 256,
        conf: float = 0.25,
        device: str = "cpu",
        crop_scale: float = 1.55,
        presence_threshold: float = 0.45,
        detector_threads: int | None = None,
        num_threads: int = 4,
    ) -> None:
        self._name = name
        self._crop_scale = crop_scale
        self._presence_threshold = presence_threshold
        self._yolo = YOLOHandBackend(
            yolo_model_path,
            name=f"{name}_s1",
            imgsz=imgsz,
            conf=conf,
            device=device,
            threads=detector_threads,
        )
        tflite_path = _ensure_tflite_model(landmark_model_path)
        self._interp = Interpreter(model_path=str(tflite_path), num_threads=num_threads)
        self._interp.allocate_tensors()
        self._inp_idx = self._interp.get_input_details()[0]["index"]
        outs = self._interp.get_output_details()
        self._kpts_idx = outs[0]["index"]
        self._presence_idx = outs[1]["index"]
        self._side_idx = outs[2]["index"]
        self._metric_idx = outs[3]["index"]

    @property
    def name(self) -> str:
        return self._name

    def _compute_crop_affine(
        self, det: HandDetection
    ) -> tuple[np.ndarray, np.ndarray]:
        x1, y1, x2, y2 = [float(v) for v in det.bbox_xyxy]
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        side = max(x2 - x1, y2 - y1, 24.0) * self._crop_scale

        angle_deg = 0.0
        if det.landmarks_px is not None and len(det.landmarks_px) >= 10:
            kconf = det.landmarks_conf
            both_vis = (
                kconf is None
                or (float(kconf[WRIST_IDX]) >= 0.4 and float(kconf[MIDDLE_MCP_IDX]) >= 0.4)
            )
            if both_vis:
                dx = float(det.landmarks_px[MIDDLE_MCP_IDX, 0] - det.landmarks_px[WRIST_IDX, 0])
                dy = float(det.landmarks_px[MIDDLE_MCP_IDX, 1] - det.landmarks_px[WRIST_IDX, 1])
                if math.hypot(dx, dy) > 8.0:
                    # Rotate hand so wrist->middle_mcp points upright (-y)
                    angle_deg = math.degrees(math.atan2(dy, dx)) + 90.0
                    # MediaPipe landmarker expects ROI centered slightly above wrist->middle_mcp
                    cx = float(det.landmarks_px[MIDDLE_MCP_IDX, 0])
                    cy = float(det.landmarks_px[MIDDLE_MCP_IDX, 1])
                    side = max(side, math.hypot(dx, dy) * 2.9)

        scale = LANDMARK_INPUT_SIZE / side
        M = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)
        M[0, 2] += LANDMARK_INPUT_SIZE * 0.5 - cx
        M[1, 2] += LANDMARK_INPUT_SIZE * 0.5 - cy
        M_inv = cv2.invertAffineTransform(M)
        return M.astype(np.float32), M_inv.astype(np.float32)

    def _run_landmarker(
        self, image_rgb: np.ndarray, det: HandDetection
    ) -> HandDetection | None:
        M, M_inv = self._compute_crop_affine(det)
        crop = cv2.warpAffine(
            image_rgb,
            M,
            (LANDMARK_INPUT_SIZE, LANDMARK_INPUT_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        inp = (crop.astype(np.float32) * (1.0 / 255.0))[None]
        self._interp.set_tensor(self._inp_idx, inp)
        self._interp.invoke()

        presence = float(self._interp.get_tensor(self._presence_idx).reshape(-1)[0])
        if not self._presence_threshold <= presence <= 1.:
            return None

        raw = self._interp.get_tensor(self._kpts_idx).reshape(21, 3)
        metric = self._interp.get_tensor(self._metric_idx).reshape(21, 3)
        if not (np.isfinite(raw).all() and np.isfinite(metric).all()):
            return None
        # The metric output is hand-relative, in the rotated crop axes.
        # Undo only rotation for vectors. Pixel positions need the full affine.
        linear = M_inv[:, :2]
        metric[:, :2] = metric[:, :2] @ (linear / np.linalg.norm(linear[:, 0])).T
        pts = raw[:, :2] @ linear.T + M_inv[:, 2]
        side = float(self._interp.get_tensor(self._side_idx).reshape(-1)[0])
        hand = "right" if side >= .65 else "left" if side <= .35 else None
        h, w = image_rgb.shape[:2]
        in_frame = ((pts >= 0) & (pts < (w, h))).all(axis=1)
        return HandDetection(
            bbox_xyxy=det.bbox_xyxy,
            score=presence,
            landmarks_px=pts,
            landmarks_conf=np.where(in_frame, presence, .25).astype(np.float32),
            world_landmarks=metric,
            handedness=hand,
            source_tag=f"MP-S2 (p={presence:.2f})",
            landmarks_z=(raw[:, 2] * np.linalg.norm(linear[:, 0])).astype(np.float32),
        )

    def detect(self, image_rgb: np.ndarray) -> list[HandDetection]:
        refined = []
        for box in self._yolo.detect(image_rgb):
            hand = self._run_landmarker(image_rgb, box)
            if hand is not None:
                refined.append(hand)
        return refined

    def close(self) -> None:
        self._yolo.close()
