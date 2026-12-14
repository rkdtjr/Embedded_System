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
    """2-stage pipeline: Stage-1 YOLO hand detector/fallback + Stage-2 MediaPipe hand landmarker."""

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
        num_threads: int = 4,
    ) -> None:
        self._name = name
        self._crop_scale = crop_scale
        self._presence_threshold = presence_threshold
        self._exit_threshold = max(0.15, presence_threshold - 0.15)
        self._using_mp = True
        self._yolo = YOLOHandBackend(
            yolo_model_path,
            name=f"{name}_s1",
            imgsz=imgsz,
            conf=conf,
            device=device,
        )
        tflite_path = _ensure_tflite_model(landmark_model_path)
        self._interp = Interpreter(model_path=str(tflite_path), num_threads=num_threads)
        self._interp.allocate_tensors()
        self._inp_idx = self._interp.get_input_details()[0]["index"]
        outs = self._interp.get_output_details()
        self._kpts_idx = outs[0]["index"]
        self._presence_idx = outs[1]["index"]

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
    ) -> tuple[np.ndarray, float]:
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

        raw_kpts = self._interp.get_tensor(self._kpts_idx).reshape(21, 3)
        presence = float(self._interp.get_tensor(self._presence_idx).reshape(-1)[0])

        ones = np.ones((21, 1), dtype=np.float32)
        pts_h = np.hstack([raw_kpts[:, :2], ones])  # (21, 3)
        pts_img = (pts_h @ M_inv.T).astype(np.float32)  # (21, 2)
        return pts_img, presence

    def detect(self, image_rgb: np.ndarray) -> list[HandDetection]:
        stage1_dets = self._yolo.detect(image_rgb)
        if not stage1_dets:
            return []

        h, w = image_rgb.shape[:2]
        refined: list[HandDetection] = []
        for det in stage1_dets:
            pts_img, presence = self._run_landmarker(image_rgb, det)
            thresh = self._exit_threshold if self._using_mp else self._presence_threshold
            use_mp = presence >= thresh
            self._using_mp = use_mp
            if use_mp:
                in_frame = (
                    (pts_img[:, 0] >= 0.0)
                    & (pts_img[:, 0] <= w)
                    & (pts_img[:, 1] >= 0.0)
                    & (pts_img[:, 1] <= h)
                )
                kconf = np.where(in_frame, presence, 0.25).astype(np.float32)
                refined.append(
                    HandDetection(
                        bbox_xyxy=det.bbox_xyxy,
                        score=max(det.score, presence),
                        landmarks_px=pts_img,
                        landmarks_conf=kconf,
                        source_tag=f"MP-S2 (p={presence:.2f})",
                    )
                )
            else:
                # Extreme partial/occluded hand: keep Stage-1 Amodal YOLO keypoints
                det.source_tag = f"YOLO-S1 (p={presence:.2f})"
                refined.append(det)
        return refined

    def close(self) -> None:
        self._yolo.close()
