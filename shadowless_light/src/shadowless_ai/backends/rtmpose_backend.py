import numpy as np
from rtmlib import Hand as RTMLibHand

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.backends.yolo_backend import YOLOHandBackend


class RTMPoseHandBackend:
    """RTMDet-Nano + RTMPose-Hand (ONNXRuntime CPU, 21 keypoints)."""

    def __init__(
        self,
        *,
        name: str = "rtmpose_hand",
        device: str = "cpu",
    ) -> None:
        self.name = name
        self._hand = RTMLibHand(mode="lightweight", backend="onnxruntime", device=device)

    @property
    def pose_model(self):
        return self._hand.pose_model

    def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]:
        frame_bgr = np.ascontiguousarray(frame_rgb[:, :, ::-1])
        bboxes = self._hand.det_model(frame_bgr)
        if bboxes is None or len(bboxes) == 0:
            return []

        keypoints, scores = self._hand.pose_model(frame_bgr, bboxes=bboxes)
        detections: list[HandDetection] = []
        for idx, bbox in enumerate(bboxes):
            kpts = (
                np.asarray(keypoints[idx], dtype=np.float32)
                if idx < len(keypoints)
                else None
            )
            score = float(np.mean(scores[idx])) if idx < len(scores) else 1.0
            detections.append(
                HandDetection(
                    bbox_xyxy=np.asarray(bbox[:4], dtype=np.float32),
                    score=score,
                    landmarks_px=kpts,
                )
            )
        return detections

    def close(self) -> None:
        pass


class YOLORTMPoseBackend:
    """Two-stage modular pipeline: YOLO hand detector + RTMPose-Hand 21-keypoint head."""

    def __init__(
        self,
        yolo_backend: YOLOHandBackend,
        rtmpose_backend: RTMPoseHandBackend,
        *,
        name: str = "yolo8n + rtmpose_hand",
    ) -> None:
        self.name = name
        self._yolo = yolo_backend
        self._pose = rtmpose_backend.pose_model

    def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]:
        dets = self._yolo.detect(frame_rgb)
        if not dets:
            return []

        frame_bgr = np.ascontiguousarray(frame_rgb[:, :, ::-1])
        bboxes = np.stack([d.bbox_xyxy for d in dets], axis=0)
        keypoints, scores = self._pose(frame_bgr, bboxes=bboxes)

        out: list[HandDetection] = []
        for idx, det in enumerate(dets):
            kpts = (
                np.asarray(keypoints[idx], dtype=np.float32)
                if idx < len(keypoints)
                else None
            )
            out.append(
                HandDetection(
                    bbox_xyxy=det.bbox_xyxy,
                    score=det.score,
                    landmarks_px=kpts,
                )
            )
        return out

    def close(self) -> None:
        pass
