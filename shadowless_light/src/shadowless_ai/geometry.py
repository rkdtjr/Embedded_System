from dataclasses import dataclass

import numpy as np

from shadowless_ai.backends.base import HandDetection

JOINT_MIN_CONF = 0.30


@dataclass(slots=True)
class TargetEstimate:
    valid: bool
    target_xy: np.ndarray | None
    hand_scale: float
    mode: str


def estimate_target(det: HandDetection) -> TargetEstimate:
    """Compute screen-space work target from a hand detection."""
    if det.landmarks_px is None or len(det.landmarks_px) < 21:
        cx = 0.5 * (det.bbox_xyxy[0] + det.bbox_xyxy[2])
        cy = 0.5 * (det.bbox_xyxy[1] + det.bbox_xyxy[3])
        scale = float(np.hypot(det.bbox_xyxy[2] - det.bbox_xyxy[0], det.bbox_xyxy[3] - det.bbox_xyxy[1]))
        return TargetEstimate(
            valid=True,
            target_xy=np.array([cx, cy], dtype=np.float32),
            hand_scale=scale,
            mode="bbox",
        )

    pts = det.landmarks_px.astype(np.float32)
    conf = det.landmarks_conf
    hand_scale = float(np.linalg.norm(pts[9] - pts[0]))
    if hand_scale < 1e-3:
        hand_scale = float(
            np.hypot(det.bbox_xyxy[2] - det.bbox_xyxy[0], det.bbox_xyxy[3] - det.bbox_xyxy[1])
        ) * 0.5

    tips_confident = conf is None or (float(conf[4]) >= JOINT_MIN_CONF and float(conf[8]) >= JOINT_MIN_CONF)
    if not tips_confident:
        assert conf is not None
        confident = pts[conf >= JOINT_MIN_CONF]
        if len(confident) > 0:
            fallback = confident.mean(axis=0).astype(np.float32)
        else:
            fallback = np.array(
                [0.5 * (det.bbox_xyxy[0] + det.bbox_xyxy[2]), 0.5 * (det.bbox_xyxy[1] + det.bbox_xyxy[3])],
                dtype=np.float32,
            )
        return TargetEstimate(valid=True, target_xy=fallback, hand_scale=hand_scale, mode="fallback")

    return TargetEstimate(
        valid=True,
        target_xy=((pts[4] + pts[8]) * 0.5).astype(np.float32),
        hand_scale=hand_scale,
        mode="fingertip",
    )
