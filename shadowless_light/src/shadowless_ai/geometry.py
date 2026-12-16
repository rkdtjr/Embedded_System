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


def _normalize(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return np.zeros_like(v, dtype=np.float32)
    return (v / norm).astype(np.float32)


def _cross2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _stable_work_point(pts: np.ndarray, hand_scale: float, *, use_rays: bool = True) -> np.ndarray:
    """Blend fingertip midpoint with 2-joint ray intersection to prevent parallel-ray blowup."""
    p2, p4 = pts[2], pts[4]
    p6, p8 = pts[6], pts[8]
    midpoint = (p4 + p8) * 0.5
    if not use_rays:
        return midpoint.astype(np.float32)

    dir_thumb = _normalize(p4 - p2)
    dir_index = _normalize(p8 - p6)

    max_dist = hand_scale * 1.2
    denom = _cross2d(dir_thumb, dir_index)
    if abs(denom) > 0.15 and float(np.linalg.norm(dir_thumb)) > 0.5 and float(np.linalg.norm(dir_index)) > 0.5:
        diff = p8 - p4
        t = float(np.clip(_cross2d(diff, dir_index) / denom, 0.0, max_dist))
        s = float(np.clip(_cross2d(diff, dir_thumb) / denom, 0.0, max_dist))
        ray_pt = 0.5 * ((p4 + dir_thumb * t) + (p8 + dir_index * s))
        return (0.65 * midpoint + 0.35 * ray_pt).astype(np.float32)
    avg_dir = _normalize(dir_thumb + dir_index)
    return (midpoint + avg_dir * (hand_scale * 0.25)).astype(np.float32)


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

    bases_confident = conf is None or (float(conf[2]) >= JOINT_MIN_CONF and float(conf[6]) >= JOINT_MIN_CONF)
    return TargetEstimate(
        valid=True,
        target_xy=_stable_work_point(pts, hand_scale, use_rays=bases_confident),
        hand_scale=hand_scale,
        mode="fingertip",
    )
