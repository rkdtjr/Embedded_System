from dataclasses import dataclass

import numpy as np

from shadowless_ai.backends.base import HandDetection

PINCH_ENGAGE_RATIO = 0.45
PINCH_RELEASE_RATIO = 0.65
JOINT_MIN_CONF = 0.30


@dataclass(slots=True)
class TargetEstimate:
    valid: bool
    pinching: bool
    pinch_ratio: float
    target_xy: np.ndarray | None
    light_dir_xy: np.ndarray | None
    hand_scale: float
    mode: str


def _normalize(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return np.zeros_like(v, dtype=np.float32)
    return (v / norm).astype(np.float32)


def _cross2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _stable_work_point(
    pts: np.ndarray,
    hand_scale: float,
    *,
    use_rays: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend fingertip midpoint with 2-joint ray intersection to prevent parallel-ray blowup."""
    p2, p4 = pts[2], pts[4]
    p6, p8 = pts[6], pts[8]
    midpoint = (p4 + p8) * 0.5
    if not use_rays:
        return midpoint.astype(np.float32), _normalize(p4 - p8)

    dir_thumb = _normalize(p4 - p2)
    dir_index = _normalize(p8 - p6)

    max_dist = hand_scale * 1.2
    denom = _cross2d(dir_thumb, dir_index)
    if abs(denom) > 0.15 and float(np.linalg.norm(dir_thumb)) > 0.5 and float(np.linalg.norm(dir_index)) > 0.5:
        diff = p8 - p4
        t = float(np.clip(_cross2d(diff, dir_index) / denom, 0.0, max_dist))
        s = float(np.clip(_cross2d(diff, dir_thumb) / denom, 0.0, max_dist))
        ray_pt = 0.5 * ((p4 + dir_thumb * t) + (p8 + dir_index * s))
        # Blend toward midpoint so small finger jitter never causes large target jumps
        target = 0.65 * midpoint + 0.35 * ray_pt
    else:
        avg_dir = _normalize(dir_thumb + dir_index)
        target = midpoint + avg_dir * (hand_scale * 0.25)

    # Preferred light direction: perpendicular to index finger toward thumb side
    perp1 = np.array([-dir_index[1], dir_index[0]], dtype=np.float32)
    perp2 = -perp1
    vec_to_thumb = p4 - target
    light_dir = perp1 if float(np.dot(perp1, vec_to_thumb)) >= float(np.dot(perp2, vec_to_thumb)) else perp2
    return target.astype(np.float32), _normalize(light_dir)


def estimate_target(
    det: HandDetection,
    *,
    prev_pinching: bool,
    track_mode: str = "pinch",
    engage_ratio: float = PINCH_ENGAGE_RATIO,
    release_ratio: float = PINCH_RELEASE_RATIO,
) -> TargetEstimate:
    """Compute work target and preferred light direction from a hand detection."""
    if det.landmarks_px is None or len(det.landmarks_px) < 21:
        cx = 0.5 * (det.bbox_xyxy[0] + det.bbox_xyxy[2])
        cy = 0.5 * (det.bbox_xyxy[1] + det.bbox_xyxy[3])
        scale = float(np.hypot(det.bbox_xyxy[2] - det.bbox_xyxy[0], det.bbox_xyxy[3] - det.bbox_xyxy[1]))
        return TargetEstimate(
            valid=(track_mode == "always"),
            pinching=False,
            pinch_ratio=1.0,
            target_xy=np.array([cx, cy], dtype=np.float32) if track_mode == "always" else None,
            light_dir_xy=None,
            hand_scale=scale,
            mode="bbox",
        )

    pts = det.landmarks_px.astype(np.float32)
    conf = det.landmarks_conf
    hand_scale_2d = float(np.linalg.norm(pts[9] - pts[0]))
    if hand_scale_2d < 1e-3:
        hand_scale_2d = float(
            np.hypot(det.bbox_xyxy[2] - det.bbox_xyxy[0], det.bbox_xyxy[3] - det.bbox_xyxy[1])
        ) * 0.5

    tips_confident = conf is None or (float(conf[4]) >= JOINT_MIN_CONF and float(conf[8]) >= JOINT_MIN_CONF)
    if not tips_confident:
        confident = pts[conf >= JOINT_MIN_CONF]
        if len(confident) > 0:
            fallback = confident.mean(axis=0).astype(np.float32)
        else:
            fallback = np.array(
                [0.5 * (det.bbox_xyxy[0] + det.bbox_xyxy[2]), 0.5 * (det.bbox_xyxy[1] + det.bbox_xyxy[3])],
                dtype=np.float32,
            )
        return TargetEstimate(
            valid=(track_mode == "always"),
            pinching=False,
            pinch_ratio=1.0,
            target_xy=fallback if track_mode == "always" else None,
            light_dir_xy=None,
            hand_scale=hand_scale_2d,
            mode="fallback",
        )

    # Prefer 3D metric world landmarks for tilt/distance-invariant pinch ratio
    if det.world_landmarks is not None and len(det.world_landmarks) >= 21:
        wpts = det.world_landmarks.astype(np.float32)
        w_scale = float(np.linalg.norm(wpts[9] - wpts[0]))
        w_pinch = float(np.linalg.norm(wpts[8] - wpts[4]))
        pinch_ratio = w_pinch / w_scale if w_scale > 1e-6 else 1.0
    else:
        pinch_dist = float(np.linalg.norm(pts[8] - pts[4]))
        pinch_ratio = pinch_dist / hand_scale_2d if hand_scale_2d > 1e-6 else 1.0

    if prev_pinching:
        pinching = pinch_ratio <= release_ratio
    else:
        pinching = pinch_ratio < engage_ratio

    active = pinching if track_mode == "pinch" else True
    if not active:
        return TargetEstimate(
            valid=False,
            pinching=pinching,
            pinch_ratio=pinch_ratio,
            target_xy=None,
            light_dir_xy=None,
            hand_scale=hand_scale_2d,
            mode="open",
        )

    bases_confident = conf is None or (float(conf[2]) >= JOINT_MIN_CONF and float(conf[6]) >= JOINT_MIN_CONF)
    target_xy, light_dir_xy = _stable_work_point(pts, hand_scale_2d, use_rays=bases_confident)
    return TargetEstimate(
        valid=True,
        pinching=pinching,
        pinch_ratio=pinch_ratio,
        target_xy=target_xy,
        light_dir_xy=light_dir_xy,
        hand_scale=hand_scale_2d,
        mode="pinch" if pinching else "fingertip",
    )
