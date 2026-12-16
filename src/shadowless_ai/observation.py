"""Vision observation helpers: palm optical distance, crop check, and radial-thumb axis."""

import math

import numpy as np

from shadowless_ai.backends.base import HandDetection

CAMERA_FOVY_DEG = 41.0
PALM_POINTS = (0, 5, 9, 13, 17)
PALM_IN_VIEW_MIN = 4
THUMB_MCP = 2


def radial_thumb_axis_camera(det: HandDetection) -> np.ndarray | None:
    """Unit vector in camera axes blending pinky->index MCP with pinky->thumb MCP."""
    pts = det.world_landmarks
    if pts is None or np.shape(pts) != (21, 3):
        return None
    p17 = np.asarray(pts[17], dtype=np.float64)
    across = np.asarray(pts[5], dtype=np.float64) - p17
    thumb = np.asarray(pts[THUMB_MCP], dtype=np.float64) - p17
    across_len = float(np.linalg.norm(across))
    thumb_len = float(np.linalg.norm(thumb))
    if not (math.isfinite(across_len) and math.isfinite(thumb_len)) or across_len < 1e-6 or thumb_len < 1e-6:
        return None
    span = across / across_len + thumb / thumb_len
    norm = float(np.linalg.norm(span))
    if norm < 1e-6:
        return None
    return span / norm


def palm_distance_mm(det: HandDetection, focal_px: float, hand_scale: float = 1.0) -> float | None:
    """Approximate optical depth (mm) from visible palm spans, correcting tilt with 3D landmarks when available."""
    pts = det.landmarks_px
    if pts is None or len(pts) < 21:
        return None
    conf = det.landmarks_conf
    metric = det.world_landmarks
    if metric is not None and np.shape(metric) != (21, 3):
        metric = None
    scales = []
    # Wrist to middle MCP, index to pinky MCP, and two palm diagonals.
    for i, j, mm in ((0, 9, 95.), (5, 17, 75.), (0, 5, 96.), (0, 17, 90.)):
        if conf is not None and (conf[i] < .30 or conf[j] < .30):
            continue
        if metric is not None:
            full = float(np.linalg.norm(metric[j] - metric[i]))
            if full > 1e-6:
                mm *= float(np.linalg.norm(metric[j, :2] - metric[i, :2])) / full
            if mm < 25.:
                continue
        px = float(np.linalg.norm(pts[i, :2] - pts[j, :2]))
        if math.isfinite(px) and px >= 8.:
            scales.append(px / (mm * hand_scale))
    if len(scales) < 2:
        return None
    return focal_px / float(np.median(scales))


def palm_points_in_view(det: HandDetection, width: int, height: int) -> int:
    pts = det.landmarks_px
    if pts is None or len(pts) < 21:
        return len(PALM_POINTS)
    palm = np.asarray(pts, dtype=np.float64)[list(PALM_POINTS), :2]
    return int(((palm >= 0) & (palm < (width, height))).all(axis=1).sum())
