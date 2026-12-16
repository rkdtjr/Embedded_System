"""Line-of-sight tests in world metres for a palm disk and finger capsules."""

import numpy as np

from shadowless_ai.hand_belief import FINGER_BONES, HandBeliefState, canonical_hand_m

_START, _END = np.array([(a, b) for a, b, _ in FINGER_BONES]).T


def finger_points(belief: HandBeliefState) -> np.ndarray:
    if belief.landmarks_world is not None:
        return belief.landmarks_world
    # An open hand is the fallback when individual joints are unavailable.
    x = belief.radial_dir_world * (-1 if belief.handedness == "left" else 1)
    z = belief.palm_normal_world
    y = np.cross(z, x)
    axes = np.stack((x, y, z))
    return belief.position_world + canonical_hand_m(belief.handedness) @ axes


def palm_blocked(target, sources, center, normal, radius):
    """Does the segment from target to each source cross the palm disk?"""
    ray = sources - target
    denom = ray @ normal
    height = (center - target) @ normal
    t = np.divide(height, denom, out=np.full_like(denom, -1.), where=np.abs(denom) > 1e-10)
    if abs(height) < 1e-10:
        # In the palm plane, use the nearest point on each segment.
        t = np.clip((ray @ (center - target)) / np.maximum((ray*ray).sum(1), 1e-12), 0, 1)
    offset = target - center + t[:, None] * ray
    return (t >= 0) & (t <= 1) & ((offset * offset).sum(1) <= radius**2)


def fingers_blocked(target, sources, points, radius):
    """Minimum squared distance between each light segment and each finger bone.

    Solve first against the infinite light line, clamping the bone coordinate.
    If the nearest point is beyond a light endpoint, project that endpoint
    back onto the bone. Works for parallel rays and collapsed bones too.
    """
    a = points[_START] - target
    b = points[_END] - points[_START]
    rays = sources - target
    length = np.linalg.norm(rays, axis=1)[:, None]
    unit = rays / np.maximum(length, 1e-12)
    ua, ub = unit @ a.T, unit @ b.T
    aa, ab, bb = (a*a).sum(1), (a*b).sum(1), (b*b).sum(1)
    s = np.clip((ua*ub - ab) / np.maximum(bb - ub*ub, 1e-14), 0, 1)
    t = np.clip(ua + s*ub, 0, length)
    s = np.clip((t*ub - ab) / np.maximum(bb, 1e-14), 0, 1)
    d2 = aa + s*(2*ab + s*bb) + t*(t - 2*(ua + s*ub))
    return np.any(d2 <= radius**2, axis=1)
