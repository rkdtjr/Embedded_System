"""Constant-scale hand skeleton, rule-based handedness, and 3D world-frame belief estimator.

Coordinates are in meters (world frame: desk z=0, +X forward, +Y left, +Z up).
Palm normal points out of the palm side (+Z_hand in the canonical hand frame).
"""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.kinematics import LampKinematicsState, PinholeCameraModel

# Canonical right-hand 21 landmarks (m) centered on the palm:
# +X_h = radial (thumb/index), +Y_h = distal (fingers), +Z_h = out of palm (+n_palm).
CANONICAL_HAND_RIGHT_M = np.array(
    [
        [0.000, -0.048, 0.000],  # 0  wrist
        [0.028, -0.020, 0.010],  # 1  thumb CMC
        [0.048, 0.006, 0.016],   # 2  thumb MCP
        [0.064, 0.026, 0.018],   # 3  thumb IP
        [0.076, 0.042, 0.016],   # 4  thumb TIP
        [0.032, 0.042, 0.000],   # 5  index MCP
        [0.036, 0.082, 0.000],   # 6  index PIP
        [0.038, 0.106, 0.000],   # 7  index DIP
        [0.039, 0.124, 0.000],   # 8  index TIP
        [0.004, 0.047, 0.000],   # 9  middle MCP
        [0.004, 0.091, 0.000],   # 10 middle PIP
        [0.004, 0.118, 0.000],   # 11 middle DIP
        [0.004, 0.138, 0.000],   # 12 middle TIP
        [-0.020, 0.042, 0.000],  # 13 ring MCP
        [-0.022, 0.082, 0.000],  # 14 ring PIP
        [-0.024, 0.107, 0.000],  # 15 ring DIP
        [-0.025, 0.125, 0.000],  # 16 ring TIP
        [-0.042, 0.032, 0.000],  # 17 pinky MCP
        [-0.046, 0.062, 0.000],  # 18 pinky PIP
        [-0.049, 0.080, 0.000],  # 19 pinky DIP
        [-0.051, 0.095, 0.000],  # 20 pinky TIP
    ],
    dtype=np.float64,
)

PALM_ANCHOR_INDICES = (0, 1, 2, 5, 9, 13, 17)
RIGID_PALM_BONES: tuple[tuple[int, int, float], ...] = (
    (0, 5, 1.0),
    (0, 9, 1.0),
    (0, 13, 1.0),
    (0, 17, 1.0),
    (5, 9, 0.9),
    (9, 13, 0.9),
    (13, 17, 0.9),
    (5, 17, 1.0),
    (5, 13, 0.9),
    (9, 17, 0.9),
    (0, 1, 0.8),
    (1, 5, 0.8),
)
FINGER_BONES: tuple[tuple[int, int, float], ...] = (
    (1, 2, 0.6),
    (2, 3, 0.5),
    (3, 4, 0.45),
    (5, 6, 0.6),
    (6, 7, 0.5),
    (7, 8, 0.45),
    (9, 10, 0.6),
    (10, 11, 0.5),
    (11, 12, 0.45),
    (13, 14, 0.55),
    (14, 15, 0.45),
    (15, 16, 0.4),
    (17, 18, 0.55),
    (18, 19, 0.45),
    (19, 20, 0.4),
)
ALL_DEPTH_BONES = RIGID_PALM_BONES + FINGER_BONES

DESK_MIN_HAND_Z_M = 0.015
DESK_MAX_HAND_Z_M = 0.40


def canonical_hand_m(handedness: str = "right", hand_scale: float = 1.0) -> np.ndarray:
    pts = CANONICAL_HAND_RIGHT_M * float(hand_scale)
    if handedness == "left":
        pts = pts.copy()
        pts[:, 0] *= -1.0
    return pts


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return np.zeros_like(v, dtype=np.float64)
    return v / n


def _cross2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _so3_interpolate(R_cur: np.ndarray, R_obs: np.ndarray, gain: float) -> np.ndarray:
    alpha = max(0.0, min(1.0, float(gain)))
    R_err = R_cur.T @ R_obs
    rvec, _ = cv2.Rodrigues(R_err)
    R_step, _ = cv2.Rodrigues(rvec * alpha)
    R_next = R_cur @ R_step
    u, _, vt = np.linalg.svd(R_next)
    R_ortho = u @ vt
    if np.linalg.det(R_ortho) < 0.0:
        u[:, -1] *= -1.0
        R_ortho = u @ vt
    return R_ortho


def _nudge_normal_on_sphere(n_cur: np.ndarray, target_dir: np.ndarray, gain: float) -> np.ndarray:
    n0 = _normalize(n_cur)
    n1 = _normalize(target_dir)
    if float(np.linalg.norm(n0)) < 1e-6 or float(np.linalg.norm(n1)) < 1e-6:
        return n0
    dot = max(-1.0, min(1.0, float(np.dot(n0, n1))))
    theta = math.acos(dot)
    if theta < 1e-6:
        return n0
    sin_t = math.sin(theta)
    w0 = math.sin((1.0 - gain) * theta) / sin_t
    w1 = math.sin(gain * theta) / sin_t
    return _normalize(w0 * n0 + w1 * n1)


def _finger_chain_length_px(
    pts: np.ndarray, vis: np.ndarray, chain: tuple[int, int, int, int]
) -> tuple[float, float]:
    """Returns (estimated_full_length_px, canonical_coverage_fraction)."""
    canon = CANONICAL_HAND_RIGHT_M
    total_canon = 0.0
    obs_canon = 0.0
    obs_px = 0.0
    for a, b in zip(chain[:-1], chain[1:]):
        seg_m = float(np.linalg.norm(canon[b] - canon[a]))
        total_canon += seg_m
        if vis[a] and vis[b]:
            obs_canon += seg_m
            obs_px += float(np.linalg.norm(pts[b] - pts[a]))
    if obs_canon <= 1e-6:
        return 0.0, 0.0
    frac = obs_canon / total_canon
    return obs_px / frac, frac


@dataclass(frozen=True, slots=True)
class HandAnatomyRules:
    anatomy_valid: bool
    index_longer_than_pinky: bool | None
    pinky_to_index_ratio: float | None
    thumb_separated: bool | None
    thumb_on_index_side: bool | None
    winding_2d: float | None
    palm_curl_dir_2d: np.ndarray | None
    handedness_vote: float


def evaluate_hand_rules(
    landmarks_px: np.ndarray,
    visible: np.ndarray,
    *,
    camera_downward: bool = True,
) -> HandAnatomyRules:
    """Rule-based anatomical check and handedness vote from 2D landmarks.

    Uses index > pinky length and lateral thumb separation (no classifier).
    handedness_vote > 0 votes right hand, < 0 votes left hand.
    """
    pts = np.asarray(landmarks_px, dtype=np.float64)
    vis = np.asarray(visible, dtype=bool)

    idx_len, idx_cov = _finger_chain_length_px(pts, vis, (5, 6, 7, 8))
    pnk_len, pnk_cov = _finger_chain_length_px(pts, vis, (17, 18, 19, 20))
    pinky_to_index: float | None = None
    index_longer: bool | None = None
    if idx_cov >= 0.4 and pnk_cov >= 0.4 and idx_len > 1e-3:
        pinky_to_index = pnk_len / idx_len
        index_longer = pinky_to_index < 1.05
    elif vis[0] and vis[5] and vis[17]:
        d5 = float(np.linalg.norm(pts[5] - pts[0]))
        d17 = float(np.linalg.norm(pts[17] - pts[0]))
        if d5 > 1e-3:
            pinky_to_index = d17 / d5
            index_longer = pinky_to_index < 1.08

    # Thumb separation and radial-side check
    thumb_indices = [i for i in (4, 3, 2) if vis[i]]
    thumb_separated: bool | None = None
    thumb_on_index_side: bool | None = None
    if thumb_indices and vis[5] and vis[17]:
        t_pt = pts[thumb_indices[0]]
        knuckle_vec = pts[5] - pts[17]
        knuckle_span = float(np.linalg.norm(knuckle_vec))
        if knuckle_span > 1e-3:
            d_idx = float(np.linalg.norm(t_pt - pts[5]))
            d_pnk = float(np.linalg.norm(t_pt - pts[17]))
            thumb_on_index_side = d_idx < d_pnk * 1.15
            if vis[0] and vis[9]:
                axis = _normalize(pts[9] - pts[0])
                perp = abs(_cross2d(t_pt - pts[0], axis))
                palm_scale = max(float(np.linalg.norm(pts[9] - pts[0])), knuckle_span)
                thumb_separated = (perp / palm_scale) > 0.22
            else:
                thumb_separated = (d_idx / knuckle_span) > 0.18

    # Signed 2D palm winding (same sign convention as cross2d(p5 - p0, p17 - p0))
    winding_2d: float | None = None
    if vis[0] and vis[5] and vis[17]:
        winding_2d = _cross2d(pts[5] - pts[0], pts[17] - pts[0])
    elif vis[1] and vis[5] and vis[17]:
        winding_2d = _cross2d(pts[5] - pts[1], pts[17] - pts[1])
    elif vis[2] and vis[5] and vis[17]:
        winding_2d = -_cross2d(pts[2] - pts[5], pts[17] - pts[5])

    # Handedness-independent 2D palm-side cue from finger curl and thumb opposition
    curl_vecs = []
    for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        if vis[mcp] and vis[pip] and vis[tip]:
            base_dir = _normalize(pts[pip] - pts[mcp])
            seg = pts[tip] - pts[pip]
            perp = seg - float(np.dot(seg, base_dir)) * base_dir
            seg_len = float(np.linalg.norm(seg))
            if seg_len > 1e-3 and float(np.linalg.norm(perp)) > 0.18 * seg_len:
                curl_vecs.append(_normalize(perp))
    if vis[4] and vis[5] and vis[9] and vis[0]:
        palm_mid = 0.5 * (pts[5] + pts[9])
        axis = _normalize(palm_mid - pts[0])
        v_th = pts[4] - palm_mid
        perp_th = v_th - float(np.dot(v_th, axis)) * axis
        if float(np.linalg.norm(perp_th)) > 5.0:
            curl_vecs.append(_normalize(perp_th) * 0.5)
    palm_curl_dir = _normalize(np.mean(curl_vecs, axis=0)) if curl_vecs else None

    anatomy_valid = True
    if index_longer is False and pinky_to_index is not None and pinky_to_index > 1.25:
        anatomy_valid = False
    if thumb_on_index_side is False:
        anatomy_valid = False

    # Rule-based handedness vote:
    # Overhead desk camera sees the dorsum of a working hand by default:
    # right hand dorsum has winding_2d > 0, left hand dorsum has winding_2d < 0.
    vote = 0.0
    if anatomy_valid and winding_2d is not None and abs(winding_2d) > 80.0:
        strength = 0.4
        if index_longer is True:
            strength += 0.3
        if thumb_separated is True and thumb_on_index_side is True:
            strength += 0.3
        if camera_downward:
            vote = strength if winding_2d > 0.0 else -strength

    return HandAnatomyRules(
        anatomy_valid=anatomy_valid,
        index_longer_than_pinky=index_longer,
        pinky_to_index_ratio=pinky_to_index,
        thumb_separated=thumb_separated,
        thumb_on_index_side=thumb_on_index_side,
        winding_2d=winding_2d,
        palm_curl_dir_2d=palm_curl_dir,
        handedness_vote=vote,
    )


def estimate_depth_from_bones(
    landmarks_px: np.ndarray,
    visible: np.ndarray,
    conf: np.ndarray,
    cam: PinholeCameraModel,
    *,
    handedness: str = "right",
    hand_scale: float = 1.0,
    R_cam_hand: np.ndarray | None = None,
) -> tuple[float | None, float, int]:
    """Constant-scale monocular depth estimate from any subset of visible bones.

    Returns (z_cam_m, variance_m2, bone_count).
    """
    pts = np.asarray(landmarks_px, dtype=np.float64)
    vis = np.asarray(visible, dtype=bool)
    canon = canonical_hand_m(handedness, hand_scale)
    focal = 0.5 * (cam.fx + cam.fy)

    estimates = []
    weights = []
    rigid_count = 0

    for a, b, base_w in ALL_DEPTH_BONES:
        if not (vis[a] and vis[b]):
            continue
        px_len = float(np.linalg.norm(pts[b] - pts[a]))
        if px_len < 4.0:
            continue
        bone_vec = canon[b] - canon[a]
        bone_m = float(np.linalg.norm(bone_vec))
        if bone_m < 1e-4:
            continue

        if R_cam_hand is not None:
            qa = R_cam_hand @ canon[a]
            qb = R_cam_hand @ canon[b]
            d_cam = qb - qa
            mid_uv = 0.5 * (pts[a] + pts[b])
            r_mid = cam.pixel_to_cam_normalized(mid_uv)
            # First-order pinhole projection accounting for off-axis radial perspective from d_cam[2]
            eff_len = math.hypot(
                float(d_cam[0] - r_mid[0] * d_cam[2]),
                float(d_cam[1] - r_mid[1] * d_cam[2]),
            )
            proj_factor = eff_len / bone_m
            if proj_factor < 0.35:
                continue
            r_a = cam.pixel_to_cam_normalized(pts[a])
            r_b = cam.pixel_to_cam_normalized(pts[b])
            r_len = float(np.linalg.norm(r_b - r_a))
            if r_len < 1e-5:
                continue
            z_ij = eff_len / r_len - 0.5 * float(qa[2] + qb[2])
        else:
            proj_factor = 1.0
            z_ij = focal * bone_m / px_len
        if not (0.04 <= z_ij <= 1.2):
            continue
        c_pair = min(float(conf[a]), float(conf[b]))
        w = base_w * max(0.2, c_pair) * (proj_factor ** 2)
        estimates.append(z_ij)
        weights.append(w)
        if base_w >= 0.8:
            rigid_count += 1

    if not estimates:
        return None, 1.0, 0

    est_arr = np.asarray(estimates, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    if R_cam_hand is None and len(est_arr) >= 3:
        # Without orientation prior, foreshortening biases Z upward; lower quartile rejects foreshortened pairs.
        z_est = float(np.percentile(est_arr, 25))
    else:
        order = np.argsort(est_arr)
        cum_w = np.cumsum(w_arr[order])
        med_idx = int(np.searchsorted(cum_w, 0.5 * cum_w[-1]))
        z_est = float(est_arr[order[min(med_idx, len(order) - 1)]])

    spread = float(np.std(est_arr)) if len(est_arr) >= 3 else 0.04
    base_std = 0.020 if rigid_count >= 3 else 0.045
    z_std = math.hypot(base_std, 0.5 * spread) / math.sqrt(max(1.0, min(len(est_arr), 8) / 2.0))
    return z_est, z_std * z_std, len(est_arr)


@dataclass(frozen=True, slots=True)
class HandBeliefState:
    valid: bool
    existence: float
    handedness: str
    position_world: np.ndarray
    velocity_world: np.ndarray
    palm_normal_world: np.ndarray
    radial_dir_world: np.ndarray
    pos_std_m: float
    normal_std_rad: float
    visible_joints: int
    depth_bones_used: int
    pnp_used: bool
    rules: HandAnatomyRules | None
    landmarks_world: np.ndarray | None = None


class HandWorldBelief:
    """World-frame 6D position/velocity EKF + SO(3) palm orientation belief filter."""

    def __init__(
        self,
        *,
        handedness_mode: str = "auto",
        hand_scale: float = 1.0,
        min_joint_conf: float = 0.35,
        coast_timeout_sec: float = 0.45,
        vel_damping_tau_sec: float = 0.18,
        process_accel_m_s2: float = 1.0,
        orient_process_rad_s: float = 0.25,
    ) -> None:
        if handedness_mode not in ("auto", "right", "left"):
            raise ValueError(f"Unsupported handedness_mode: {handedness_mode}")
        self._handedness_mode = handedness_mode
        self._handedness = "left" if handedness_mode == "left" else "right"
        self._handedness_score = -2.0 if handedness_mode == "left" else (2.0 if handedness_mode == "right" else 0.0)
        self._hand_scale = float(hand_scale)
        self._min_joint_conf = float(min_joint_conf)
        self._coast_timeout_sec = float(coast_timeout_sec)
        self._vel_damping_tau = float(vel_damping_tau_sec)
        self._process_accel = float(process_accel_m_s2)
        self._orient_process = float(orient_process_rad_s)

        self._reacquire = None
        self._joint_offsets = None
        self._initialized = False
        self._x = np.zeros(6, dtype=np.float64)
        self._P = np.diag([0.05**2, 0.05**2, 0.05**2, 0.25**2, 0.25**2, 0.25**2])
        # Neutral hand orientation on desk (det=+1): palm down (-Z), fingers -X, radial -Y
        self._R_world_hand = np.array(
            [
                [0.0, -1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
        self._orient_var = 0.6**2
        self._existence = 0.0
        self._last_t: float | None = None
        self._last_obs_t: float | None = None
        self._last_visible = 0
        self._last_bones = 0
        self._last_pnp = False
        self._last_rules: HandAnatomyRules | None = None

    def reset(self) -> None:
        self._reacquire = None
        self._joint_offsets = None
        self._initialized = False
        self._x[:] = 0.0
        self._P = np.diag([0.05**2, 0.05**2, 0.05**2, 0.25**2, 0.25**2, 0.25**2])
        self._orient_var = 0.6**2
        self._existence = 0.0
        self._last_t = None
        self._last_obs_t = None
        self._last_visible = 0
        self._last_bones = 0
        self._last_pnp = False
        self._last_rules = None

    def state(self) -> HandBeliefState:
        pos_std = math.sqrt(float(np.trace(self._P[:3, :3])) / 3.0)
        radial_sign = -1.0 if self._handedness == "left" else 1.0
        return HandBeliefState(
            valid=(
                self._initialized and self._existence >= 0.25
                and self._last_t is not None and self._last_obs_t is not None
                and self._last_t - self._last_obs_t <= self._coast_timeout_sec
            ),
            existence=self._existence,
            handedness=self._handedness,
            position_world=self._x[:3].copy(),
            velocity_world=self._x[3:].copy(),
            palm_normal_world=_normalize(self._R_world_hand[:, 2]),
            radial_dir_world=_normalize(radial_sign * self._R_world_hand[:, 0]),
            pos_std_m=pos_std,
            normal_std_rad=math.sqrt(max(1e-6, self._orient_var)),
            visible_joints=self._last_visible,
            depth_bones_used=self._last_bones,
            pnp_used=self._last_pnp,
            rules=self._last_rules,
            landmarks_world=None if self._joint_offsets is None else self._joint_offsets + self._x[:3],
        )

    def predict(self, t_sec: float) -> HandBeliefState:
        if self._last_t is None:
            self._last_t = t_sec
            return self.state()

        dt = max(0.0, t_sec - self._last_t)
        self._last_t = t_sec
        if not self._initialized or dt <= 0.0:
            return self.state()

        decay = math.exp(-dt / self._vel_damping_tau)
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        F[3, 3] = decay
        F[4, 4] = decay
        F[5, 5] = decay

        self._x = F @ self._x
        self._x[2] = float(np.clip(self._x[2], DESK_MIN_HAND_Z_M, DESK_MAX_HAND_Z_M))

        a2 = self._process_accel ** 2
        q_pos = 0.25 * a2 * (dt ** 4) + (0.002 * dt) ** 2
        q_pv = 0.5 * a2 * (dt ** 3)
        q_vel = a2 * (dt ** 2)
        Q = np.zeros((6, 6), dtype=np.float64)
        for i in range(3):
            Q[i, i] = q_pos
            Q[i, i + 3] = q_pv
            Q[i + 3, i] = q_pv
            Q[i + 3, i + 3] = q_vel

        self._P = F @ self._P @ F.T + Q
        self._orient_var = min(2.0, self._orient_var + (self._orient_process * dt) ** 2)

        if self._last_obs_t is not None and (t_sec - self._last_obs_t) > self._coast_timeout_sec:
            self._existence = max(0.0, self._existence - 2.5 * dt)
        else:
            self._existence = max(0.0, self._existence - 0.5 * dt)
        return self.state()

    def _update_handedness(self, pts, visible, cam, rules) -> None:
        if self._handedness_mode != "auto" or not rules.anatomy_valid:
            return
        # Winding alone confuses a palm-up hand with the opposite hand's back.
        # Compare mirrored 3D fits only with off-plane thumb evidence.
        ids = [i for i in PALM_ANCHOR_INDICES if visible[i]]
        if len(ids) < 6 or not (visible[1] or visible[2]):
            return
        K = cam.intrinsic_matrix()
        errors = []
        for hand in ("right", "left"):
            obj = canonical_hand_m(hand, self._hand_scale)[ids]
            ok, r, t = cv2.solvePnP(obj, pts[ids], K, None, flags=cv2.SOLVEPNP_SQPNP)
            if not ok or not 0.04 <= t[2, 0] <= 1.2:
                return
            proj, _ = cv2.projectPoints(obj, r, t, K, None)
            errors.append(float(np.linalg.norm(proj.reshape(-1, 2) - pts[ids], axis=1).mean()))
        delta = errors[1] - errors[0]
        if min(errors) > 14 or abs(delta) < max(.35, .15 * min(errors)):
            return
        self._handedness_score = float(np.clip(self._handedness_score + np.sign(delta), -6, 6))
        if abs(self._handedness_score) >= 1:
            self._handedness = "right" if self._handedness_score > 0 else "left"

    def _solve_palm_pnp(
        self,
        landmarks_px: np.ndarray,
        visible: np.ndarray,
        cam: PinholeCameraModel,
        fk: LampKinematicsState,
        rules: HandAnatomyRules,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        anchor_ids = [idx for idx in PALM_ANCHOR_INDICES if visible[idx]]
        if len(anchor_ids) < 4:
            return None

        canon = canonical_hand_m(self._handedness, self._hand_scale)
        obj_pts = canon[anchor_ids].astype(np.float64)
        img_pts = landmarks_px[anchor_ids].astype(np.float64)
        K = cam.intrinsic_matrix()
        dist = np.zeros(4, dtype=np.float64)

        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None
        t = tvec.reshape(3)
        if not (0.04 <= t[2] <= 1.2):
            return None

        R_cam_hand, _ = cv2.Rodrigues(rvec)
        proj_sq, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
        best_err = float(np.mean(np.linalg.norm(proj_sq.reshape(-1, 2) - img_pts, axis=-1)))
        if self._initialized:
            # Refine with iterative PnP starting from current belief to avoid planar flip jumps
            R_prior_cam = fk.R_world_cam.T @ self._R_world_hand
            rvec_init, _ = cv2.Rodrigues(R_prior_cam)
            tvec_init = (fk.R_world_cam.T @ (self._x[:3] - fk.p_camera)).reshape(3, 1)
            if tvec_init[2, 0] > 0.04:
                ok_ref, rvec_ref, tvec_ref = cv2.solvePnP(
                    obj_pts,
                    img_pts,
                    K,
                    dist,
                    rvec=rvec_init,
                    tvec=tvec_init,
                    useExtrinsicGuess=True,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
                if ok_ref and 0.04 <= float(tvec_ref[2, 0]) <= 1.2:
                    R_ref, _ = cv2.Rodrigues(rvec_ref)
                    proj_ref, _ = cv2.projectPoints(obj_pts, rvec_ref, tvec_ref, K, dist)
                    err_ref = float(np.mean(np.linalg.norm(proj_ref.reshape(-1, 2) - img_pts, axis=-1)))
                    if err_ref <= best_err + 3.0:
                        R_cam_hand, t = R_ref, tvec_ref.reshape(3)
                        best_err = err_ref

        if best_err > 14.0:
            return None

        # Enforce 2D winding sign consistency on palm normal z in camera frame
        if rules.winding_2d is not None and abs(rules.winding_2d) > 80.0:
            palm_toward_cam = (rules.winding_2d < 0.0) if self._handedness == "right" else (rules.winding_2d > 0.0)
            if palm_toward_cam and R_cam_hand[2, 2] > 0.25:
                return None
            if (not palm_toward_cam) and R_cam_hand[2, 2] < -0.25:
                return None

        return R_cam_hand, t

    def _estimate_palm_center_uv(
        self,
        landmarks_px: np.ndarray,
        visible: np.ndarray,
        conf: np.ndarray,
        cam: PinholeCameraModel,
        fk: LampKinematicsState,
        z_cam: float,
    ) -> np.ndarray | None:
        vis_ids = [i for i in range(len(visible)) if visible[i]]
        if not vis_ids:
            return None

        canon = canonical_hand_m(self._handedness, self._hand_scale)
        R_cam_hand = fk.R_world_cam.T @ self._R_world_hand
        palm_uv_estimates = []
        weights = []

        for idx in vis_ids:
            offset_cam = R_cam_hand @ canon[idx]
            du = cam.fx * offset_cam[0] / max(z_cam, 0.05)
            dv = cam.fy * offset_cam[1] / max(z_cam, 0.05)
            est_uv = landmarks_px[idx] - np.array([du, dv], dtype=np.float64)
            w = float(conf[idx]) * (1.5 if idx in PALM_ANCHOR_INDICES else 0.7)
            palm_uv_estimates.append(est_uv)
            weights.append(max(0.1, w))

        w_arr = np.asarray(weights, dtype=np.float64)
        uv_arr = np.asarray(palm_uv_estimates, dtype=np.float64)
        return np.sum(uv_arr * w_arr[:, None], axis=0) / np.sum(w_arr)

    def _ekf_update_bearing(
        self,
        uv_px: np.ndarray,
        cam: PinholeCameraModel,
        fk: LampKinematicsState,
        sigma_px: float,
    ) -> bool:
        p_c = fk.R_world_cam.T @ (self._x[:3] - fk.p_camera)
        z_c = float(p_c[2])
        if z_c < 0.04:
            return False

        z_meas = cam.pixel_to_cam_normalized(uv_px)
        h = np.array([p_c[0] / z_c, p_c[1] / z_c], dtype=np.float64)
        innov = z_meas - h

        J_proj = np.array(
            [[1.0 / z_c, 0.0, -p_c[0] / (z_c * z_c)], [0.0, 1.0 / z_c, -p_c[1] / (z_c * z_c)]],
            dtype=np.float64,
        )
        H = np.zeros((2, 6), dtype=np.float64)
        H[:, :3] = J_proj @ fk.R_world_cam.T

        r_u = (sigma_px / cam.fx) ** 2
        r_v = (sigma_px / cam.fy) ** 2
        R = np.diag([r_u, r_v])

        S = H @ self._P @ H.T + R
        d2 = float(innov.T @ np.linalg.solve(S, innov))
        if not math.isfinite(d2) or d2 > 36.0:
            return False

        K = self._P @ H.T @ np.linalg.inv(S)
        self._x = self._x + K @ innov
        self._x[2] = float(np.clip(self._x[2], DESK_MIN_HAND_Z_M, DESK_MAX_HAND_Z_M))
        I_KH = np.eye(6) - K @ H
        self._P = I_KH @ self._P @ I_KH.T + K @ R @ K.T
        return True

    def _ekf_update_depth(self, z_obs: float, r_z: float, fk: LampKinematicsState) -> None:
        cam_z_world = fk.R_world_cam[:, 2]
        h = float(np.dot(cam_z_world, self._x[:3] - fk.p_camera))
        innov = z_obs - h

        H = np.zeros((1, 6), dtype=np.float64)
        H[0, :3] = cam_z_world
        S = float((H @ self._P @ H.T)[0, 0]) + r_z
        if S <= 1e-9 or (innov * innov) / S > 25.0:
            return

        K = (self._P @ H.T) / S
        self._x = self._x + K[:, 0] * innov
        self._x[2] = float(np.clip(self._x[2], DESK_MIN_HAND_Z_M, DESK_MAX_HAND_Z_M))
        I_KH = np.eye(6) - K @ H
        self._P = I_KH @ self._P @ I_KH.T + r_z * (K @ K.T)

    def update(
        self,
        det: HandDetection | None,
        t_sec: float,
        fk: LampKinematicsState,
        cam: PinholeCameraModel,
    ) -> HandBeliefState:
        self.predict(t_sec)
        self._last_visible = 0
        self._last_bones = 0
        self._last_pnp = False
        self._last_rules = None

        if det is None or det.landmarks_px is None or len(det.landmarks_px) < 21:
            return self.state()

        pts = np.asarray(det.landmarks_px, dtype=np.float64)
        if det.landmarks_conf is not None and len(det.landmarks_conf) >= 21:
            conf = np.asarray(det.landmarks_conf, dtype=np.float64)
        else:
            conf = np.full(21, max(0.5, float(det.score)), dtype=np.float64)

        in_bounds = (
            (pts[:, 0] >= -0.15 * cam.width)
            & (pts[:, 0] <= 1.15 * cam.width)
            & (pts[:, 1] >= -0.15 * cam.height)
            & (pts[:, 1] <= 1.15 * cam.height)
        )
        visible = (conf >= self._min_joint_conf) & in_bounds
        vis_count = int(np.sum(visible))
        self._last_visible = vis_count
        if vis_count == 0:
            return self.state()

        camera_downward = float(fk.R_world_cam[2, 2]) < -0.3
        rules = evaluate_hand_rules(pts, visible, camera_downward=camera_downward)
        self._last_rules = rules
        old_hand = self._handedness
        self._update_handedness(pts, visible, cam, rules)

        # 1. Try 3D PnP on rigid palm anchors when enough are visible
        pnp_res = self._solve_palm_pnp(pts, visible, cam, fk, rules) if rules.anatomy_valid else None
        R_cam_hand_for_depth = None
        if pnp_res is not None:
            R_cam_hand, t_cam_pnp = pnp_res
            R_obs_world = fk.R_world_cam @ R_cam_hand
            self._last_pnp = True
            R_cam_hand_for_depth = R_cam_hand

            # High measurement variance suppresses monocular coplanar PnP tilt jitter
            r_orient = 0.55 ** 2
            if not self._initialized or self._handedness != old_hand:
                self._R_world_hand = R_obs_world
                self._orient_var = 0.35 ** 2
            else:
                gain = min(0.25, self._orient_var / (self._orient_var + r_orient))
                self._R_world_hand = _so3_interpolate(self._R_world_hand, R_obs_world, gain)
                self._orient_var = max(0.04**2, (1.0 - gain) * self._orient_var)
        else:
            # Partial joints: gently nudge palm normal using 2D curl/thumb cue if available
            if self._initialized and rules.palm_curl_dir_2d is not None:
                cue_cam = np.array([rules.palm_curl_dir_2d[0], rules.palm_curl_dir_2d[1], 0.0], dtype=np.float64)
                cue_world = _normalize(fk.R_world_cam @ cue_cam)
                r_partial = 0.65 ** 2
                gain = 0.35 * self._orient_var / (self._orient_var + r_partial)
                n_new = _nudge_normal_on_sphere(self._R_world_hand[:, 2], cue_world, gain)
                x_axis = _normalize(self._R_world_hand[:, 0] - float(np.dot(self._R_world_hand[:, 0], n_new)) * n_new)
                if float(np.linalg.norm(x_axis)) > 1e-6:
                    y_axis = _normalize(np.cross(n_new, x_axis))
                    self._R_world_hand = np.column_stack([x_axis, y_axis, n_new])
            if self._initialized:
                R_cam_hand_for_depth = fk.R_world_cam.T @ self._R_world_hand

        # 2. Constant-scale monocular depth from all visible bones
        z_obs, r_z, n_bones = estimate_depth_from_bones(
            pts,
            visible,
            conf,
            cam,
            handedness=self._handedness,
            hand_scale=self._hand_scale,
            R_cam_hand=R_cam_hand_for_depth,
        )
        self._last_bones = n_bones

        if pnp_res is not None:
            z_pnp = float(t_cam_pnp[2])
            if z_obs is None:
                z_obs, r_z = z_pnp, 0.025 ** 2
            else:
                z_obs = 0.65 * z_pnp + 0.35 * z_obs
                r_z = min(r_z, 0.022 ** 2)

        # 3. Estimate 2D palm center even when only partial joints are visible
        z_for_offset = (
            float(np.dot(fk.R_world_cam[:, 2], self._x[:3] - fk.p_camera))
            if self._initialized
            else (z_obs if z_obs is not None else 0.22)
        )
        z_for_offset = max(0.06, z_for_offset)
        palm_uv = self._estimate_palm_center_uv(pts, visible, conf, cam, fk, z_for_offset)
        if palm_uv is None:
            return self.state()

        # 4. A rejected bearing must not refresh track age. Reacquire
        # after two consistent, well-observed positions, never a single jump.
        initializing = not self._initialized
        if not initializing:
            mean_conf = float(np.mean(conf[visible]))
            sigma_px = (12.0 if vis_count >= 5 else 20.0) / max(0.35, mean_conf)
            if self._ekf_update_bearing(palm_uv, cam, fk, sigma_px=sigma_px):
                if z_obs is not None:
                    self._ekf_update_depth(z_obs, max(r_z, 0.035 ** 2), fk)
            elif z_obs is not None and vis_count >= 5 and rules.anatomy_valid:
                initializing = True
            else:
                self._reacquire = None
                return self.state()

        if initializing:
            z_init = z_obs if z_obs is not None else 0.22
            ray_cam = cam.pixel_to_cam_normalized(palm_uv)
            p_cam_init = np.array([ray_cam[0] * z_init, ray_cam[1] * z_init, z_init], dtype=np.float64)
            if self._initialized and pnp_res is not None:
                # The old depth can bias a partial hand's image centroid.
                p_cam_init = t_cam_pnp
            p_world_init = fk.p_camera + fk.R_world_cam @ p_cam_init
            p_world_init[2] = float(np.clip(p_world_init[2], DESK_MIN_HAND_Z_M, DESK_MAX_HAND_Z_M))
            if self._initialized:
                prev = self._reacquire
                self._reacquire = (t_sec, p_world_init)
                if (prev is None or not 0 < t_sec - prev[0] <= .2
                        or np.linalg.norm(prev[1] - p_world_init) > .05):
                    return self.state()
            self._x[:3] = p_world_init
            self._x[3:] = 0.0
            self._P = np.diag([0.025**2, 0.025**2, 0.045**2, 0.2**2, 0.2**2, 0.2**2])
            self._initialized = True
        self._reacquire = None

        # Monocular approximation: retain template depth per joint and use
        # measured image bearings for visible joints. Coast with the palm.
        offsets = canonical_hand_m(self._handedness, self._hand_scale) @ self._R_world_hand.T
        depth = (self._x[:3] + offsets - fk.p_camera) @ fk.R_world_cam[:, 2]
        use = visible & (depth > .04)
        xy = cam.pixel_to_cam_normalized(pts[use])
        local = np.column_stack((xy, np.ones(len(xy)))) * depth[use, None]
        offsets[use] = fk.p_camera + local @ fk.R_world_cam.T - self._x[:3]
        self._joint_offsets = offsets
        self._last_obs_t = t_sec
        self._existence = min(1.0, self._existence + (0.45 if vis_count >= 4 else 0.25))
        return self.state()
