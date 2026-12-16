"""4-axis hardware v7 kinematics, pinhole camera projection, and servo state tracking.

All lengths are in meters and angles in radians unless explicitly suffixed with _deg or _px.
"""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from shadowless_ai.hardware_constants import (
    CAMERA_FOVY_DEG,
    CAMERA_OFFSET_M,
    EMITTER_OFFSET_M,
    FRONT_LINK_M,
    JOINT_RANGE_DEG,
    SHOULDER_HEIGHT_M,
    SPEED_LIMIT_DEG_S,
)

JOINT_LIMITS_RAD = np.radians(np.asarray(JOINT_RANGE_DEG, dtype=np.float64))
EMITTER_OFFSET_VEC = np.asarray(EMITTER_OFFSET_M, dtype=np.float64)
CAMERA_OFFSET_VEC = np.asarray(CAMERA_OFFSET_M, dtype=np.float64)
OPTICAL_AXIS_LOCAL = np.array([0.0, 0.0, -1.0], dtype=np.float64)

# OpenCV camera frame (+x right, +y down, +z forward) in head_body frame at neutral:
# matches Embedded_MuJoCo head_camera (image up = +X, image right = -Y, view = -Z).
_BASE_R_HEAD_CAM = np.array(
    [
        [0.0, -1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


def rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y_neg(rad: float) -> np.ndarray:
    """Rotation by +rad around (0, -1, 0)."""
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], dtype=np.float64)


def rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def clamp_joints(q_rad: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(q_rad, dtype=np.float64), JOINT_LIMITS_RAD[:, 0], JOINT_LIMITS_RAD[:, 1])


@dataclass(frozen=True, slots=True)
class LampKinematicsState:
    q_rad: np.ndarray
    p_shoulder: np.ndarray
    p_head: np.ndarray
    R_arm: np.ndarray
    R_head: np.ndarray
    p_emitter: np.ndarray
    emitter_axis: np.ndarray
    p_camera: np.ndarray
    R_world_cam: np.ndarray


def head_to_camera_rotation(camera_yaw_deg: float = 0.0) -> np.ndarray:
    if abs(camera_yaw_deg) < 1e-9:
        return _BASE_R_HEAD_CAM.copy()
    return _BASE_R_HEAD_CAM @ rot_z(math.radians(camera_yaw_deg))


def forward_kinematics(q_rad: np.ndarray, *, camera_yaw_deg: float = 0.0) -> LampKinematicsState:
    q = np.asarray(q_rad, dtype=np.float64)
    q1, q2, q3, q4 = float(q[0]), float(q[1]), float(q[2]), float(q[3])

    p_shoulder = np.array([0.0, 0.0, SHOULDER_HEIGHT_M], dtype=np.float64)
    R_arm = rot_z(q1) @ rot_y_neg(q2)
    p_head = p_shoulder + R_arm @ np.array([FRONT_LINK_M, 0.0, 0.0], dtype=np.float64)
    R_head = R_arm @ rot_x(q3) @ rot_y_neg(q4)

    p_emitter = p_head + R_head @ EMITTER_OFFSET_VEC
    emitter_axis = R_head @ OPTICAL_AXIS_LOCAL
    p_camera = p_head + R_head @ CAMERA_OFFSET_VEC
    R_world_cam = R_head @ head_to_camera_rotation(camera_yaw_deg)

    return LampKinematicsState(
        q_rad=q.copy(),
        p_shoulder=p_shoulder,
        p_head=p_head,
        R_arm=R_arm,
        R_head=R_head,
        p_emitter=p_emitter,
        emitter_axis=emitter_axis,
        p_camera=p_camera,
        R_world_cam=R_world_cam,
    )


@dataclass(frozen=True, slots=True)
class WristAimSolution:
    q3_rad: float
    q4_rad: float
    feasible: bool
    aim_error_rad: float
    p_emitter: np.ndarray
    emitter_axis: np.ndarray


def solve_wrist_aim(
    q1_rad: float,
    q2_rad: float,
    target_world: np.ndarray,
    *,
    compensate_emitter_offset: bool = True,
    iterations: int = 3,
) -> WristAimSolution:
    """Analytical J3 (roll) and J4 (pitch) aiming solution for a given (J1, J2)."""
    target = np.asarray(target_world, dtype=np.float64)
    p_shoulder = np.array([0.0, 0.0, SHOULDER_HEIGHT_M], dtype=np.float64)
    R_arm = rot_z(q1_rad) @ rot_y_neg(q2_rad)
    p_head = p_shoulder + R_arm @ np.array([FRONT_LINK_M, 0.0, 0.0], dtype=np.float64)

    q3_lo, q3_hi = float(JOINT_LIMITS_RAD[2, 0]), float(JOINT_LIMITS_RAD[2, 1])
    q4_lo, q4_hi = float(JOINT_LIMITS_RAD[3, 0]), float(JOINT_LIMITS_RAD[3, 1])

    p_src = p_head
    q3_raw = 0.0
    q4_raw = 0.0
    q3_clamped = 0.0
    q4_clamped = 0.0
    n_iter = iterations if compensate_emitter_offset else 1

    for _ in range(n_iter):
        v_w = target - p_src
        dist = float(np.linalg.norm(v_w))
        if dist < 1e-6:
            break
        d_arm = R_arm.T @ (v_w / dist)
        q4_raw = math.asin(max(-1.0, min(1.0, float(d_arm[0]))))
        q3_raw = math.atan2(float(d_arm[1]), float(-d_arm[2]))
        q3_clamped = max(q3_lo, min(q3_hi, q3_raw))
        q4_clamped = max(q4_lo, min(q4_hi, q4_raw))
        if compensate_emitter_offset:
            R_head = R_arm @ rot_x(q3_clamped) @ rot_y_neg(q4_clamped)
            p_src = p_head + R_head @ EMITTER_OFFSET_VEC

    R_head = R_arm @ rot_x(q3_clamped) @ rot_y_neg(q4_clamped)
    p_emitter = p_head + R_head @ EMITTER_OFFSET_VEC
    emitter_axis = R_head @ OPTICAL_AXIS_LOCAL
    to_target = target - p_emitter
    dist = float(np.linalg.norm(to_target))
    if dist < 1e-6:
        aim_error = math.pi
    else:
        cos_err = max(-1.0, min(1.0, float(np.dot(emitter_axis, to_target / dist))))
        aim_error = math.acos(cos_err)

    feasible = (q3_lo <= q3_raw <= q3_hi) and (q4_lo <= q4_raw <= q4_hi)
    return WristAimSolution(
        q3_rad=q3_clamped,
        q4_rad=q4_clamped,
        feasible=feasible,
        aim_error_rad=aim_error,
        p_emitter=p_emitter,
        emitter_axis=emitter_axis,
    )


def solve_wrist_aim_batch(
    q1_rad: np.ndarray,
    q2_rad: np.ndarray,
    target_world: np.ndarray,
    *,
    iterations: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized wrist aiming IK for arrays of (q1, q2) candidates.

    Returns (q3, q4, feasible, aim_error_rad, p_emitter, emitter_axis).
    """
    q1 = np.asarray(q1_rad, dtype=np.float64)
    q2 = np.asarray(q2_rad, dtype=np.float64)
    n = q1.shape[0]
    target = np.asarray(target_world, dtype=np.float64)

    c1, s1 = np.cos(q1), np.sin(q1)
    c2, s2 = np.cos(q2), np.sin(q2)

    # Columns of R_arm = R_z(q1) @ R_y(-q2)
    r00, r01, r02 = c1 * c2, -s1, -c1 * s2
    r10, r11, r12 = s1 * c2, c1, -s1 * s2
    r20, r21, r22 = s2, np.zeros(n), c2

    p_head = np.stack(
        [FRONT_LINK_M * r00, FRONT_LINK_M * r10, SHOULDER_HEIGHT_M + FRONT_LINK_M * r20],
        axis=-1,
    )

    q3_lo, q3_hi = float(JOINT_LIMITS_RAD[2, 0]), float(JOINT_LIMITS_RAD[2, 1])
    q4_lo, q4_hi = float(JOINT_LIMITS_RAD[3, 0]), float(JOINT_LIMITS_RAD[3, 1])

    p_src = p_head.copy()
    q3_raw = np.zeros(n, dtype=np.float64)
    q4_raw = np.zeros(n, dtype=np.float64)
    q3 = np.zeros(n, dtype=np.float64)
    q4 = np.zeros(n, dtype=np.float64)

    ex, ey, ez = float(EMITTER_OFFSET_VEC[0]), float(EMITTER_OFFSET_VEC[1]), float(EMITTER_OFFSET_VEC[2])

    for _ in range(iterations):
        vw = target[None, :] - p_src
        dist = np.maximum(np.linalg.norm(vw, axis=-1), 1e-6)
        dw = vw / dist[:, None]
        dx = r00 * dw[:, 0] + r10 * dw[:, 1] + r20 * dw[:, 2]
        dy = r01 * dw[:, 0] + r11 * dw[:, 1] + r21 * dw[:, 2]
        dz = r02 * dw[:, 0] + r12 * dw[:, 1] + r22 * dw[:, 2]

        q4_raw = np.arcsin(np.clip(dx, -1.0, 1.0))
        q3_raw = np.arctan2(dy, -dz)
        q3 = np.clip(q3_raw, q3_lo, q3_hi)
        q4 = np.clip(q4_raw, q4_lo, q4_hi)

        c3, s3 = np.cos(q3), np.sin(q3)
        c4, s4 = np.cos(q4), np.sin(q4)
        # R_x(q3) @ R_y(-q4) @ EMITTER_OFFSET_VEC in arm frame
        ox_arm = c4 * ex - s4 * ez
        oy_arm = -s3 * s4 * ex + c3 * ey - s3 * c4 * ez
        oz_arm = c3 * s4 * ex + s3 * ey + c3 * c4 * ez
        p_src = p_head + np.stack(
            [
                r00 * ox_arm + r01 * oy_arm + r02 * oz_arm,
                r10 * ox_arm + r11 * oy_arm + r12 * oz_arm,
                r20 * ox_arm + r21 * oy_arm + r22 * oz_arm,
            ],
            axis=-1,
        )

    c3, s3 = np.cos(q3), np.sin(q3)
    c4, s4 = np.cos(q4), np.sin(q4)
    # R_x(q3) @ R_y(-q4) @ [0, 0, -1] in arm frame
    ax_arm = s4
    ay_arm = s3 * c4
    az_arm = -c3 * c4
    emitter_axis = np.stack(
        [
            r00 * ax_arm + r01 * ay_arm + r02 * az_arm,
            r10 * ax_arm + r11 * ay_arm + r12 * az_arm,
            r20 * ax_arm + r21 * ay_arm + r22 * az_arm,
        ],
        axis=-1,
    )

    to_target = target[None, :] - p_src
    dist = np.maximum(np.linalg.norm(to_target, axis=-1), 1e-6)
    cos_err = np.clip(np.sum(emitter_axis * (to_target / dist[:, None]), axis=-1), -1.0, 1.0)
    aim_error = np.arccos(cos_err)
    feasible = (q3_raw >= q3_lo) & (q3_raw <= q3_hi) & (q4_raw >= q4_lo) & (q4_raw <= q4_hi)
    return q3, q4, feasible, aim_error, p_src, emitter_axis


@dataclass(frozen=True, slots=True)
class PinholeCameraModel:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    camera_yaw_deg: float = 0.0

    @classmethod
    def from_fovy(
        cls,
        width: int,
        height: int,
        *,
        fovy_deg: float = CAMERA_FOVY_DEG,
        camera_yaw_deg: float = 0.0,
    ) -> "PinholeCameraModel":
        fy = (height * 0.5) / math.tan(math.radians(fovy_deg) * 0.5)
        return cls(
            width=width,
            height=height,
            fx=fy,
            fy=fy,
            cx=width * 0.5,
            cy=height * 0.5,
            camera_yaw_deg=camera_yaw_deg,
        )

    def intrinsic_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def pixel_to_cam_normalized(self, uv: np.ndarray) -> np.ndarray:
        pts = np.asarray(uv, dtype=np.float64)
        return np.stack([(pts[..., 0] - self.cx) / self.fx, (pts[..., 1] - self.cy) / self.fy], axis=-1)

    def pixel_to_cam_ray(self, uv: np.ndarray) -> np.ndarray:
        xy = self.pixel_to_cam_normalized(uv)
        ray = np.concatenate([xy, np.ones(xy.shape[:-1] + (1,), dtype=np.float64)], axis=-1)
        norm = np.maximum(np.linalg.norm(ray, axis=-1, keepdims=True), 1e-9)
        return ray / norm

    def project_cam(self, pts_cam: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_cam, dtype=np.float64)
        z = np.maximum(pts[..., 2], 1e-6)
        u = self.fx * (pts[..., 0] / z) + self.cx
        v = self.fy * (pts[..., 1] / z) + self.cy
        return np.stack([u, v], axis=-1)

    def project_world(self, pts_world: np.ndarray, fk: LampKinematicsState) -> tuple[np.ndarray, np.ndarray]:
        """Returns (uv_px, z_cam_m)."""
        pts = np.asarray(pts_world, dtype=np.float64)
        pts_cam = (pts - fk.p_camera) @ fk.R_world_cam
        return self.project_cam(pts_cam), pts_cam[..., 2]


class ServoStateModel:
    """Open-loop slew-rate servo estimator with timestamp history for capture-latency alignment."""

    def __init__(
        self,
        *,
        initial_q_rad: np.ndarray | None = None,
        speed_limit_deg_s: float = SPEED_LIMIT_DEG_S,
        history_sec: float = 1.0,
    ) -> None:
        q0 = np.zeros(4, dtype=np.float64) if initial_q_rad is None else clamp_joints(initial_q_rad)
        self._q_est = q0.copy()
        self._q_target = q0.copy()
        self._max_speed_rad_s = math.radians(speed_limit_deg_s)
        self._history_sec = history_sec
        self._last_t: float | None = None
        self._history: deque[tuple[float, np.ndarray]] = deque()

    @property
    def q_est(self) -> np.ndarray:
        return self._q_est.copy()

    @property
    def q_target(self) -> np.ndarray:
        return self._q_target.copy()

    def reset(self, t_sec: float, q_rad: np.ndarray | None = None) -> None:
        q0 = np.zeros(4, dtype=np.float64) if q_rad is None else clamp_joints(q_rad)
        self._q_est = q0.copy()
        self._q_target = q0.copy()
        self._last_t = t_sec
        self._history.clear()
        self._history.append((t_sec, q0.copy()))

    def step(self, t_sec: float, q_target_rad: np.ndarray | None = None) -> np.ndarray:
        if q_target_rad is not None:
            self._q_target = clamp_joints(q_target_rad)
        if self._last_t is None:
            self._last_t = t_sec
            self._history.append((t_sec, self._q_est.copy()))
            return self._q_est.copy()

        dt = max(0.0, t_sec - self._last_t)
        if dt > 0.0:
            max_step = self._max_speed_rad_s * dt
            delta = np.clip(self._q_target - self._q_est, -max_step, max_step)
            self._q_est = clamp_joints(self._q_est + delta)
            self._last_t = t_sec
            self._history.append((t_sec, self._q_est.copy()))
            cutoff = t_sec - self._history_sec
            while len(self._history) > 2 and self._history[0][0] < cutoff:
                self._history.popleft()
        return self._q_est.copy()

    def query(self, t_sec: float) -> np.ndarray:
        if not self._history:
            return self._q_est.copy()
        if t_sec <= self._history[0][0]:
            return self._history[0][1].copy()
        if t_sec >= self._history[-1][0]:
            return self._history[-1][1].copy()

        prev_t, prev_q = self._history[0]
        for cur_t, cur_q in self._history:
            if cur_t >= t_sec:
                span = cur_t - prev_t
                if span <= 1e-9:
                    return cur_q.copy()
                alpha = (t_sec - prev_t) / span
                return (1.0 - alpha) * prev_q + alpha * cur_q
            prev_t, prev_q = cur_t, cur_q
        return self._q_est.copy()
