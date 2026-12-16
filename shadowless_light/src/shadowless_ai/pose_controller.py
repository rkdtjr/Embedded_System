"""4-axis palm-side illumination and stand-off distance pose controller.

Solves 2D (J1, J2) placement by coarse-to-fine cost minimization while deriving
(J3 wrist roll, J4 wrist pitch) analytically so the LED aims at the estimated hand point.
"""

from dataclasses import dataclass
import math

import numpy as np

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.hand_belief import HandBeliefState, HandWorldBelief
from shadowless_ai.occlusion import finger_points, fingers_blocked, palm_blocked
from shadowless_ai.kinematics import (
    JOINT_LIMITS_RAD,
    PinholeCameraModel,
    ServoStateModel,
    clamp_joints,
    forward_kinematics,
    solve_wrist_aim_batch,
)

PREFERRED_SIDE_VECTORS: dict[str, np.ndarray] = {
    "left": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "right": np.array([0.0, -1.0, 0.0], dtype=np.float64),
}


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return v / n


@dataclass(frozen=True, slots=True)
class PoseControllerConfig:
    target_distance_m: float = 0.21
    min_clearance_m: float = 0.12
    min_emitter_z_m: float = 0.13
    min_elevation_deg: float = 42.0
    max_elevation_deg: float = 58.0
    preferred_side: str = "left"
    work_offset_palm_m: float = 0.045
    work_offset_radial_m: float = 0.
    distance_tolerance_m: float = .020
    palm_radius_m: float = .050  # 45 mm disk + 5 mm allowance for pose error
    finger_radius_m: float = .009
    w_palm: float = 3.2
    w_dist: float = 1.
    w_wrist: float = .15
    w_smooth: float = .35
    w_margin: float = .6
    soft_margin_deg: float = 8.
    anchor_hysteresis_deg: float = 8.

    def __post_init__(self):
        for name in ("target_distance_m", "distance_tolerance_m", "palm_radius_m",
                     "finger_radius_m", "soft_margin_deg", "anchor_hysteresis_deg"):
            if not 0 < getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True, slots=True)
class PoseControlOutput:
    active: bool
    q_target_rad: np.ndarray
    q_target_deg: np.ndarray
    desired_light_dir: np.ndarray
    work_target_world: np.ndarray
    emitter_pos_world: np.ndarray
    emitter_distance_m: float
    aim_error_deg: float
    palm_alignment: float
    feasible: bool
    mode: str


class PalmSidePoseController:
    """Computes 4-axis joint targets that illuminate the palm side at a target stand-off distance."""

    def __init__(self, config: PoseControllerConfig | None = None) -> None:
        self.cfg = config or PoseControllerConfig()
        if self.cfg.preferred_side not in PREFERRED_SIDE_VECTORS:
            raise ValueError(f"preferred_side must be one of {tuple(PREFERRED_SIDE_VECTORS)}")
        self._preferred_xy = PREFERRED_SIDE_VECTORS[self.cfg.preferred_side].copy()
        self._last_cmd: np.ndarray | None = None

        q1_lo, q1_hi = float(JOINT_LIMITS_RAD[0, 0]), float(JOINT_LIMITS_RAD[0, 1])
        q2_lo, q2_hi = float(JOINT_LIMITS_RAD[1, 0]), float(JOINT_LIMITS_RAD[1, 1])
        yaw = np.linspace(q1_lo, q1_hi, 73)
        pitch = np.linspace(q2_lo, q2_hi, 51)
        g1, g2 = np.meshgrid(yaw, pitch)
        self._coarse_q1 = g1[::2, ::2].ravel()
        self._coarse_q2 = g2[::2, ::2].ravel()
        self._coarse_step1 = yaw[2] - yaw[0]
        self._coarse_step2 = pitch[2] - pitch[0]
        extra = np.ones(g1.shape, dtype=bool)
        extra[::2, ::2] = False
        self._extra_q1, self._extra_q2 = g1[extra], g2[extra]

    def reset(self) -> None:
        self._last_cmd = None

    def desired_light_dir(self, belief: HandBeliefState) -> np.ndarray:
        """Safe upper-hemisphere illumination direction (from target toward light source).

        Horizontal/downward palms stay above min_elevation_deg without straining the arm,
        and flat palms prefer the open thumb/radial side (falling back to preferred_side).
        """
        n = _normalize(belief.palm_normal_world)
        n_xy = np.array([n[0], n[1], 0.0], dtype=np.float64)
        h_norm = float(np.linalg.norm(n_xy))

        # When palm lies flat, use the thumb/radial open side if clear, else fixed preferred side
        rad = belief.radial_dir_world
        rad_xy = np.array([rad[0], rad[1], 0.0], dtype=np.float64)
        rad_norm = float(np.linalg.norm(rad_xy))
        flat_fallback = (rad_xy / rad_norm) if rad_norm > 0.35 else self._preferred_xy
        # Keep preferred_side bias gently blended when flat so it never flips erratically
        flat_dir = _normalize(0.75 * flat_fallback + 0.25 * self._preferred_xy)

        alpha = max(0.0, min(1.0, (h_norm - 0.20) / 0.35))
        palm_xy_dir = (n_xy / h_norm) if h_norm > 1e-6 else flat_dir
        h_dir = _normalize(alpha * palm_xy_dir + (1.0 - alpha) * flat_dir)

        min_el = math.radians(self.cfg.min_elevation_deg)
        max_el = math.radians(self.cfg.max_elevation_deg)
        if n[2] <= 0.0:
            elev = min_el
        else:
            raw_el = math.atan2(float(n[2]), max(h_norm, 1e-6))
            elev = max(min_el, min(max_el, raw_el))

        return _normalize(math.cos(elev) * h_dir + np.array([0.0, 0.0, math.sin(elev)], dtype=np.float64))

    def workpiece_point(self, belief: HandBeliefState) -> np.ndarray:
        """Estimate object centre in front of the palm, with optional tool offset."""
        point = (belief.position_world
                 + self.cfg.work_offset_palm_m * _normalize(belief.palm_normal_world)
                 + self.cfg.work_offset_radial_m * _normalize(belief.radial_dir_world))
        point[2] = max(.015, point[2])
        return point

    def _select(self, q1, q2, belief, target, desired, q_now, fingers):
        """Reject bad rays first. Rank by side and distance before motion cost."""
        cfg = self.cfg
        q3, q4, ok, err, src, _ = solve_wrist_aim_batch(q1, q2, target, iterations=3)
        delta = src - target
        dist = np.linalg.norm(delta, axis=1)
        diff = np.abs(dist - cfg.target_distance_m)
        ok &= (err < np.radians(1.)) & (src[:, 2] >= cfg.min_emitter_z_m)
        ok &= diff <= cfg.distance_tolerance_m
        ok &= (dist >= cfg.min_clearance_m) & (delta[:, 2] > 0)
        n = _normalize(belief.palm_normal_world)
        ok &= ~palm_blocked(target, src, belief.position_world, n, cfg.palm_radius_m)
        ids = np.flatnonzero(ok)
        if not len(ids):
            return None

        q = np.column_stack((q1, q2, q3, q4))
        front = delta @ n > 0
        tier = (~front).astype(int)
        unit = delta / np.maximum(dist[:, None], 1e-9)
        alignment = unit @ desired
        travel = ((q - q_now)**2).sum(1)
        margin = np.radians(cfg.soft_margin_deg)
        room = np.minimum(q - JOINT_LIMITS_RAD[:, 0], JOINT_LIMITS_RAD[:, 1] - q)
        edge = (np.maximum(0., 1. - room / margin)**2).sum(1)
        # Use the previous arm placement only if it still passes all checks.
        cost = (cfg.w_dist * (diff / cfg.distance_tolerance_m)**2
                + cfg.w_palm * (1. - alignment) + cfg.w_smooth * travel
                + cfg.w_wrist * (q3*q3 + q4*q4) + cfg.w_margin * edge)
        if self._last_cmd is not None:
            movement = np.max(np.abs(q[:, :2] - self._last_cmd[:2]), axis=1)
            cost += .25 * np.minimum(1., movement / np.radians(cfg.anchor_hysteresis_deg))
        ranked = ids[np.lexsort((cost[ids], tier[ids]))]
        # Test the more expensive capsule geometry lazily in rank order.
        for start in range(0, len(ranked), 32):
            batch = ranked[start:start + 32]
            clear = ~fingers_blocked(target, src[batch], fingers, cfg.finger_radius_m)
            if clear.any():
                i = batch[clear.argmax()]
                return q[i], int(tier[i])
        return None

    def hold(self, belief, q_now):
        self.reset()
        fk = forward_kinematics(q_now)
        return PoseControlOutput(
            active=False, feasible=False, mode="HOLD",
            q_target_rad=q_now.copy(), q_target_deg=np.degrees(q_now),
            desired_light_dir=self.desired_light_dir(belief),
            work_target_world=self.workpiece_point(belief), emitter_pos_world=fk.p_emitter,
            emitter_distance_m=0., aim_error_deg=0., palm_alignment=0.,
        )

    def compute(self, belief: HandBeliefState, q_now_rad: np.ndarray) -> PoseControlOutput:
        q_now = clamp_joints(q_now_rad)
        if not belief.valid:
            return self.hold(belief, q_now)
        target = self.workpiece_point(belief)
        desired = self.desired_light_dir(belief)
        fingers = finger_points(belief)
        if not (np.isfinite(target).all() and np.isfinite(fingers).all()
                and np.isfinite(desired).all()):
            return self.hold(belief, q_now)

        # Always re-solve the wrists at the previous arm pose. Blending wrist
        # angles after selection can put the beam back through the hand.
        anchor = self._last_cmd if self._last_cmd is not None else q_now
        q1 = np.append(self._coarse_q1, anchor[0])
        q2 = np.append(self._coarse_q2, anchor[1])
        args = belief, target, desired, q_now, fingers
        best = self._select(q1, q2, *args)
        # Search between samples before settling for a side view. A purely
        # downward normal cannot have a front view with the source above.
        if best is None or (best[1] and belief.palm_normal_world[2] > -.999):
            extra = self._select(self._extra_q1, self._extra_q2, *args)
            if extra is not None and (best is None or extra[1] < best[1]):
                best = extra
        if best is None:
            return self.hold(belief, q_now)
        for span in (1., .25):
            q, _ = best
            # Include the incumbent exactly, even at a joint limit.
            offsets = np.linspace(-span, span, 9)
            g1, g2 = np.meshgrid(q[0] + offsets * self._coarse_step1,
                                 q[1] + offsets * self._coarse_step2)
            f1 = np.clip(g1.ravel(), *JOINT_LIMITS_RAD[0])
            f2 = np.clip(g2.ravel(), *JOINT_LIMITS_RAD[1])
            refined = self._select(f1, f2, *args)
            if refined is not None:
                best = refined

        q, tier = best
        self._last_cmd = q.copy()
        fk = forward_kinematics(q)
        diff = fk.p_emitter - target
        dist = float(np.linalg.norm(diff))
        unit = diff / dist
        error = math.acos(float(np.clip(-fk.emitter_axis @ unit, -1., 1.)))
        return PoseControlOutput(
            active=True, feasible=True, mode=("FRONT", "SIDE")[tier],
            q_target_rad=q, q_target_deg=np.degrees(q),
            desired_light_dir=desired, work_target_world=target,
            emitter_pos_world=fk.p_emitter, emitter_distance_m=dist,
            aim_error_deg=math.degrees(error),
            palm_alignment=float(unit @ _normalize(belief.palm_normal_world)),
        )


@dataclass(frozen=True, slots=True)
class WorldControlStep:
    belief: HandBeliefState
    control: PoseControlOutput
    q_est_rad: np.ndarray


class WorldControlPipeline:
    """End-to-end 4-axis world-model pipeline: servo state -> hand belief -> palm-side controller."""

    def __init__(
        self,
        *,
        handedness_mode: str = "auto",
        hand_scale: float = 1.0,
        camera_yaw_deg: float = 0.0,
        speed_limit_deg_s: float = 30.0,
        controller_config: PoseControllerConfig | None = None,
        coast_timeout_sec: float = 0.45,
    ) -> None:
        self.servo = ServoStateModel(speed_limit_deg_s=speed_limit_deg_s)
        self.belief = HandWorldBelief(
            handedness_mode=handedness_mode,
            hand_scale=hand_scale,
            coast_timeout_sec=coast_timeout_sec,
        )
        self.controller = PalmSidePoseController(controller_config)
        self._camera_yaw_deg = float(camera_yaw_deg)
        self._last_active_sec: float | None = None

    def reset(self, t_sec: float, q_rad: np.ndarray | None = None) -> None:
        self._last_active_sec = None
        self.servo.reset(t_sec, q_rad)
        self.belief.reset()
        self.controller.reset()

    def step(
        self,
        det: HandDetection | None,
        *,
        frame_width: int,
        frame_height: int,
        t_capture_sec: float,
        t_now_sec: float | None = None,
        allow_track: bool = True,
    ) -> WorldControlStep:
        now = t_capture_sec if t_now_sec is None else t_now_sec
        # Mirror shadowless_ctrl.c DATA_TIMEOUT_MS even if capture/inference stalls.
        if self._last_active_sec is not None and now >= self._last_active_sec + 0.300:
            expiry = self._last_active_sec + 0.300
            q_hold = self.servo.step(expiry)
            self.servo.step(expiry, q_hold)
            self._last_active_sec = None
            self.controller.reset()
        q_now = self.servo.step(now)
        q_at_capture = self.servo.query(t_capture_sec)
        fk_capture = forward_kinematics(q_at_capture, camera_yaw_deg=self._camera_yaw_deg)
        cam = PinholeCameraModel.from_fovy(
            frame_width, frame_height, camera_yaw_deg=self._camera_yaw_deg
        )

        belief_state = self.belief.update(det if allow_track else None, now, fk_capture, cam)
        ctrl_out = (self.controller.compute(belief_state, q_now) if allow_track
                    else self.controller.hold(belief_state, q_now))
        self.servo.step(now, ctrl_out.q_target_rad)
        self._last_active_sec = now if ctrl_out.active else None

        return WorldControlStep(belief=belief_state, control=ctrl_out, q_est_rad=self.servo.q_est)
