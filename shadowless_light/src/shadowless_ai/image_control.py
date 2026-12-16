"""Image-space aiming that places the lamp on the palm-facing side, without a world hand model."""

import math

import numpy as np

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.hardware_constants import CAMERA_FOVY_DEG, JOINT_RANGE_DEG, SPEED_LIMIT_DEG_S
from shadowless_ai.kinematics import forward_kinematics, solve_wrist_aim, solve_wrist_aim_batch

MIN_ELEVATION = math.radians(35.)
BASE_RATE_DEG_S = 25.
BASE_GAIN = 3.
NORMAL_TAU_S = .2
# Per-frame EMA weight on palm size (inverse distance), as in lamp-control.
SIZE_EMA = .3
HAND_CONFIRM_FRAMES = 3
AIM_GAIN_DEG_S = 60.
# Start and stop thresholds; the gap between them keeps noise from toggling motion.
AIM_START, AIM_STOP = .05, .02
MOVE_START_DEG, MOVE_STOP_DEG = 2., .5
PLAN_GRID_DEG = 5.
PLAN_SWITCH_MARGIN = .05
# Near the reach limit many poses cost about the same, so demand a relative gain too.
PLAN_SWITCH_RATIO = .15
WORK_TAU_S = .25
DROPOUT_HOLD_S = .4
DISTANCE_HOLD_S = .5
# A palm that shrinks below this share of its size within the window was
# likely a close hand re-detected as just its fingers: do not approach it.
SHRINK_RATIO = .55
SHRINK_WINDOW_S = .3
SHRINK_LOCK_S = 2.
# With fewer palm points (wrist and finger MCPs) in frame, treat the hand as
# at least this much too close so the lamp backs off.
PALM_POINTS = (0, 5, 9, 13, 17)
PALM_IN_VIEW_MIN = 4
CROPPED_SIZE_GAIN = math.exp(.15)


def palm_normal_camera(det: HandDetection) -> np.ndarray | None:
    """Palm-facing unit vector in camera axes, using only this frame."""
    pts = det.world_landmarks
    hand = (det.handedness or "").lower()
    if hand not in ("right", "left") or pts is None or pts.shape != (21, 3):
        return None
    # Index and little-finger MCPs span the palm with the wrist.
    a, b = pts[5] - pts[0], pts[17] - pts[0]
    cross = np.cross(a, b)
    area = float(np.linalg.norm(cross))
    if not math.isfinite(area) or area <= max(1e-6, .15 * np.linalg.norm(a) * np.linalg.norm(b)):
        return None
    return cross / (area if hand == "right" else -area)


LIGHT_AXES = ("normal", "radial", "ulnar", "radial-thumb")


def light_axis_camera(det: HandDetection, axis: str) -> np.ndarray | None:
    """Unit vector in camera axes from the work point toward where the light should be.

    normal: palm-facing normal (needs handedness).
    radial / ulnar: little-finger MCP to index MCP or the reverse.
    radial-thumb: equal blend of the least-squares line through the four finger
    MCPs (little to index) and the vector from the little MCP, projected onto
    that line, to the thumb MCP.
    Point differences need no handedness.
    """
    if axis == "normal":
        return palm_normal_camera(det)
    pts = det.world_landmarks
    if pts is None or np.shape(pts) != (21, 3):
        return None
    return _combine_axis(pts, axis)


FINGER_MCPS = (5, 9, 13, 17)
THUMB_MCP = 2


def _axis_joints(axis: str) -> tuple[int, ...]:
    return FINGER_MCPS + (THUMB_MCP,) if axis == "radial-thumb" else (17, 5)


def _knuckle_line(pts) -> tuple[np.ndarray, np.ndarray] | None:
    """Least-squares line through the finger MCPs, oriented little to index."""
    mcps = np.array([pts[i] for i in FINGER_MCPS], dtype=np.float64)
    centre = mcps.mean(0)
    _, spread, vt = np.linalg.svd(mcps - centre)
    if not math.isfinite(spread[0]) or spread[0] < 1e-6:
        return None
    line = vt[0]
    return centre, (line if line @ (mcps[0] - mcps[-1]) >= 0 else -line)


def _combine_axis(pts, axis: str) -> np.ndarray | None:
    if axis == "radial-thumb":
        fit = _knuckle_line(pts)
        if fit is None:
            return None
        centre, line = fit
        foot = centre + float((np.asarray(pts[17], dtype=np.float64) - centre) @ line) * line
        parts = (line, np.asarray(pts[THUMB_MCP], dtype=np.float64) - foot)
    else:
        parts = (np.asarray(pts[5] - pts[17], dtype=np.float64),)
    span = np.zeros(3)
    for part in parts:
        length = float(np.linalg.norm(part))
        if not math.isfinite(length) or length < 1e-6:
            return None
        span += part / length
    norm = float(np.linalg.norm(span))
    if norm < 1e-6:
        return None
    return span / (-norm if axis == "ulnar" else norm)


def light_axis_on_plane(det: HandDetection, axis: str, fk, work: np.ndarray, focal: float,
                        width: int, height: int) -> np.ndarray | None:
    """World axis from 2D keypoints, assuming the joints lie level with the work point.

    For pose models without metric landmarks. The palm normal cannot be
    recovered this way.
    """
    pts = det.landmarks_px
    if axis == "normal" or pts is None or len(pts) < 21:
        return None
    conf = det.landmarks_conf
    joints = {}
    for i in _axis_joints(axis):
        if conf is not None and conf[i] < .30:
            return None
        u, v = float(pts[i, 0]), float(pts[i, 1])
        ray = fk.R_world_cam @ np.array([(u - width / 2) / focal, (v - height / 2) / focal, 1.])
        # Grazing rays put the intersection far away on a small pixel error.
        if ray[2] > -.2 * float(np.linalg.norm(ray)):
            return None
        joints[i] = fk.p_camera + ray * ((work[2] - fk.p_camera[2]) / ray[2])
    return _combine_axis(joints, axis)


def palm_distance_mm(det: HandDetection, focal_px: float, hand_scale: float) -> float | None:
    """Approximate optical depth from visible palm spans, ignoring foreshortening."""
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
            # Metric landmarks share the camera axes, so their image-plane span
            # already includes the foreshortening of a tilted palm.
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
    # Favor less foreshortened spans without relying on a single landmark.
    return focal_px / float(np.percentile(scales, 75))


def extract_plane_uv(det: HandDetection, axis: str) -> np.ndarray | None:
    """Return (5, 2) pixel coordinates for joints (5, 9, 13, 17, 2) when confident enough for plane-axis fallback."""
    pts = det.landmarks_px
    if axis == "normal" or pts is None or len(pts) < 21:
        return None
    conf = det.landmarks_conf
    for i in _axis_joints(axis):
        if conf is not None and conf[i] < .30:
            return None
    return np.asarray(pts[(5, 9, 13, 17, 2), :2], dtype=np.float64)


def palm_points_in_view(det: HandDetection, width: int, height: int) -> int:
    pts = det.landmarks_px
    if pts is None or len(pts) < 21:
        return len(PALM_POINTS)
    palm = np.asarray(pts, dtype=np.float64)[list(PALM_POINTS), :2]
    return int(((palm >= 0) & (palm < (width, height))).all(axis=1).sum())


def lamp_goal_direction(axis_world: np.ndarray) -> np.ndarray | None:
    """Direction from the work point to the lamp: the hand axis, kept above the horizon."""
    horizontal = math.hypot(axis_world[0], axis_world[1])
    if axis_world[2] >= math.sin(MIN_ELEVATION):
        return axis_world
    if horizontal < .2:
        # An axis pointing into the desk has no side reachable from above.
        return None
    flat = axis_world[:2] / horizontal
    return np.r_[math.cos(MIN_ELEVATION) * flat, math.sin(MIN_ELEVATION)]


def base_pose_costs(cands_deg: np.ndarray, q_now_deg: np.ndarray, work: np.ndarray,
                    goal: np.ndarray | None, target_m: float, tol_m: float) -> np.ndarray:
    """Cost of each (J1, J2) candidate with the wrist aimed at the work point; inf if unusable.

    Distance outside the tolerance band dominates, alignment with the goal
    direction comes next, then wrist strain and travel from the current pose.
    """
    q = np.radians(cands_deg)
    q3, q4, ok, err, src, _ = solve_wrist_aim_batch(q[:, 0], q[:, 1], work, iterations=2)
    delta = src - work
    dist = np.linalg.norm(delta, axis=1)
    ok = ok & (err < math.radians(1.5)) & (delta[:, 2] > .03) & (dist > .12)
    miss = dist - target_m
    excess = np.maximum(0., np.abs(miss) - tol_m) / tol_m
    cost = 4. * excess**2 + .05 * (miss / tol_m)**2
    cost += .1 * (np.degrees(q3)**2 + np.degrees(q4)**2) / 3600.
    cost += .3 * (((cands_deg - q_now_deg[:2]) / 60.)**2).sum(1)
    if goal is not None:
        align = np.arccos(np.clip((delta / np.maximum(dist, 1e-9)[:, None]) @ goal, -1., 1.))
        cost += (align / math.radians(30.))**2
    cost[~ok] = np.inf
    return cost


def plan_base_pose(q_now_deg: np.ndarray, work: np.ndarray, goal: np.ndarray | None,
                   target_m: float, tol_m: float, limits: np.ndarray,
                   previous: np.ndarray | None = None) -> np.ndarray | None:
    """Best reachable (J1, J2) over the whole joint range, kept unless clearly beaten."""
    (lo1, hi1), (lo2, hi2) = limits[0], limits[1]
    g1, g2 = np.meshgrid(np.arange(lo1, hi1 + 1e-6, PLAN_GRID_DEG),
                         np.arange(lo2, hi2 + 1e-6, PLAN_GRID_DEG))
    rows = [np.column_stack((g1.ravel(), g2.ravel())), q_now_deg[None, :2]]
    if previous is not None:
        rows.append(previous[None])
    cands = np.vstack(rows)
    args = q_now_deg, work, goal, target_m, tol_m
    cost = base_pose_costs(cands, *args)
    i = int(np.argmin(cost))
    if not math.isfinite(cost[i]):
        return previous
    offsets = np.arange(-4., 4.1, 1.)
    f1, f2 = np.meshgrid(cands[i, 0] + offsets, cands[i, 1] + offsets)
    fine = np.column_stack((np.clip(f1.ravel(), lo1, hi1), np.clip(f2.ravel(), lo2, hi2)))
    fine_cost = base_pose_costs(fine, *args)
    j = int(np.argmin(fine_cost))
    best, best_cost = fine[j], float(fine_cost[j])
    keep = cost[-1] - PLAN_SWITCH_MARGIN - PLAN_SWITCH_RATIO * cost[-1]
    if previous is not None and math.isfinite(cost[-1]) and best_cost > keep:
        return previous
    return best


class ImageController:
    """Aim the wrist from pixel errors and move the base to the best reachable pose for the hand axis."""

    def __init__(self, *, target_mm: float, tolerance_mm: float, hand_scale: float,
                 speed_deg_s: float, camera_yaw_deg: float, light_axis: str = "normal"):
        if light_axis not in LIGHT_AXES:
            raise ValueError(f"light_axis must be one of {LIGHT_AXES}")
        self.light_axis_mode = light_axis
        self.target_mm = target_mm
        self.tolerance_mm = tolerance_mm
        self.hand_scale = hand_scale
        self.speed = min(speed_deg_s, SPEED_LIMIT_DEG_S)
        self.camera_yaw_deg = camera_yaw_deg
        self.yaw = math.radians(camera_yaw_deg - 180.)
        self.angles = np.zeros(4)
        self.last_time = None
        self.distance_mm = None
        self.light_axis = None
        self.align_error_deg = None
        self.shrink_locked = False
        self.palm_cropped = False
        self.goal_q = None
        self.limits = np.asarray(JOINT_RANGE_DEG)
        self._reset()

    def _reset_axis(self):
        self._axis_world = None
        self._hand = None
        self._hand_frames = 0

    def _reset(self):
        self._reset_axis()
        self.goal_q = None
        self._moving = False
        self._aim_on = [False, False]
        self._reset_distance()
        self._seen_time = None
        self._work = None

    def _light_axis_world(self, det, fk, work, focal, width, height, dt):
        needs_hand = self.light_axis_mode == "normal"
        hand = (det.handedness or "").lower()
        if needs_hand and hand != self._hand:
            self._reset_axis()
            self._hand = hand
        self._hand_frames += 1
        axis_cam = light_axis_camera(det, self.light_axis_mode)
        if axis_cam is not None:
            axis_world = fk.R_world_cam @ axis_cam
        else:
            axis_world = light_axis_on_plane(det, self.light_axis_mode, fk, work,
                                             focal, width, height)
        if axis_world is None:
            return None
        if self._axis_world is None:
            self._axis_world = axis_world
        else:
            blend = 1. - math.exp(-dt / NORMAL_TAU_S)
            mixed = self._axis_world + blend * (axis_world - self._axis_world)
            self._axis_world = mixed / max(float(np.linalg.norm(mixed)), 1e-9)
        # A single flipped handedness label would send the base the wrong way.
        if needs_hand and self._hand_frames < HAND_CONFIRM_FRAMES:
            return None
        return self._axis_world

    def _reset_distance(self):
        self._size = None
        self._distance_time = None
        self._recent = []
        self._shrink_ref = None
        self._shrink_time = None

    def _filtered_distance(self, raw, now):
        if raw is None:
            if self._distance_time is not None and now - self._distance_time > DISTANCE_HOLD_S:
                self._reset_distance()
            return None if self._size is None else 1. / self._size
        self._distance_time = now
        self._recent = [(t, d) for t, d in self._recent if now - t <= SHRINK_WINDOW_S]
        nearest = min((d for _, d in self._recent), default=None)
        self._recent.append((now, raw))
        if nearest is not None and nearest < self.target_mm and raw * SHRINK_RATIO > nearest:
            self._shrink_ref, self._shrink_time = nearest, now
        if self._shrink_time is not None and (raw * SHRINK_RATIO <= self._shrink_ref
                                              or now - self._shrink_time > SHRINK_LOCK_S):
            self._shrink_ref = self._shrink_time = None
        size = 1. / raw
        if self._shrink_time is not None and self._size is not None:
            size = max(size, self._size)  # backing off is still allowed
        self._size = size if self._size is None else self._size + SIZE_EMA * (size - self._size)
        return 1. / self._size

    def _aim_rates(self, errors):
        rates = np.zeros(2)
        for k, e in enumerate(errors):
            if abs(e) > AIM_START:
                self._aim_on[k] = True
            elif abs(e) < AIM_STOP:
                self._aim_on[k] = False
            if self._aim_on[k]:
                rates[k] = AIM_GAIN_DEG_S * float(np.clip(e, -1., 1.))
        return rates

    def _advance(self, dt, aim_rates, work):
        base_rate = np.zeros(2)
        if self.goal_q is not None:
            gap = self.goal_q - self.angles[:2]
            if np.abs(gap).max() > MOVE_START_DEG:
                self._moving = True
            elif np.abs(gap).max() < MOVE_STOP_DEG:
                self._moving = False
            if self._moving:
                base_rate = np.clip(BASE_GAIN * gap, -BASE_RATE_DEG_S, BASE_RATE_DEG_S)

        step = self.speed * dt
        base = np.clip(base_rate * dt, -step, step)
        base = np.clip(base, self.limits[:2, 0] - self.angles[:2], self.limits[:2, 1] - self.angles[:2])
        # Re-aim the wrist at the work point for the base motion, scaled so the
        # wrist can keep up within its own speed limit.
        follow = np.zeros(2)
        if base.any():
            q = np.radians(self.angles)
            before = solve_wrist_aim(q[0], q[1], work)
            moved = np.radians(self.angles[:2] + base)
            after = solve_wrist_aim(moved[0], moved[1], work)
            follow = np.degrees([after.q3_rad - before.q3_rad, after.q4_rad - before.q4_rad])
            scale = min(1., step / max(float(np.abs(follow).max()), 1e-9))
            base, follow = base * scale, follow * scale
        wrist_step = np.clip(aim_rates * dt + follow, -step, step)
        self.angles = np.clip(self.angles + np.r_[base, wrist_step],
                              self.limits[:, 0], self.limits[:, 1])

    def step(self, target, det, width, height, now):
        dt = 0. if self.last_time is None else min(.1, max(0., now - self.last_time))
        self.last_time = now
        self.distance_mm = None
        self.light_axis = None
        self.align_error_deg = None
        self.shrink_locked = self.palm_cropped = False
        if target is None or not np.isfinite(target).all() or det is None:
            # Ride out a short dropout toward the last plan instead of stopping.
            if (self.goal_q is not None and self._seen_time is not None
                    and now - self._seen_time <= DROPOUT_HOLD_S):
                self._advance(dt, np.zeros(2), self._work)
                return True, self.angles.copy()
            self._reset()
            return False, self.angles.copy()
        self._seen_time = now

        focal = height / (2 * math.tan(math.radians(CAMERA_FOVY_DEG) / 2))
        self.distance_mm = self._filtered_distance(palm_distance_mm(det, focal, self.hand_scale), now)
        self.shrink_locked = self._shrink_time is not None
        self.palm_cropped = palm_points_in_view(det, width, height) < PALM_IN_VIEW_MIN
        x, y = target - np.array([width / 2, height / 2])
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        # At yaw 180 the camera is 20 mm to +Y of the LED.
        ex = (c*x - s*y + focal*20/self.target_mm) / (width / 2)
        ey = (s*x + c*y) / (height / 2)
        aim = self._aim_rates((ex, ey))

        fk = forward_kinematics(np.radians(self.angles), camera_yaw_deg=self.camera_yaw_deg)
        # Unknown depth puts the work point at the goal distance, so the plan holds it.
        depth = (self.distance_mm or self.target_mm) / 1000.
        if self.palm_cropped:
            depth = min(depth, self.target_mm / CROPPED_SIZE_GAIN / 1000.)
        work = fk.p_camera + fk.R_world_cam @ (np.array([x / focal, y / focal, 1.]) * depth)
        # The hand is nearly still in the world; smoothing there keeps estimate
        # noise from steering the plan as the camera moves.
        if self._work is not None:
            work = self._work + (1. - math.exp(-dt / WORK_TAU_S)) * (work - self._work)
        self._work = work

        axis_world = self._light_axis_world(det, fk, work, focal, width, height, dt)
        if self._axis_world is not None:
            self.light_axis = fk.R_world_cam.T @ self._axis_world
        goal = None if axis_world is None else lamp_goal_direction(axis_world)
        if goal is not None:
            view = fk.p_emitter - work
            cos = float(view @ goal) / max(float(np.linalg.norm(view)), 1e-9)
            self.align_error_deg = math.degrees(math.acos(max(-1., min(1., cos))))
        self.goal_q = plan_base_pose(self.angles, work, goal, self.target_mm / 1000.,
                                     self.tolerance_mm / 1000., self.limits, self.goal_q)
        self._advance(dt, aim, work)
        return True, self.angles.copy()
