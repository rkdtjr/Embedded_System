import math
import os
import socket
import tempfile
import unittest

import numpy as np

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.hand_belief import (
    HandWorldBelief,
    canonical_hand_m,
    estimate_depth_from_bones,
    evaluate_hand_rules,
)
from shadowless_ai.kinematics import (
    JOINT_LIMITS_RAD,
    PinholeCameraModel,
    ServoStateModel,
    forward_kinematics,
    rot_x,
    rot_y_neg,
    rot_z,
    solve_wrist_aim,
    solve_wrist_aim_batch,
)
from shadowless_ai.pose_controller import (
    PalmSidePoseController,
    PoseControllerConfig,
    WorldControlPipeline,
)
from shadowless_ai.socket_tx import ControlSocketSender


def _synthetic_detection(
    p_world: np.ndarray,
    R_world_hand: np.ndarray,
    fk,
    cam: PinholeCameraModel,
    *,
    handedness: str = "right",
    visible_indices: set[int] | None = None,
    noise_px: float = 0.0,
    rng: np.random.Generator | None = None,
) -> HandDetection:
    pts_local = canonical_hand_m(handedness)
    pts_world = p_world[None, :] + pts_local @ R_world_hand.T
    uv, z = cam.project_world(pts_world, fk)
    if noise_px > 0.0 and rng is not None:
        uv = uv + rng.normal(0.0, noise_px, size=uv.shape)
    conf = np.full(21, 0.92, dtype=np.float32)
    if visible_indices is not None:
        for i in range(21):
            if i not in visible_indices:
                conf[i] = 0.0
    vis_uv = uv[conf > 0.5]
    if len(vis_uv) == 0:
        bbox = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float32)
    else:
        bbox = np.array(
            [vis_uv[:, 0].min(), vis_uv[:, 1].min(), vis_uv[:, 0].max(), vis_uv[:, 1].max()],
            dtype=np.float32,
        )
    return HandDetection(
        bbox_xyxy=bbox,
        score=0.95,
        landmarks_px=uv.astype(np.float32),
        landmarks_conf=conf,
        source_tag="synthetic",
    )


class TestKinematics(unittest.TestCase):
    def test_neutral_and_signs_match_mujoco_v7(self):
        fk0 = forward_kinematics(np.zeros(4))
        np.testing.assert_allclose(fk0.p_head, [0.23, 0.0, 0.28], atol=1e-9)
        np.testing.assert_allclose(fk0.p_emitter, [0.23, -0.01, 0.26], atol=1e-9)
        np.testing.assert_allclose(fk0.p_camera, [0.23, 0.01, 0.26], atol=1e-9)
        np.testing.assert_allclose(fk0.emitter_axis, [0.0, 0.0, -1.0], atol=1e-9)

        # J1 + rotates +X toward +Y
        self.assertGreater(forward_kinematics([0.3, 0.0, 0.0, 0.0]).p_head[1], 0.05)
        # J2 + raises the arm (+Z)
        self.assertGreater(forward_kinematics([0.0, 0.3, 0.0, 0.0]).p_head[2], 0.28 + 0.05)
        # J3 + tilts emitter toward +Y (roll)
        self.assertGreater(forward_kinematics([0.0, 0.0, 0.3, 0.0]).emitter_axis[1], 0.2)
        # J4 + tilts emitter toward +X (pitch)
        self.assertGreater(forward_kinematics([0.0, 0.0, 0.0, 0.3]).emitter_axis[0], 0.2)
        # J4 = -J2 keeps emitter vertically down
        np.testing.assert_allclose(
            forward_kinematics([0.0, 0.4, 0.0, -0.4]).emitter_axis,
            [0.0, 0.0, -1.0],
            atol=1e-9,
        )
        # Camera FPC facing outward (+X) => camera_yaw_deg=180: +u = +Y, +v = +X
        fk180 = forward_kinematics(np.zeros(4), camera_yaw_deg=180.0)
        np.testing.assert_allclose(fk180.R_world_cam[:, 0], [0.0, 1.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(fk180.R_world_cam[:, 1], [1.0, 0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(fk180.R_world_cam[:, 2], [0.0, 0.0, -1.0], atol=1e-9)

    def test_wrist_aim_scalar_and_batch_agree(self):
        target = np.array([0.21, 0.05, 0.06])
        q1s = np.radians([-20.0, 0.0, 25.0])
        q2s = np.radians([-10.0, 5.0, 20.0])
        q3b, q4b, feas_b, err_b, emit_b, _ = solve_wrist_aim_batch(q1s, q2s, target, iterations=3)
        for i in range(len(q1s)):
            sol = solve_wrist_aim(float(q1s[i]), float(q2s[i]), target, iterations=3)
            self.assertEqual(bool(feas_b[i]), sol.feasible)
            self.assertAlmostEqual(float(q3b[i]), sol.q3_rad, places=6)
            self.assertAlmostEqual(float(q4b[i]), sol.q4_rad, places=6)
            self.assertLess(math.degrees(sol.aim_error_rad), 0.1)
            np.testing.assert_allclose(emit_b[i], sol.p_emitter, atol=1e-6)

    def test_servo_state_model_rate_limit_and_interpolation(self):
        servo = ServoStateModel(speed_limit_deg_s=45.0)
        servo.reset(0.0)
        q_goal = np.radians([45.0, 0.0, 0.0, 0.0])
        servo.step(0.5, q_goal)
        self.assertAlmostEqual(math.degrees(servo.q_est[0]), 22.5, places=3)
        servo.step(1.0, q_goal)
        self.assertAlmostEqual(math.degrees(servo.q_est[0]), 45.0, places=3)
        q_mid = servo.query(0.25)
        self.assertAlmostEqual(math.degrees(q_mid[0]), 11.25, places=3)


class TestHandRulesAndBelief(unittest.TestCase):
    def setUp(self):
        self.cam = PinholeCameraModel.from_fovy(640, 480)
        self.fk0 = forward_kinematics(np.zeros(4))

    def test_rule_based_handedness_right_vs_left(self):
        p_hand = np.array([0.22, 0.0, 0.06])
        # Dorsum facing up (+Z), palm facing desk (-Z), fingers pointing -X (det=+1)
        R_dorsum_up = np.array(
            [
                [0.0, -1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
        det_r = _synthetic_detection(p_hand, R_dorsum_up, self.fk0, self.cam, handedness="right")
        rules_r = evaluate_hand_rules(det_r.landmarks_px, np.ones(21, dtype=bool))
        self.assertTrue(rules_r.anatomy_valid)
        self.assertTrue(rules_r.index_longer_than_pinky)
        self.assertTrue(rules_r.thumb_separated)
        self.assertTrue(rules_r.thumb_on_index_side)
        self.assertGreater(rules_r.handedness_vote, 0.5)

        det_l = _synthetic_detection(p_hand, R_dorsum_up, self.fk0, self.cam, handedness="left")
        rules_l = evaluate_hand_rules(det_l.landmarks_px, np.ones(21, dtype=bool))
        self.assertTrue(rules_l.anatomy_valid)
        self.assertTrue(rules_l.index_longer_than_pinky)
        self.assertLess(rules_l.handedness_vote, -0.5)

        # Reject swapped anatomy where thumb sits on the pinky side
        bad_pts = det_r.landmarks_px.copy()
        bad_pts[4] = bad_pts[20] + np.array([10.0, 0.0], dtype=np.float32)
        rules_bad = evaluate_hand_rules(bad_pts, np.ones(21, dtype=bool))
        self.assertFalse(rules_bad.anatomy_valid)

    def test_belief_full_hand_and_partial_joints(self):
        p_true = np.array([0.22, 0.02, 0.07])
        # Right hand tilted so palm faces (+Y, +Z) — upper-left side
        R_true = rot_z(math.radians(90.0)) @ rot_x(math.radians(50.0))
        R_true = np.column_stack([R_true[:, 0], R_true[:, 1], R_true[:, 2]])
        n_true = R_true[:, 2]

        belief = HandWorldBelief(handedness_mode="right")
        rng = np.random.default_rng(7)
        for k in range(15):
            det = _synthetic_detection(
                p_true, R_true, self.fk0, self.cam, handedness="right", noise_px=1.0, rng=rng
            )
            st = belief.update(det, k * 0.03, self.fk0, self.cam)

        self.assertTrue(st.valid)
        self.assertTrue(st.pnp_used)
        self.assertLess(float(np.linalg.norm(st.position_world - p_true)), 0.015)
        ang_err = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(st.palm_normal_world, n_true))))))
        self.assertLess(ang_err, 12.0)

        # Partial joints only (wrist + palm completely occluded, only index & middle fingers visible)
        finger_only = {5, 6, 7, 8, 9, 10, 11, 12}
        det_partial = _synthetic_detection(
            p_true, R_true, self.fk0, self.cam, handedness="right", visible_indices=finger_only
        )
        vis_mask = det_partial.landmarks_conf >= 0.35
        R_cam_hand_true = self.fk0.R_world_cam.T @ R_true
        z_est, _, n_bones = estimate_depth_from_bones(
            det_partial.landmarks_px,
            vis_mask,
            det_partial.landmarks_conf,
            self.cam,
            handedness="right",
            R_cam_hand=R_cam_hand_true,
        )
        self.assertIsNotNone(z_est)
        self.assertGreaterEqual(n_bones, 6)
        self.assertAlmostEqual(z_est, float(self.fk0.p_camera[2] - p_true[2]), delta=0.03)

        st_partial = belief.update(det_partial, 15 * 0.03, self.fk0, self.cam)
        self.assertTrue(st_partial.valid)
        self.assertLess(float(np.linalg.norm(st_partial.position_world - p_true)), 0.025)

        # Fresh belief initialized purely from partial joints (no prior)
        cold_belief = HandWorldBelief(handedness_mode="right")
        st_cold = cold_belief.update(det_partial, 0.0, self.fk0, self.cam)
        self.assertTrue(st_cold.valid)
        self.assertGreater(st_cold.depth_bones_used, 0)
        self.assertLess(float(np.linalg.norm(st_cold.position_world - p_true)), 0.06)


class TestPalmSidePoseController(unittest.TestCase):
    def _dummy_belief(self, pos, normal, *, normal_std=0.1, valid=True):
        n = np.asarray(normal, dtype=np.float64)
        n = n / np.linalg.norm(n)
        from shadowless_ai.hand_belief import HandBeliefState

        return HandBeliefState(
            valid=valid,
            existence=1.0 if valid else 0.0,
            handedness="right",
            position_world=np.asarray(pos, dtype=np.float64),
            velocity_world=np.zeros(3),
            palm_normal_world=n,
            radial_dir_world=np.array([0.0, 1.0, 0.0]),
            pos_std_m=0.01,
            normal_std_rad=normal_std,
            visible_joints=21,
            depth_bones_used=10,
            pnp_used=True,
            rules=None,
        )

    def test_illuminates_palm_side_and_keeps_distance(self):
        ctrl = PalmSidePoseController(PoseControllerConfig(target_distance_m=0.21))
        p_hand = np.array([0.21, 0.0, 0.07])

        out_left = ctrl.compute(self._dummy_belief(p_hand, [0.0, 0.8, 0.6]), np.zeros(4))
        self.assertTrue(out_left.active)
        self.assertTrue(out_left.feasible)
        self.assertGreater(out_left.q_target_rad[0], math.radians(10.0))
        self.assertAlmostEqual(out_left.emitter_distance_m, 0.21, delta=0.04)
        self.assertLess(out_left.aim_error_deg, 1.0)
        self.assertTrue(np.all(out_left.q_target_rad >= JOINT_LIMITS_RAD[:, 0] - 1e-6))
        self.assertTrue(np.all(out_left.q_target_rad <= JOINT_LIMITS_RAD[:, 1] + 1e-6))

        ctrl.reset()
        out_right = ctrl.compute(self._dummy_belief(p_hand, [0.0, -0.8, 0.6]), np.zeros(4))
        self.assertLess(out_right.q_target_rad[0], math.radians(-10.0))
        self.assertLess(out_right.aim_error_deg, 1.0)

    def test_horizontal_and_flat_palm_do_not_strain_or_oscillate(self):
        ctrl_l = PalmSidePoseController(PoseControllerConfig(preferred_side="left", min_elevation_deg=42.0))
        # Purely horizontal palm normal: elevation stays comfortably >= 42 deg
        u_horiz = ctrl_l.desired_light_dir(self._dummy_belief([0.22, 0.0, 0.07], [0.0, 1.0, 0.0]))
        self.assertGreaterEqual(math.degrees(math.asin(u_horiz[2])), 41.9)
        self.assertGreater(u_horiz[1], 0.5)

        # Flat palm facing straight down: consistently picks single preferred side
        u_flat_l = ctrl_l.desired_light_dir(self._dummy_belief([0.22, 0.0, 0.07], [0.0, 0.0, -1.0]))
        self.assertGreater(u_flat_l[1], 0.5)
        self.assertGreaterEqual(math.degrees(math.asin(u_flat_l[2])), 41.9)

        ctrl_r = PalmSidePoseController(PoseControllerConfig(preferred_side="right", min_elevation_deg=42.0))
        b_flat_r = self._dummy_belief([0.22, 0.0, 0.07], [0.0, 0.0, -1.0])
        # When radial dir points -Y (right), flat palm shines from -Y side
        from dataclasses import replace
        b_flat_r = replace(b_flat_r, radial_dir_world=np.array([0.0, -1.0, 0.0]))
        u_flat_r = ctrl_r.desired_light_dir(b_flat_r)
        self.assertLess(u_flat_r[1], -0.5)

        # Default workpiece is centered. A tool-specific radial offset is opt-in.
        p_work = ctrl_l.workpiece_point(self._dummy_belief([0.22, 0.0, 0.05], [0.0, 0.8, -0.6]))
        self.assertAlmostEqual(p_work[1], .036)
        offset_ctrl = PalmSidePoseController(PoseControllerConfig(work_offset_radial_m=.035))
        biased = offset_ctrl.workpiece_point(self._dummy_belief([.22, 0., .05], [0., .8, -.6]))
        self.assertAlmostEqual(biased[1], .071)
        self.assertGreaterEqual(p_work[2], 0.015)

        # Left-hand radial_dir_world points to thumb side (-R[:, 0])
        left_belief = HandWorldBelief(handedness_mode="left")
        st_left = left_belief.state()
        self.assertGreater(st_left.radial_dir_world[1], 0.9)

    def test_closed_loop_pipeline_converges_and_handles_dropout(self):
        pipe = WorldControlPipeline(
            handedness_mode="right",
            controller_config=PoseControllerConfig(target_distance_m=0.21, preferred_side="left"),
        )
        pipe.reset(0.0)
        cam = PinholeCameraModel.from_fovy(640, 480)
        p_true = np.array([0.21, 0.0, 0.07])
        # Hand tilted so palm faces +Y/+Z
        R_true = rot_x(math.radians(-50.0))  # +Z rotated toward +Y: [0, sin(50), cos(50)]
        self.assertGreater(R_true[1, 2], 0.7)

        dt = 0.02
        last_step = None
        for k in range(1, 60):
            t = k * dt
            fk = forward_kinematics(pipe.servo.q_est)
            vis = {5, 6, 7, 8, 9, 10, 11, 12} if 25 <= k < 35 else None
            det = _synthetic_detection(p_true, R_true, fk, cam, handedness="right", visible_indices=vis)
            last_step = pipe.step(det, frame_width=640, frame_height=480, t_capture_sec=t - 0.01, t_now_sec=t)

        assert last_step is not None
        self.assertTrue(last_step.control.active)
        self.assertGreater(last_step.control.emitter_pos_world[1], 0.05)
        self.assertAlmostEqual(last_step.control.emitter_distance_m, 0.21, delta=0.04)
        self.assertLess(last_step.control.aim_error_deg, 2.0)

        # Dropout beyond coast timeout transitions cleanly to HOLD (active=False)
        for k in range(60, 100):
            t = k * dt
            last_step = pipe.step(None, frame_width=640, frame_height=480, t_capture_sec=t, t_now_sec=t)
        self.assertFalse(last_step.control.active)

    def test_stationary_noisy_hand_stays_calm(self):
        pipe = WorldControlPipeline(
            handedness_mode="right",
            camera_yaw_deg=180.0,
            controller_config=PoseControllerConfig(target_distance_m=0.21, preferred_side="left"),
        )
        pipe.reset(0.0)
        cam = PinholeCameraModel.from_fovy(640, 480, camera_yaw_deg=180.0)
        p_true = np.array([0.22, 0.0, 0.07])
        R_true = rot_x(math.radians(-45.0))
        rng = np.random.default_rng(42)
        dt = 0.03
        history = []
        for k in range(1, 90):
            t = k * dt
            fk = forward_kinematics(pipe.servo.q_est, camera_yaw_deg=180.0)
            det = _synthetic_detection(
                p_true, R_true, fk, cam, handedness="right", noise_px=4.0, rng=rng
            )
            st = pipe.step(det, frame_width=640, frame_height=480, t_capture_sec=t, t_now_sec=t)
            if k >= 45:
                history.append(st.control.q_target_deg)
        arr = np.asarray(history)
        # After settling, 4-axis targets should not swing wildly under 4px keypoint jitter
        self.assertLess(float(np.max(np.std(arr, axis=0))), 3.5)


class TestSocketProtocol(unittest.TestCase):
    def test_send_joints_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            sock_path = os.path.join(tmp, "ctrl.sock")
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            srv.bind(sock_path)
            srv.settimeout(1.0)
            try:
                tx = ControlSocketSender(sock_path)
                tx.send_joints(True, [15.5, -10.25, 22.0, -5.75], 1234)
                tx.close()
                payload = srv.recv(256).decode().strip()
                self.assertEqual(payload, "J,1,1234,1,15.50,-10.25,22.00,-5.75")
            finally:
                srv.close()


if __name__ == "__main__":
    unittest.main()
