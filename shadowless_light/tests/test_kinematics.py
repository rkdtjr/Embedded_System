import math
import os
import socket
import tempfile
import unittest

import numpy as np

from shadowless_ai.kinematics import (
    ServoStateModel,
    forward_kinematics,
    solve_wrist_aim,
    solve_wrist_aim_batch,
)
from shadowless_ai.socket_tx import ControlSocketSender


class TestKinematics(unittest.TestCase):
    def test_neutral_and_signs_match_mujoco_v7(self):
        fk0 = forward_kinematics(np.zeros(4))
        np.testing.assert_allclose(fk0.p_head, [0.23, 0.0, 0.28], atol=1e-9)
        np.testing.assert_allclose(fk0.p_emitter, [0.23, -0.01, 0.26], atol=1e-9)
        np.testing.assert_allclose(fk0.p_camera, [0.23, 0.01, 0.26], atol=1e-9)
        np.testing.assert_allclose(fk0.emitter_axis, [0.0, 0.0, -1.0], atol=1e-9)

        self.assertGreater(forward_kinematics([0.3, 0.0, 0.0, 0.0]).p_head[1], 0.05)
        self.assertGreater(forward_kinematics([0.0, 0.3, 0.0, 0.0]).p_head[2], 0.28 + 0.05)
        self.assertGreater(forward_kinematics([0.0, 0.0, 0.3, 0.0]).emitter_axis[1], 0.2)
        self.assertGreater(forward_kinematics([0.0, 0.0, 0.0, 0.3]).emitter_axis[0], 0.2)
        np.testing.assert_allclose(
            forward_kinematics([0.0, 0.4, 0.0, -0.4]).emitter_axis,
            [0.0, 0.0, -1.0],
            atol=1e-9,
        )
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
