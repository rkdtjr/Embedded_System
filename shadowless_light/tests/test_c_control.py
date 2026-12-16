import ctypes
import math
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import unittest

import cv2
import numpy as np

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.hardware_constants import CAMERA_FOVY_DEG
from shadowless_ai.image_control import (
    PALM_IN_VIEW_MIN,
    ImageController,
    extract_plane_uv,
    light_axis_camera,
    palm_distance_mm,
    palm_points_in_view,
)
from shadowless_ai.kinematics import forward_kinematics, solve_wrist_aim
from shadowless_ai.socket_tx import ControlSocketSender

ROOT = Path(__file__).resolve().parent.parent


class SlKinematics(ctypes.Structure):
    _fields_ = [
        ("q_rad", ctypes.c_double * 4),
        ("p_shoulder", ctypes.c_double * 3),
        ("p_head", ctypes.c_double * 3),
        ("R_arm", ctypes.c_double * 9),
        ("R_head", ctypes.c_double * 9),
        ("p_emitter", ctypes.c_double * 3),
        ("emitter_axis", ctypes.c_double * 3),
        ("p_camera", ctypes.c_double * 3),
        ("R_world_cam", ctypes.c_double * 9),
    ]


class SlWristAim(ctypes.Structure):
    _fields_ = [
        ("q3_rad", ctypes.c_double),
        ("q4_rad", ctypes.c_double),
        ("feasible", ctypes.c_bool),
        ("aim_error_rad", ctypes.c_double),
        ("p_emitter", ctypes.c_double * 3),
        ("emitter_axis", ctypes.c_double * 3),
    ]


class SlObservation(ctypes.Structure):
    _fields_ = [
        ("valid", ctypes.c_bool),
        ("target_x", ctypes.c_double),
        ("target_y", ctypes.c_double),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("has_distance", ctypes.c_bool),
        ("raw_distance_mm", ctypes.c_double),
        ("palm_cropped", ctypes.c_bool),
        ("hand", ctypes.c_int),
        ("axis_type", ctypes.c_int),
        ("axis_cam", ctypes.c_double * 3),
        ("plane_uv", (ctypes.c_double * 2) * 5),
    ]


class SlControllerConfig(ctypes.Structure):
    _fields_ = [
        ("target_mm", ctypes.c_double),
        ("tolerance_mm", ctypes.c_double),
        ("speed_deg_s", ctypes.c_double),
        ("camera_yaw_deg", ctypes.c_double),
        ("light_axis_mode", ctypes.c_int),
    ]


class SlTimedDist(ctypes.Structure):
    _fields_ = [("t", ctypes.c_double), ("d", ctypes.c_double)]


class SlController(ctypes.Structure):
    _fields_ = [
        ("cfg", SlControllerConfig),
        ("yaw_rad", ctypes.c_double),
        ("limits_lo", ctypes.c_double * 4),
        ("limits_hi", ctypes.c_double * 4),
        ("angles", ctypes.c_double * 4),
        ("has_last_time", ctypes.c_bool),
        ("last_time", ctypes.c_double),
        ("has_distance_mm", ctypes.c_bool),
        ("distance_mm", ctypes.c_double),
        ("has_light_axis", ctypes.c_bool),
        ("light_axis", ctypes.c_double * 3),
        ("has_align_error", ctypes.c_bool),
        ("align_error_deg", ctypes.c_double),
        ("shrink_locked", ctypes.c_bool),
        ("palm_cropped", ctypes.c_bool),
        ("has_goal_q", ctypes.c_bool),
        ("goal_q", ctypes.c_double * 2),
        ("moving", ctypes.c_bool),
        ("aim_on", ctypes.c_bool * 2),
        ("has_axis_world", ctypes.c_bool),
        ("axis_world", ctypes.c_double * 3),
        ("hand", ctypes.c_int),
        ("hand_frames", ctypes.c_int),
        ("has_size", ctypes.c_bool),
        ("inv_dist", ctypes.c_double),
        ("has_distance_time", ctypes.c_bool),
        ("distance_time", ctypes.c_double),
        ("recent", SlTimedDist * 128),
        ("recent_count", ctypes.c_int),
        ("has_shrink_lock", ctypes.c_bool),
        ("shrink_ref", ctypes.c_double),
        ("shrink_time", ctypes.c_double),
        ("has_seen_time", ctypes.c_bool),
        ("seen_time", ctypes.c_double),
        ("has_work", ctypes.c_bool),
        ("work", ctypes.c_double * 3),
    ]


AXIS_MODE = {"normal": 0, "radial": 1, "ulnar": 2, "radial-thumb": 3}


def _to_obs(target, det, w, h, axis_mode, hand_scale=1.0):
    obs = SlObservation()
    if target is None or det is None:
        obs.valid = False
        return obs
    focal = h / (2.0 * math.tan(math.radians(CAMERA_FOVY_DEG) / 2.0))
    obs.valid = True
    obs.target_x = float(target[0])
    obs.target_y = float(target[1])
    obs.width = w
    obs.height = h
    dist = palm_distance_mm(det, focal, hand_scale)
    obs.has_distance = dist is not None
    obs.raw_distance_mm = float(dist) if dist is not None else 0.0
    obs.palm_cropped = palm_points_in_view(det, w, h) < PALM_IN_VIEW_MIN
    hand = (det.handedness or "").lower()
    obs.hand = 1 if hand == "right" else (2 if hand == "left" else 0)
    ac = light_axis_camera(det, axis_mode)
    if ac is not None:
        obs.axis_type = 1
        for k in range(3):
            obs.axis_cam[k] = float(ac[k])
    else:
        puv = extract_plane_uv(det, axis_mode)
        if puv is not None:
            obs.axis_type = 2
            for j in range(5):
                obs.plane_uv[j][0] = float(puv[j, 0])
                obs.plane_uv[j][1] = float(puv[j, 1])
        else:
            obs.axis_type = 0
    return obs


def _palm_det(scale=1.0, centre=(320.0, 180.0), metric=True, handedness="right"):
    pts = np.tile(np.asarray(centre, dtype=np.float32), (21, 1))
    offsets = {0: (0., 48.), 2: (34., -10.), 5: (24., -48.), 9: (0., -47.), 13: (-18., -45.), 17: (-36., -40.)}
    for i, (dx, dy) in offsets.items():
        pts[i] = np.asarray(centre) + np.array([dx, dy]) * scale
    world = None
    if metric:
        world = np.zeros((21, 3), dtype=np.float32)
        world[2] = [.045, -.030, -.010]
        world[5] = [.035, -.090, .005]
        world[9] = [.000, -.095, .000]
        world[13] = [-.018, -.092, .002]
        world[17] = [-.035, -.085, .010]
    return HandDetection(np.zeros(4), .95, pts, np.ones(21, dtype=np.float32), world, handedness)


class TestCControlParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        so_path = Path(cls._tmp.name) / "libshadowless_control.so"
        subprocess.run(
            ["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
             str(ROOT / "shadowless_control.c"), "-o", str(so_path), "-lm"],
            check=True,
        )
        cls.lib = ctypes.CDLL(str(so_path))
        cls.lib.sl_forward_kinematics.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(SlKinematics)
        ]
        cls.lib.sl_solve_wrist_aim.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double),
            ctypes.c_int, ctypes.POINTER(SlWristAim)
        ]
        cls.lib.sl_controller_init.argtypes = [
            ctypes.POINTER(SlController), ctypes.POINTER(SlControllerConfig)
        ]
        cls.lib.sl_controller_step.argtypes = [
            ctypes.POINTER(SlController), ctypes.POINTER(SlObservation),
            ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        cls.lib.sl_controller_step.restype = ctypes.c_bool

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_forward_kinematics_and_wrist_aim_parity(self):
        for yaw in (0.0, 180.0, -90.0):
            for q_deg in ([0, 0, 0, 0], [25, -12, 18, -22], [-45, 30, -35, 40]):
                q_rad = np.radians(q_deg)
                py_fk = forward_kinematics(q_rad, camera_yaw_deg=yaw)
                c_fk = SlKinematics()
                self.lib.sl_forward_kinematics((ctypes.c_double * 4)(*q_rad), yaw, ctypes.byref(c_fk))
                np.testing.assert_allclose(list(c_fk.p_head), py_fk.p_head, atol=1e-12)
                np.testing.assert_allclose(list(c_fk.p_emitter), py_fk.p_emitter, atol=1e-12)
                np.testing.assert_allclose(list(c_fk.p_camera), py_fk.p_camera, atol=1e-12)
                np.testing.assert_allclose(list(c_fk.emitter_axis), py_fk.emitter_axis, atol=1e-12)
                np.testing.assert_allclose(np.array(list(c_fk.R_world_cam)).reshape(3, 3), py_fk.R_world_cam, atol=1e-12)

        target = np.array([0.21, 0.06, 0.05])
        for q1_deg, q2_deg in ((-20, -10), (0, 5), (30, 20), (85, 40)):
            py_sol = solve_wrist_aim(math.radians(q1_deg), math.radians(q2_deg), target, iterations=3)
            c_sol = SlWristAim()
            self.lib.sl_solve_wrist_aim(
                math.radians(q1_deg), math.radians(q2_deg),
                (ctypes.c_double * 3)(*target), 3, ctypes.byref(c_sol)
            )
            self.assertEqual(c_sol.feasible, py_sol.feasible)
            self.assertAlmostEqual(c_sol.q3_rad, py_sol.q3_rad, places=12)
            self.assertAlmostEqual(c_sol.q4_rad, py_sol.q4_rad, places=12)
            self.assertAlmostEqual(c_sol.aim_error_rad, py_sol.aim_error_rad, places=10)
            np.testing.assert_allclose(list(c_sol.p_emitter), py_sol.p_emitter, atol=1e-12)

    def test_controller_step_exact_parity_across_modes_and_guards(self):
        for axis_mode, metric in (("radial-thumb", True), ("normal", True), ("radial-thumb", False), ("ulnar", False)):
            py_ctrl = ImageController(
                target_mm=336.0, tolerance_mm=20.0, hand_scale=1.0,
                speed_deg_s=45.0, camera_yaw_deg=180.0, light_axis=axis_mode,
            )
            c_ctrl = SlController()
            cfg = SlControllerConfig(336.0, 20.0, 45.0, 180.0, AXIS_MODE[axis_mode])
            self.lib.sl_controller_init(ctypes.byref(c_ctrl), ctypes.byref(cfg))
            out_q = (ctypes.c_double * 4)()

            # Sequence: normal tracking -> close -> shrink-lock -> cropped -> short dropout -> full reset -> resume
            steps = [
                (0.00, np.array([340., 190.]), _palm_det(1.0, (340., 190.), metric)),
                (0.05, np.array([350., 185.]), _palm_det(1.2, (350., 185.), metric)),
                (0.10, np.array([355., 180.]), _palm_det(1.6, (355., 180.), metric)),
                (0.15, np.array([355., 180.]), _palm_det(1.6, (355., 180.), metric)),
                (0.20, np.array([355., 180.]), _palm_det(0.6, (355., 180.), metric)),  # triggers shrink-lock
                (0.25, np.array([640., 180.]), _palm_det(1.1, (645., 180.), metric)),  # triggers palm_cropped
                (0.35, None, None),  # short dropout ride-out
                (1.00, None, None),  # full reset
                (1.05, np.array([300., 170.]), _palm_det(1.0, (300., 170.), metric)),
            ]
            for t, target, det in steps:
                py_active, py_q = py_ctrl.step(target, det, 640, 360, t)
                obs = _to_obs(target, det, 640, 360, axis_mode)
                c_active = self.lib.sl_controller_step(ctypes.byref(c_ctrl), ctypes.byref(obs), t, out_q)
                self.assertEqual(c_active, py_active, f"mode={axis_mode} metric={metric} t={t}")
                self.assertEqual(c_ctrl.shrink_locked, py_ctrl.shrink_locked)
                self.assertEqual(c_ctrl.palm_cropped, py_ctrl.palm_cropped)
                np.testing.assert_allclose(list(out_q), py_q, atol=1e-6, err_msg=f"mode={axis_mode} metric={metric} t={t}")

    def test_observation_socket_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            sock_path = os.path.join(tmp, "ctrl.sock")
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            srv.bind(sock_path)
            srv.settimeout(1.0)
            try:
                tx = ControlSocketSender(sock_path)
                tx.send_observation(
                    valid=True, target_xy=[320.5, 180.25], width=640, height=360,
                    raw_distance_mm=310.5, palm_cropped=False, handedness="right",
                    axis_cam=[0.5, -0.5, 0.70711], plane_uv=None, timestamp_ms=500,
                )
                msg = srv.recv(512).decode().strip()
                self.assertEqual(msg, "O,1,500,1,320.50,180.25,640,360,310.50,0,1,1,0.50000,-0.50000,0.70711")
                tx.close()
            finally:
                srv.close()


if __name__ == "__main__":
    unittest.main()
