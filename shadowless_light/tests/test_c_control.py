import ctypes
import math
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.backends.hybrid_backend import HybridYOLOMediaPipeBackend
from shadowless_ai.observation import (
    CAMERA_FOVY_DEG,
    PALM_IN_VIEW_MIN,
    palm_distance_mm,
    palm_points_in_view,
    radial_thumb_axis_camera,
)
from shadowless_ai.run import parse_args
from shadowless_ai.socket_tx import ControlSocketSender
from shadowless_ai.tracker import HybridTargetTracker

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
        ("has_axis_cam", ctypes.c_bool),
        ("axis_cam", ctypes.c_double * 3),
    ]


class SlControllerConfig(ctypes.Structure):
    _fields_ = [
        ("target_mm", ctypes.c_double),
        ("tolerance_mm", ctypes.c_double),
        ("speed_deg_s", ctypes.c_double),
        ("camera_yaw_deg", ctypes.c_double),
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


def _palm_det(scale=1.0, centre=(320.0, 180.0)):
    pts = np.tile(np.asarray(centre, dtype=np.float32), (21, 1))
    offsets = {0: (0., 48.), 2: (34., -10.), 5: (24., -48.), 9: (0., -47.), 13: (-18., -45.), 17: (-36., -40.)}
    for i, (dx, dy) in offsets.items():
        pts[i] = np.asarray(centre) + np.array([dx, dy]) * scale
    return HandDetection(np.zeros(4), .95, pts, np.ones(21, dtype=np.float32))


def _to_obs(target, det, w=640, h=360, hand_scale=1.0):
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
    ac = radial_thumb_axis_camera(det)
    if ac is not None:
        obs.has_axis_cam = True
        for k in range(3):
            obs.axis_cam[k] = float(ac[k])
    return obs


class TestCControl(unittest.TestCase):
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

    def _fk(self, q_rad, yaw=0.0):
        out = SlKinematics()
        self.lib.sl_forward_kinematics((ctypes.c_double * 4)(*q_rad), yaw, ctypes.byref(out))
        return out

    def _new_ctrl(self, target_mm=336.0, speed=45.0, yaw=180.0):
        ctrl = SlController()
        cfg = SlControllerConfig(target_mm, 20.0, speed, yaw)
        self.lib.sl_controller_init(ctypes.byref(ctrl), ctypes.byref(cfg))
        return ctrl

    def _step(self, ctrl, target, det, t):
        obs = _to_obs(target, det)
        out = (ctypes.c_double * 4)()
        active = self.lib.sl_controller_step(ctypes.byref(ctrl), ctypes.byref(obs), t, out)
        return active, np.array(list(out))

    def test_kinematics_neutral_signs_and_wrist_aim(self):
        fk0 = self._fk([0, 0, 0, 0])
        np.testing.assert_allclose(list(fk0.p_head), [0.23, 0.0, 0.28], atol=1e-9)
        np.testing.assert_allclose(list(fk0.p_emitter), [0.23, -0.01, 0.26], atol=1e-9)
        np.testing.assert_allclose(list(fk0.p_camera), [0.23, 0.01, 0.26], atol=1e-9)
        np.testing.assert_allclose(list(fk0.emitter_axis), [0.0, 0.0, -1.0], atol=1e-9)

        self.assertGreater(self._fk([0.3, 0, 0, 0]).p_head[1], 0.05)
        self.assertGreater(self._fk([0, 0.3, 0, 0]).p_head[2], 0.33)
        self.assertGreater(self._fk([0, 0, 0.3, 0]).emitter_axis[1], 0.2)
        self.assertGreater(self._fk([0, 0, 0, 0.3]).emitter_axis[0], 0.2)
        np.testing.assert_allclose(list(self._fk([0, 0.4, 0, -0.4]).emitter_axis), [0, 0, -1], atol=1e-9)

        fk180 = self._fk([0, 0, 0, 0], yaw=180.0)
        R = np.array(list(fk180.R_world_cam)).reshape(3, 3)
        np.testing.assert_allclose(R[:, 0], [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(R[:, 1], [1, 0, 0], atol=1e-9)
        np.testing.assert_allclose(R[:, 2], [0, 0, -1], atol=1e-9)

        sol = SlWristAim()
        self.lib.sl_solve_wrist_aim(
            math.radians(20), math.radians(10), (ctypes.c_double * 3)(0.21, 0.05, 0.06), 3, ctypes.byref(sol)
        )
        self.assertTrue(sol.feasible)
        self.assertLess(math.degrees(sol.aim_error_rad), 0.1)

    def test_distance_ema_shrink_lock_cropped_and_dropout(self):
        ctrl = self._new_ctrl()
        c = np.array([320., 180.])
        self._step(ctrl, c, _palm_det(1.0), 0.0)
        d0 = ctrl.distance_mm
        self._step(ctrl, c, _palm_det(1.2), 0.1)
        expected = 1.0 / (1.0 / d0 + 0.3 * (1.2 / d0 - 1.0 / d0))
        self.assertAlmostEqual(ctrl.distance_mm, expected, places=4)

        # Sudden shrink locks distance so the lamp never lunges into a close finger.
        ctrl = self._new_ctrl()
        t = 0.0
        for _ in range(5):
            self._step(ctrl, c, _palm_det(1.6), t)
            t += 0.05
        near = ctrl.distance_mm
        self.assertLess(near, 336.0)
        for _ in range(5):
            self._step(ctrl, c, _palm_det(0.6), t)
            t += 0.05
            self.assertTrue(ctrl.shrink_locked)
            self.assertLessEqual(ctrl.distance_mm, near + 1e-6)
        self._step(ctrl, c, _palm_det(1.5), t)
        self.assertFalse(ctrl.shrink_locked)

        # Cropped palm backs off relative to an uncropped hand.
        steady, cropped = self._new_ctrl(), self._new_ctrl()
        for k in range(10):
            _, a = self._step(steady, c, _palm_det(1.0), k * 0.05)
            _, b = self._step(cropped, c, _palm_det(1.0, (645., 180.)), k * 0.05)
        self.assertTrue(cropped.palm_cropped)
        self.assertGreater(b[1], a[1])

        # Short dropout rides out; long dropout resets and holds angles.
        active, _ = self._step(steady, None, None, 0.6)
        self.assertTrue(active)
        active, hold = self._step(steady, None, None, 1.5)
        self.assertFalse(active)
        active, again = self._step(steady, None, None, 1.55)
        self.assertFalse(active)
        np.testing.assert_array_equal(again, hold)

    def test_lamp_moves_toward_radial_thumb_axis(self):
        size, focal = (640, 360), 180.0 / math.tan(math.radians(CAMERA_FOVY_DEG) / 2.0)
        local = np.zeros((21, 3), dtype=np.float64)
        # Palm up with thumb MCP aligned along radial (+X local -> +Y world) so goal is reachable.
        local[2] = [.040, -.090, 0.]
        local[5] = [.035, -.090, 0.]
        local[9] = [.000, -.095, 0.]
        local[13] = [-.018, -.092, 0.]
        local[17] = [-.035, -.090, 0.]
        work = np.array([.23, -.01, 0.])
        rot = cv2.Rodrigues(np.array([0., 0., math.pi / 2]))[0] @ np.diag([1., -1., -1.])
        ctrl = self._new_ctrl(target_mm=260.0, speed=30.0, yaw=180.0)
        for i in range(400):
            fk = self._fk(np.radians(list(ctrl.angles)), yaw=180.0)
            R_wc = np.array(list(fk.R_world_cam)).reshape(3, 3)
            p_cam = np.array(list(fk.p_camera))
            cam = (work + local @ rot.T - p_cam) @ R_wc
            px = focal * cam[:, :2] / cam[:, 2:] + np.array(size) / 2.0
            det = HandDetection(np.zeros(4), .9, px.astype(np.float32), np.ones(21, np.float32),
                                ((local @ rot.T) @ R_wc).astype(np.float32))
            _, q = self._step(ctrl, px[:9].mean(0), det, i * 0.05)
        self.assertGreater(q[0], 20.0)
        self.assertLess(ctrl.align_error_deg, 25.0)

    def test_radial_thumb_observation_and_two_stage_cli(self):
        pts = np.zeros((21, 3))
        pts[[17, 13, 9, 5]] = [[-.04, 0., 0.], [-.013, .01, 0.], [.013, .01, 0.], [.04, 0., 0.]]
        pts[2] = [-.04, .085, 0.]
        pts[4] = [.5, -.5, .5]
        det = HandDetection(np.zeros(4), .9, None, None, pts)
        np.testing.assert_allclose(radial_thumb_axis_camera(det), np.array([1., 1., 0.]) / math.sqrt(2.), atol=1e-9)
        flipped = pts.copy()
        flipped[:, 0] *= -1.
        np.testing.assert_allclose(radial_thumb_axis_camera(HandDetection(np.zeros(4), .9, None, None, flipped)),
                                   np.array([-1., 1., 0.]) / math.sqrt(2.), atol=1e-9)

        # Two-stage independent model selection (--detector + --pose)
        mp_args = parse_args(["--pose", "data/models/hand_landmarker.task"])
        self.assertIsNone(mp_args.detector)
        hyb_args = parse_args(["--detector", "yolo", "--pose", "data/models/hand_landmarks_detector.tflite"])
        self.assertEqual(hyb_args.detector, Path("yolo"))
        ts_args = parse_args(["--detector", "yolo", "--pose", "model.onnx", "--align", "--smooth-rotation"])
        self.assertTrue(ts_args.align and ts_args.smooth_rotation)
        with self.assertRaises(SystemExit):
            parse_args(["--pose", "model.onnx"])  # onnx requires --detector

    def test_observation_socket_protocol_and_hybrid_rotation_undo(self):
        with tempfile.TemporaryDirectory() as tmp:
            sock_path = os.path.join(tmp, "ctrl.sock")
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            srv.bind(sock_path)
            srv.settimeout(1.0)
            try:
                tx = ControlSocketSender(sock_path)
                tx.send_observation(
                    valid=True, target_xy=[320.5, 180.25], width=640, height=360,
                    raw_distance_mm=310.5, palm_cropped=False,
                    axis_cam=[0.5, -0.5, 0.70711], timestamp_ms=500,
                )
                msg = srv.recv(256).decode().strip()
                self.assertEqual(msg, "O,1,500,1,320.50,180.25,640,360,310.50,0,1,0.50000,-0.50000,0.70711")
                tx.close()
            finally:
                srv.close()

        # Hybrid backend rejects low presence and preserves metric landmarks through tracker
        wpts = np.zeros((21, 3), np.float32)
        wpts[5], wpts[9], wpts[17] = [.035, -.09, 0.], [0., -.095, 0.], [-.035, -.09, 0.]
        det = HandDetection(np.array([50, 50, 250, 250], np.float32), .98,
                            (wpts[:, :2] * 1400 + [300, 230]).astype(np.float32),
                            np.ones(21, np.float32), wpts, "right")
        out = HybridTargetTracker().update(np.zeros((360, 640, 3), np.uint8), [det], 0.0)
        np.testing.assert_allclose(out.detection.world_landmarks, wpts)

        model = object.__new__(HybridYOLOMediaPipeBackend)
        model._yolo = Mock()
        model._yolo.detect.return_value = [det]
        model._presence_threshold = .3
        model._inp_idx, model._kpts_idx, model._presence_idx, model._side_idx, model._metric_idx = range(5)
        inv = np.array([[0., -2., 400.], [2., 0., 0.]], dtype=np.float32)
        model._compute_crop_affine = Mock(return_value=(cv2.invertAffineTransform(inv), inv))
        model._interp = Mock()
        outputs = {1: np.full((21, 3), 112.), 2: np.array([.29]), 3: np.array([.95]), 4: wpts}
        model._interp.get_tensor.side_effect = lambda idx: outputs[idx].copy()
        frame = np.zeros((360, 640, 3), np.uint8)
        self.assertEqual(model.detect(frame), [])
        outputs[2][0] = .30
        res, = model.detect(frame)
        self.assertAlmostEqual(float(res.world_landmarks[9, 0]), 0.095, places=4)


if __name__ == "__main__":
    unittest.main()
