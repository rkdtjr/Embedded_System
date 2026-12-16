"""Run with PYTHONPATH=src python -m benchmarks.workpiece_audit > audit.csv.

Static poses, SI units. No camera or actuator I/O.
"""
import csv
import sys
from dataclasses import replace
from itertools import product

import numpy as np

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.hand_belief import HandWorldBelief, canonical_hand_m
from shadowless_ai.kinematics import PinholeCameraModel, forward_kinematics, rot_x, rot_z, solve_wrist_aim_batch
from shadowless_ai.pose_controller import PalmSidePoseController


def grid_check(obj, normal):
    # Independent feasibility check for a centered object, without controller costs.
    q1, q2 = np.meshgrid(np.arange(-90, 91, 2), np.arange(-30, 46, 1))
    _, _, ok, err, src, _ = solve_wrist_aim_batch(
        np.radians(q1.ravel()), np.radians(q2.ravel()), obj, iterations=3)
    delta = src - obj
    good = ok & (err < np.radians(1)) & (src[:, 2] >= .13)
    good &= (np.abs(np.linalg.norm(delta, axis=1) - .21) <= .02)
    return bool(np.any(good & ((delta @ normal) > 0)))


def measure(pos, rot, hand, mode):
    normal = rot[:, 2]
    radial = rot[:, 0] * (1 if hand == 'right' else -1)
    # Independent scene assumption: object centered in front of palm.
    obj = pos + 0.045 * normal
    ctrl = PalmSidePoseController()
    state = HandWorldBelief(handedness_mode=hand if mode == 'known' else 'auto')
    if mode == 'oracle':
        belief = replace(state.state(), valid=True, position_world=pos, palm_normal_world=normal,
                         radial_dir_world=radial, pos_std_m=.01, normal_std_rad=.1)
    else:
        fk = forward_kinematics(np.zeros(4), camera_yaw_deg=180)
        cam = PinholeCameraModel.from_fovy(640, 360)
        uv, z = cam.project_world(pos + canonical_hand_m(hand) @ rot.T, fk)
        visible = (z > 0) & (uv >= 0).all(axis=1) & (uv < [640, 360]).all(axis=1)
        det = HandDetection(np.zeros(4), .95, uv, visible.astype(float))
        for i in range(12):
            belief = state.update(det, i / 20, fk, cam)
        if not belief.valid:
            return dict(valid=False)
    # Settle at 30 deg/s, 20 Hz, no sensing changes during motion.
    q = np.zeros(4)
    for step in range(100):
        out = ctrl.compute(belief, q)
        if np.max(np.abs(out.q_target_rad - q)) < 1e-7:
            break
        q += np.clip(out.q_target_rad - q, -np.radians(1.5), np.radians(1.5))
    fk = forward_kinematics(q)
    source = fk.p_emitter
    v = source - obj
    # Segment from object to source must cross palm plane inside disk to count.
    dot = float(normal @ v)
    t = -.045 / dot if dot < 0 else -1.
    blocked = 0 < t < 1 and np.linalg.norm(obj + t*v - pos) <= .045
    proxy = obj + .035 * radial
    proxy_ray = source - proxy
    proxy_t = -.045 / dot if dot < 0 else -1.
    proxy_blocked = 0 < proxy_t < 1 and np.linalg.norm(proxy + proxy_t*proxy_ray - pos) <= .045

    def miss(point):
        r = point - source
        return round(1000*np.linalg.norm(r - max(0., r @ fk.emitter_axis)*fk.emitter_axis), 2)
    return dict(valid=True, selection=out.mode, steps=step+1, hand_ok=belief.handedness == hand if mode != 'oracle' else True,
                normal_dot=round(float(normal @ belief.palm_normal_world), 3),
                front=dot > 0, blocked=bool(blocked), proxy_blocked=bool(proxy_blocked), distance_mm=round(1000*np.linalg.norm(v), 1),
                proxy_distance_mm=round(1000*np.linalg.norm(source-out.work_target_world), 1),
                miss_mm=miss(obj), proxy_miss_mm=miss(obj+.035*radial),
                aim_deg=round(out.aim_error_deg, 2), feasible=out.feasible)


def main():
    writer = None
    for mode, tilt, yaw, hand, y in product(('oracle', 'known', 'auto'), (0, 45, 90, 135, 180),
                                           range(0, 360, 90), ('right', 'left'), (-45, 0, 45)):
        # Fingers point upward for edge-on palms. The wrist stays above the desk.
        rot = rot_z(np.radians(yaw)) @ rot_x(np.radians(tilt))
        row = dict(mode=mode, tilt=tilt, yaw=yaw, hand=hand, y_mm=y)
        if mode == "oracle":
            obj = np.array([.22, y/1000, .075]) + .045 * rot[:, 2]
            row["grid_front_dist"] = grid_check(obj, rot[:, 2])
        row.update(measure(np.array([.22, y/1000, .075]), rot, hand, mode))
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)


if __name__ == '__main__':
    main()
