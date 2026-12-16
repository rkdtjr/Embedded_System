"""Isolate EKF tracking from camera FPS, detection failures and servo motion.

Camera and LED have parallel axes and equal depth. Put a flat palm 45 mm
behind a workpiece on the LED axis, then move it 80 mm along camera x.
"""
import numpy as np

from shadowless_ai.backends.base import HandDetection
from shadowless_ai.hand_belief import HandWorldBelief, canonical_hand_m
from shadowless_ai.kinematics import PinholeCameraModel, forward_kinematics


def run(fps, distance_mm, speed_mm_s):
    # Raise the arm for a constant palm height of 65 mm. Counter-rotate
    # the wrist so the camera points straight down in both experiments.
    pitch = np.arcsin((65 + 45 + distance_mm - 260) / 230)
    fk = forward_kinematics([0, pitch, 0, -pitch], camera_yaw_deg=180)
    cam = PinholeCameraModel.from_fovy(640, 360)
    belief = HandWorldBelief(handedness_mode="right", coast_timeout_sec=0)
    origin = fk.p_emitter + fk.emitter_axis * ((distance_mm + 45) / 1000)
    path = []
    for i in range(-2*fps, int(np.ceil(fps*80/speed_mm_s))+fps+1):
        t = i/fps
        y = np.clip(speed_mm_s*t, 0., 80.)
        pos = origin + [0., y/1000, 0.]
        uv, z = cam.project_world(pos + canonical_hand_m(), fk)
        visible = (uv >= 0).all(1) & (uv < [640, 360]).all(1) & (z > 0)
        det = HandDetection(np.zeros(4), .99, uv, visible.astype(float))
        st = belief.update(det, t+2, fk, cam)
        path.append((t, y, (st.position_world[1]-origin[1])*1000, visible.sum(), st.valid))
    end = next(i for i, row in enumerate(path) if row[1] >= 80.)
    return np.round([path[end][2], path[-1][2], min(r[3] for r in path), path[-1][4]], 1)


if __name__ == "__main__":
    print("fps distance_mm speed_mm_s estimated_at_end_mm after_1s_mm min_visible valid")
    for fps in (12, 15, 30):
        for distance in (210, 250):
            for speed in (40, 100, 200, 400):
                print(fps, distance, speed, *run(fps, distance, speed))
