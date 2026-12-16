"""Moving-target simulation. Evaluate the slew-limited pose before each command."""
from collections import Counter
from dataclasses import replace

import numpy as np

from shadowless_ai.hand_belief import HandWorldBelief
from shadowless_ai.kinematics import forward_kinematics, rot_x
from shadowless_ai.pose_controller import PalmSidePoseController


def simulate():
    controller = PalmSidePoseController()
    template = HandWorldBelief(handedness_mode="right").state()
    q = np.zeros(4)
    modes = Counter()
    samples = []
    for step in range(300):
        t = step / 20
        phase = 2 * np.pi * t / 6
        rot = rot_x(np.radians(-45 + 10*np.sin(phase)))
        pos = np.array([.22, .04*np.sin(phase), .075])
        belief = replace(template, valid=True, position_world=pos,
                         palm_normal_world=rot[:, 2], radial_dir_world=rot[:, 0],
                         normal_std_rad=.1, pos_std_m=.01)
        out = controller.compute(belief, q)
        fk = forward_kinematics(q)
        obj = pos + .045 * rot[:, 2]
        v = obj - fk.p_emitter
        if t >= 3:
            modes[out.mode] += 1
            miss = np.linalg.norm(v - max(0., v @ fk.emitter_axis)*fk.emitter_axis)
            samples.append((1000*np.linalg.norm(v), 1000*miss, -v @ rot[:, 2]))
        q += np.clip(out.q_target_rad - q, -np.radians(1.5), np.radians(1.5))
    return modes, np.array(samples)


if __name__ == "__main__":
    modes, samples = simulate()
    dist, miss, front = samples.T
    print(modes, "front and within range", np.sum((front > 0) & (abs(dist - 210) <= 20)))
    print("distance mm min/max", dist.min(), dist.max())
    print("miss mm median/p95/max", np.percentile(miss, [50, 95, 100]))
