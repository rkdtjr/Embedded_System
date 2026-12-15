"""시뮬 카메라 방향과 관절별 영상 이동 방향 확인 (일회성 점검)."""
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from run_lamp import Lamp
from fake_perception import FakePerception
import mujoco

lamp = Lamp(cad=True)
fp = FakePerception(lamp)
lamp.reset((0, 0, 0, 0))
mujoco.mj_forward(lamp.model, lamp.data)
cam = lamp.data.cam_xpos[fp.cam]
print("camera pos", cam.round(3), "emitter", lamp.data.site("emitter").xpos.round(3), "axis", lamp.axis().round(3))
c = cam.copy(); c[2] = 0.0
for name, d in [("+X", (0.05, 0, 0)), ("+Y", (0, 0.05, 0))]:
    px, _ = fp.project(np.array([c + d]))
    print(f"desk point {name}: sim pixel", px[0].round(1))
# 관절별: 책상 위 고정점(카메라 바로 아래)이 영상에서 어디로 움직이나
for j in range(4):
    q = np.zeros(4); q[j] = np.radians(5)
    lamp.reset(q); mujoco.mj_forward(lamp.model, lamp.data)
    px, _ = fp.project(np.array([c]))
    print(f"J{j+1} +5deg: fixed point moves to", (px[0] - [320, 240]).round(1))
# 높이
for q2 in (-30, 0, 45):
    lamp.reset((0, np.radians(q2), 0, -np.radians(q2))); mujoco.mj_forward(lamp.model, lamp.data)
    print(f"J2={q2}: cam z", lamp.data.cam_xpos[fp.cam].round(3), "axis", lamp.axis().round(2))
