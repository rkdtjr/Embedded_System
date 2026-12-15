"""C 제어기(lamp_sim)를 MuJoCo 시뮬(Embedded_MuJoCo)에 붙여 시나리오를 돌린다.

실물 구성과 같은 역할 분담
  Python(여기) : 시뮬과 가짜 인식(AI 자리). 손 랜드마크를 실물과 같은 V1 메시지로 보낸다.
  C(lamp_sim)  : 판단과 제어 전부. Pico에 보낼 S 명령을 돌려준다.
  여기서 S 명령(서보 각도)을 시뮬 관절로 바꿔 넣는다.

실물을 흉내 내는 것
  - 카메라 방향: 실물은 "바깥쪽(팔 끝 방향) = 영상 아래". 시뮬 카메라는 반대라 픽셀을 180도 돌려 보낸다.
  - 인식 주기 30 fps, 지연 latency_ms (촬영 시각 t_cap은 촬영 순간 값).
  - 서보 속도: Pico 안전 제한(관절별)으로 시뮬 속도 제한을 바꾼다.
  - 관절 범위: 서보 제한(YunJJ)과 시뮬 기구 범위 중 좁은 쪽 (ARM은 시뮬 J2 -30~45도 -> 서보 60~135).

    python bridge.py --mujoco <Embedded_MuJoCo 경로> --exe <lamp_sim 경로> --scenario all --mode pinch
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W, H = 640, 480
CTRL_MS = 20
SERVO_TO_SIM = [0, 1, 3, 2]          # 서보 번호(BASE, ARM, H_PIT, H_YAW) -> 시뮬 관절(J1, J2, J4, J3)
SIM_SIGN = [1, 1, 1, 1]              # 시뮬 관절 + 방향 = 서보 각도 증가 방향 (시뮬에서 정한 약속)
PICO_SPEED = [60, 45, 120, 120]      # 서보 순서. Pico 안전 속도 제한(도/초)


# ---------------------------------------------------------------- 시나리오
# 손 상태: (x, y, z)[m] 손바닥 중심, yaw[deg](0이면 손가락 +X), pitch[deg](+면 손가락 끝이 아래로)
# 사용자는 +X 쪽(팔 끝 바깥)에 앉아 있다고 가정: yaw 180이면 손가락이 스탠드 쪽을 향한다.
def _lerp_keys(keys, t):
    ts = [k[0] for k in keys]
    if t <= ts[0]:
        return np.array(keys[0][1:], float)
    for (t0, *a), (t1, *b) in zip(keys, keys[1:]):
        if t <= t1:
            s = (t - t0) / (t1 - t0)
            s = s * s * (3 - 2 * s)                     # 부드럽게
            return (1 - s) * np.array(a, float) + s * np.array(b, float)
    return np.array(keys[-1][1:], float)


SCENARIOS = {
    # 작업물 위에서 손을 옮겨 다니며 작업 (멈춤 포함)
    "move": [(0, .25, -.03, .06, 180, 20), (2, .25, -.03, .06, 180, 20), (5, .21, .06, .06, 180, 20),
             (8, .21, .06, .06, 180, 20), (11, .30, .05, .06, 180, 20), (14, .30, .05, .06, 180, 20),
             (17, .28, -.08, .06, 180, 20), (20, .28, -.08, .06, 180, 20)],
    # 손을 들었다 내림: 거리 유지
    "height": [(0, .24, 0, .05, 180, 20), (2, .24, 0, .05, 180, 20), (5, .24, 0, .15, 180, 20),
               (9, .24, 0, .15, 180, 20), (12, .24, 0, .04, 180, 20), (16, .24, 0, .04, 180, 20)],
    # 비스듬히 뻗은 손(오른쪽 앞에서) 멈춤: 가림 회피
    "diagonal": [(0, .25, -.02, .06, 180, 25), (2, .25, -.02, .06, 180, 25), (4, .24, .02, .06, 225, 30),
                 (14, .24, .02, .06, 225, 30)],
    # 옆에서 뻗은 손 (사용자가 -Y 쪽): 가림 회피
    "side": [(0, .25, -.02, .06, 180, 20), (2, .25, -.02, .06, 180, 20), (4, .23, -.04, .06, 90, 30),
             (14, .23, -.04, .06, 90, 30)],
    # 손을 스탠드 가까이로 (카메라가 손등 뒤에서 내려다보게 됨), 손가락을 많이 숙임
    "near": [(0, .25, -.02, .06, 180, 20), (2, .25, -.02, .06, 180, 20), (5, .17, .03, .07, 180, 35),
             (16, .17, .03, .07, 180, 35)],
    # 가까이 + 비스듬히
    "near_diag": [(0, .25, -.02, .06, 180, 20), (2, .25, -.02, .06, 180, 20), (5, .18, -.05, .07, 150, 35),
                  (16, .18, -.05, .07, 150, 35)],
}


def quat_yaw_pitch(yaw_deg, pitch_deg):
    y, p = np.radians(yaw_deg) / 2, np.radians(pitch_deg) / 2
    qy = np.array([np.cos(y), 0, 0, np.sin(y)])
    qp = np.array([np.cos(p), 0, np.sin(p), 0])         # 손 자체 Y축: +면 손가락(+X)이 아래(-Z)로
    w1, x1, y1, z1 = qy
    w2, x2, y2, z2 = qp
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


# ---------------------------------------------------------------- 제어기 연결
class Controller:
    def __init__(self, exe, params):
        self.p = subprocess.Popen([str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        for k, v in params.items():
            self._send(f"P {k} {v}")

    def _send(self, s):
        self.p.stdin.write(s + "\n")

    def start(self, now_ms):
        self._send(f"I {now_ms}")

    def frame(self, msg):
        self._send(msg)

    def tick(self, now_ms, home=False):
        self._send(f"{'H' if home else 'T'} {now_ms}")
        self.p.stdin.flush()
        out = {}
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("controller exited")
            line = line.strip()
            if line == ".":
                return out
            if line.startswith("S,"):
                out["servo"] = [int(v) / 10.0 for v in line[2:].split(",")]
            elif line.startswith("L,"):
                out["led"] = int(line[2:])
            elif line.startswith("D "):
                out["debug"] = line[2:].split()

    def close(self):
        try:
            self._send("Q")
            self.p.stdin.flush()
        except OSError:
            pass
        self.p.wait(timeout=5)


def perception_model(hands, kind, rng):
    """실제 인식기 흉내 (fake_perception은 화면 밖 점도 정답 좌표를 준다)
    ideal     : 그대로 (화면 안 점이 5개 미만이면 실패하는 것만 fake_perception 규칙)
    mediapipe : 손바닥 검출기가 손목과 손가락 뿌리를 봐야 함. 손목이 화면 밖이거나
                손가락 뿌리 4개 중 3개 미만이 화면 안이면 실패
    partial   : 손 일부만 보여도 검출(팀원 모델 방향). 화면 밖 점은 밖으로 나간 거리에 비례해 오차가 큼"""
    if kind == "ideal" or not hands:
        return hands
    out = []
    for h in hands:
        inf = h["in_frame"]
        if kind == "mediapipe":
            if not inf[0] or inf[[5, 9, 13, 17]].sum() < 3:
                continue
            out.append(h)
        elif kind == "partial":
            px = h["pixels"].copy()
            ox = np.maximum(0, np.maximum(-px[:, 0], px[:, 0] - W))
            oy = np.maximum(0, np.maximum(-px[:, 1], px[:, 1] - H))
            outside = np.hypot(ox, oy)
            sd = 0.15 * outside + 4.0 * (~inf)                 # 밖으로 100 px면 표준편차 약 19 px
            px += rng.normal(0, 1, px.shape) * sd[:, None]
            h = dict(h, pixels=px)
            out.append(h)
    return out


def make_msg(seq, t_cap, hands):
    parts = [f"V1 {seq} {t_cap} {W} {H} {len(hands)}"]
    for h in hands:
        px = h["pixels"]
        u, v = W - px[:, 0], H - px[:, 1]                 # 실물 카메라 방향(180도)
        z = h["landmarks"][:, 2]
        parts.append(f"{h['score']:.2f} R " + " ".join(f"{a:.1f} {b:.1f} {c:.4f}" for a, b, c in zip(u, v, z)))
    return " ".join(parts)


# ---------------------------------------------------------------- 평가
class Metrics:
    """정답(시뮬)으로 재는 값. 제어기는 이것을 모른다."""

    def __init__(self, lamp, fp, ahead):
        import mujoco
        self.mj, self.lamp, self.fp, self.ahead = mujoco, lamp, fp, ahead
        m = lamp.model
        self.hand_geoms = {i for i in range(m.ngeom) if m.geom(i).name.startswith("hand")}
        self.head_body = int(m.cam_bodyid[fp.cam])
        self.half = np.radians(lamp.cfg["led_half_angle_deg"])
        ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        self.disc = np.concatenate([[[0, 0]], 0.01 * np.c_[np.cos(ang), np.sin(ang)],
                                    0.02 * np.c_[np.cos(ang), np.sin(ang)]])

    def work_point(self):
        """작업 지점 정답: 엄지·검지 끝 중점 앞(손바닥 길이 x ahead) 아래의 책상/작업물 윗면"""
        w = self.fp.hand_world_points()
        mid = 0.5 * (w[4] + w[8])
        d = w[8] - w[5]
        d[2] = 0
        d /= np.linalg.norm(d) + 1e-9
        p = mid + self.ahead * np.linalg.norm(w[9] - w[0]) * d
        return p

    def _surface(self, xy):
        """책상(z=0) 또는 작업물 윗면 높이"""
        m, d = self.lamp.model, self.lamp.data
        g = m.geom("workpiece").id
        c, s = d.geom_xpos[g], m.geom_size[g]
        if abs(xy[0] - c[0]) <= s[0] and abs(xy[1] - c[1]) <= s[1]:
            return c[2] + s[2] + 1e-3
        return 1e-3

    def blocked_ratio(self, src, pts, check_cone=False):
        m, d = self.lamp.model, self.lamp.data
        gid = np.array([-1], dtype=np.int32)
        ax = self.lamp.axis()
        blocked = lit = 0
        for p in pts:
            v = p - src
            L = np.linalg.norm(v)
            dist = self.mj.mj_ray(m, d, src, v / L, None, 1, self.head_body, gid)
            hit_hand = dist >= 0 and dist < L - 2e-3 and int(gid[0]) in self.hand_geoms
            blocked += hit_hand
            if check_cone:
                inside = np.arccos(np.clip(ax @ (v / L), -1, 1)) < self.half
                lit += inside and not hit_hand
        return blocked / len(pts), lit / len(pts)

    def measure(self):
        self.mj.mj_forward(self.lamp.model, self.lamp.data)
        wp = self.work_point()
        pts = np.array([[wp[0] + a, wp[1] + b, 0] for a, b in self.disc])
        for p in pts:
            p[2] = self._surface(p[:2])
        led = self.lamp.data.site("emitter").xpos.copy()
        cam = self.lamp.data.cam_xpos[self.fp.cam].copy()
        shadow, lit = self.blocked_ratio(led, pts, check_cone=True)
        cam_occ, _ = self.blocked_ratio(cam, pts)
        px, depth = self.fp.project(np.array([wp]))
        u, v = W - px[0, 0], H - px[0, 1]
        dist = float(np.linalg.norm(cam - wp))
        return {"shadow": shadow, "lit": lit, "cam_occ": cam_occ,
                "true_err_px": float(np.hypot(u - W / 2, v - H / 2)), "cam_dist": dist}


# ---------------------------------------------------------------- 한 시나리오
def run(args, name, keys, mode, params, gif_path=None):
    sys.path.insert(0, str(Path(args.mujoco).resolve()))
    from run_lamp import Lamp
    from fake_perception import FakePerception
    import mujoco

    lamp = Lamp(cad=True)
    lamp.max_step = np.radians([PICO_SPEED[SERVO_TO_SIM.index(j)] for j in range(4)]) / lamp.cfg["control_hz"]
    fp = FakePerception(lamp, W, H, noise_px=args.noise, drop_prob=args.drop, seed=args.seed)
    met = Metrics(lamp, fp, params.get("work_ahead", 0.15))
    perc_rng = np.random.default_rng(args.seed + 1)
    last_detected = 0.0

    def set_hand(t):
        x, y, z, yaw, pitch = _lerp_keys(keys, t)
        lamp.data.mocap_pos[lamp.hand] = (x, y, z)
        lamp.data.mocap_quat[lamp.hand] = quat_yaw_pitch(yaw, pitch)

    set_hand(0)
    lamp.reset((0, 0, 0, 0))
    set_hand(0)

    ctrl = Controller(args.exe, params)
    ctrl.start(0)
    duration = keys[-1][0]
    n_ticks = int(duration * 1000 / CTRL_MS)
    frame_period = 1000.0 / args.fps
    next_cap, seq = 0.0, 0
    pending = []                                          # (전달 시각, 메시지)
    rows, frames = [], []
    led = None
    prev_servo = None
    travel = np.zeros(4)
    for k in range(n_ticks + 1):
        now = k * CTRL_MS
        t = now / 1000.0
        set_hand(t)
        if now >= next_cap:
            mujoco.mj_forward(lamp.model, lamp.data)
            hands = perception_model(fp.hands(), args.perc, perc_rng)
            last_detected = float(bool(hands))
            seq += 1
            pending.append((now + args.latency, make_msg(seq, now, hands), bool(hands)))
            next_cap += frame_period
        detected = None
        while pending and pending[0][0] <= now:
            _, msg, detected = pending.pop(0)
            ctrl.frame(msg)
        out = ctrl.tick(now)
        led = out.get("led", led)
        servo = out["servo"]
        if prev_servo is not None:
            travel += np.abs(np.array(servo) - prev_servo)
        prev_servo = np.array(servo)
        q = np.zeros(4)
        for s in range(4):
            q[SERVO_TO_SIM[s]] = SIM_SIGN[s] * np.radians(servo[s] - 90.0)
        lamp.set_target(q)
        lamp.tick()

        dbg = out.get("debug", [])
        row = {"t": t, "state": dbg[0] if dbg else "", "base": servo[0], "arm": servo[1],
               "hpit": servo[2], "hyaw": servo[3], "led": led}
        keys_d = ["valid", "palm", "occ", "pinch", "wx", "wy", "cx", "cy", "in_view", "palm_f", "occ_f",
                  "yaw_t", "pit_t", "yaw_pref", "dist_active", "occ_count", "latency", "behind"]
        for kd, v in zip(keys_d, dbg[1:]):
            row[kd] = float(v)
        if k % 5 == 0:
            row.update(met.measure())
            row["detected"] = last_detected
        rows.append(row)
        if gif_path and k % 5 == 0:
            frames.append(render_frame(lamp, fp, row, name, mode))
    ctrl.close()

    summary = summarize(rows, travel, params)
    if gif_path and frames:
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=100, loop=0)
    return rows, summary


def summarize(rows, travel, params):
    m = [r for r in rows if "shadow" in r and r["t"] >= 1.0]
    tr = [r for r in rows if r.get("state") == "TRACK" and r["t"] >= 1.0]
    lo, hi = params.get("p_lo", 0.40), params.get("p_hi", 0.60)

    def mean(xs):
        xs = list(xs)
        return float(np.mean(xs)) if xs else float("nan")

    def pct(xs, q):
        xs = list(xs)
        return float(np.percentile(xs, q)) if xs else float("nan")

    return {
        "track_ratio": len(tr) / max(1, len([r for r in rows if r["t"] >= 1.0])),
        "detected": mean(r["detected"] for r in m),
        "err_px_med": pct((r["true_err_px"] for r in m), 50),
        "err_px_p90": pct((r["true_err_px"] for r in m), 90),
        "shadow": mean(r["shadow"] for r in m),
        "shadow_p90": pct((r["shadow"] for r in m), 90),
        "lit": mean(r["lit"] for r in m),
        "cam_occ": mean(r["cam_occ"] for r in m),
        "palm_in_band": mean(lo <= r["palm"] <= hi for r in tr if r.get("valid")),
        "palm_mean": mean(r["palm"] for r in tr if r.get("valid")),
        "in_view": mean(r["in_view"] for r in tr if r.get("valid")),
        "cam_dist_cm": 100 * mean(r["cam_dist"] for r in m),
        "base_travel": float(travel[0]), "arm_travel": float(travel[1]),
        "head_travel": float(travel[2] + travel[3]),
    }


# ---------------------------------------------------------------- 그림
def render_frame(lamp, fp, row, name, mode):
    from PIL import Image, ImageDraw
    rgb = lamp.camera_image(320, 240)[::-1, ::-1]         # 실물 방향(180도)
    hands = fp.hands()
    img = Image.fromarray(np.ascontiguousarray(rgb))
    d = ImageDraw.Draw(img)
    s = 320 / W
    if hands:
        px = hands[0]["pixels"]
        u, v = (W - px[:, 0]) * s, (H - px[:, 1]) * s
        for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
                     (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
                     (17, 18), (18, 19), (19, 20)]:
            d.line([(u[i], v[i]), (u[j], v[j])], fill=(255, 255, 255))
    if row.get("valid"):
        wx, wy = row["wx"] * s, row["wy"] * s
        d.ellipse([wx - 4, wy - 4, wx + 4, wy + 4], outline=(255, 40, 40), width=2)
    d.line([(155, 120), (165, 120)], fill=(255, 255, 0))
    d.line([(160, 115), (160, 125)], fill=(255, 255, 0))
    d.text((4, 4), f"{name} [{mode}] t={row['t']:.1f}s {row['state']}", fill=(255, 255, 0))
    d.text((4, 16), f"palm {row.get('palm', 0):.2f} occ {row.get('occ_f', 0):.2f} shadow {row.get('shadow', 0):.2f}",
           fill=(255, 255, 0))
    d.text((4, 28), f"BASE {row['base']:.0f} ARM {row['arm']:.0f} PIT {row['hpit']:.0f} YAW {row['hyaw']:.0f}",
           fill=(255, 255, 0))
    return img


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mujoco", required=True)
    ap.add_argument("--exe", default=str(HERE.parent / "pi" / "build" / "lamp_sim.exe"))
    ap.add_argument("--scenario", default="all")
    ap.add_argument("--mode", default="pinch", choices=["pinch", "palm"])
    ap.add_argument("--set", action="append", default=[], help="파라미터 덮어쓰기 이름=값")
    ap.add_argument("--latency", type=float, default=70)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--drop", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perc", default="ideal", choices=["ideal", "mediapipe", "partial"])
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    params = {
        "require_pinch": 0,                    # 시뮬 손은 손가락을 굽히지 못해 핀치를 흉내 낼 수 없음
        "target_mode": 0 if args.mode == "pinch" else 1,
        "min1": 60, "max1": 135,               # 시뮬 J2 기구 범위 (-30~45도)
    }
    for kv in args.set:
        k, v = kv.split("=")
        params[k] = float(v)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = list(SCENARIOS) if args.scenario == "all" else args.scenario.split(",")
    results = {}
    for name in names:
        t0 = time.time()
        tag = f"{name}_{args.mode}{args.tag}"
        rows, summ = run(args, name, SCENARIOS[name], args.mode, params,
                         gif_path=out / f"{tag}.gif" if args.gif else None)
        with open(out / f"{tag}.csv", "w", newline="") as f:
            keys = sorted({k for r in rows for k in r})
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        results[name] = summ
        print(f"{tag}: " + ", ".join(f"{k}={v:.3g}" for k, v in summ.items()) + f"  ({time.time() - t0:.0f}s)",
              flush=True)
    (out / f"summary_{args.mode}{args.tag}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
