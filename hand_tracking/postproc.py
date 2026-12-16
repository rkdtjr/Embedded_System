"""추적기 출력 다듬기: 이상한 뼈대 거르기 -> 짧은 끊김 메우기 -> 떨림 필터.

    pp = PostProcessor()
    hands = pp(tracker.process(rgb, t_ms), t_sec)

손 dict에 붙는 표시:
  "hold"  : True면 이번 프레임은 못 찾아서 직전 값을 이어 붙인 것 (C 쪽은 조준만 유지, 새로 움직이지 않음)
  "coarse": True면 대략값(6점 모델이 넘겨받은 프레임). 거리 판단엔 쓰고 정밀 조준엔 덜 믿을 것
"""
import numpy as np

from smoothing import OneEuro

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (0, 17), (13, 17), (17, 18), (18, 19), (19, 20)]
PALM = [4, 8, 16, 17]          # BONES 안에서 손바닥 뼈 (0-5, 5-9, 0-17, 13-17)


def bone_ratios(pts):
    p = np.asarray(pts, np.float64)
    L = np.array([np.linalg.norm(p[a] - p[b]) for a, b in BONES])
    return L / max(L[PALM].mean(), 1e-6)


class PostProcessor:
    def __init__(self, min_cutoff=1.5, beta=0.06, hold_frames=5, gate=0.45, gate_warmup=10, width=640):
        """hold_frames: 이 프레임 수까지 못 찾으면 직전 값을 내보냄 (30fps에서 5 = 약 0.17초)
        gate: 뼈 길이 비율이 그 손의 평소 값과 (로그 중앙값으로) 이만큼 넘게 다르면 버림. 0이면 끔
        gate_warmup: 평소 값을 알기 전까지(좋은 프레임 수) 거르지 않음
        width: 영상 폭 (점의 z는 폭으로 나눈 값이라 다시 곱해 px로 맞춤)"""
        self.width = width
        self.f = OneEuro(min_cutoff, beta)
        self.hold_frames, self.gate, self.gate_warmup = hold_frames, gate, gate_warmup
        self.ref = None
        self.n_ref = 0
        self.last = None
        self.miss = 0
        self.stats = {"out": 0, "hold": 0, "gated": 0, "none": 0}

    def _plausible(self, hd):
        if not self.gate or hd.get("coarse") or hd.get("no_z"):   # 깊이(z)가 없는 모델은 3D 검사를 못 함
            return True
        r = bone_ratios([(q[0], q[1], q[2] * self.width) for q in hd["points"]])   # 3D (손을 세워도 길이 유지)
        if self.ref is None:
            self.ref, self.n_ref = r, 1
            return True
        dev = float(np.median(np.abs(np.log((r + 1e-6) / (self.ref + 1e-6)))))
        if self.n_ref >= self.gate_warmup and dev > self.gate:
            return False
        a = 0.05 if self.n_ref >= self.gate_warmup else 0.3
        self.ref = (1 - a) * self.ref + a * r
        self.n_ref += 1
        return True

    def __call__(self, hands, t):
        hd = hands[0] if hands else None
        if hd is not None and not self._plausible(hd):
            self.stats["gated"] += 1
            hd = None
        if hd is None:
            self.miss += 1
            if self.last is not None and self.miss <= self.hold_frames:
                self.stats["hold"] += 1
                return [dict(self.last, hold=True)]
            self.f.reset()
            self.last = None
            self.stats["none"] += 1
            return []
        self.miss = 0
        p = np.array([q[:3] for q in hd["points"]], np.float64)
        p[:, :2] = self.f(p[:, :2], t)
        out = dict(hd, points=[tuple(q) for q in p], hold=False)
        self.last = out
        self.stats["out"] += 1
        return [out]

    def reset(self):
        self.f.reset()
        self.last = None
        self.miss = 0
