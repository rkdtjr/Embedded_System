"""One Euro 필터: 손이 멈춰 있으면 떨림을 강하게 줄이고, 빠르게 움직이면 약하게 걸어 지연을 줄인다.
(Casiez et al., CHI 2012) 좌표 배열 전체에 한 번에 건다."""
import math

import numpy as np


class OneEuro:
    def __init__(self, min_cutoff=1.5, beta=0.02, d_cutoff=1.0):
        """min_cutoff: 멈춰 있을 때 차단 주파수(Hz, 낮을수록 부드러움)
        beta: 속도에 따라 차단 주파수를 올리는 정도(클수록 빠른 움직임에 덜 늦음)"""
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, np.float64)
        if self.x is None or self.x.shape != x.shape or t <= self.t:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = t - self.t
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x

    def reset(self):
        self.x = None
