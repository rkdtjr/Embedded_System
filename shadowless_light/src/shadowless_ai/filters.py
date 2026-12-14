import math

import numpy as np


class OneEuroFilter:
    """Adaptive low-pass filter: heavy smoothing when still, low lag when moving fast."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.04,
        d_cutoff: float = 1.0,
    ) -> None:
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, x: float, t_sec: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = t_sec
            return x

        dt = max(1e-4, t_sec - self._t_prev)
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self._d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self._min_cutoff + self._beta * abs(dx_hat)
        a_x = self._alpha(cutoff, dt)
        x_hat = a_x * x + (1.0 - a_x) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t_sec
        return x_hat


class OneEuroFilter2D:
    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.04,
        d_cutoff: float = 1.0,
    ) -> None:
        self._fx = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fy = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()

    def filter(self, pt: np.ndarray, t_sec: float) -> np.ndarray:
        return np.array(
            [
                self._fx.filter(float(pt[0]), t_sec),
                self._fy.filter(float(pt[1]), t_sec),
            ],
            dtype=np.float32,
        )


class OneEuroFilterArray:
    """Vectorized One Euro Filter for arbitrary numpy arrays (e.g., (21, 2) landmarks, (4,) bbox)."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def filter(self, x: np.ndarray, t_sec: float) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if self._x_prev is None or self._t_prev is None or self._x_prev.shape != arr.shape:
            self._x_prev = arr.copy()
            self._dx_prev = np.zeros_like(arr)
            self._t_prev = t_sec
            return arr.copy()

        dt = max(1e-4, t_sec - self._t_prev)
        dx = (arr - self._x_prev) / dt
        a_d = self._alpha(self._d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self._min_cutoff + self._beta * np.abs(dx_hat)
        a_x = self._alpha(cutoff, dt)
        x_hat = (a_x * arr + (1.0 - a_x) * self._x_prev).astype(np.float32)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t_sec
        return x_hat.copy()
