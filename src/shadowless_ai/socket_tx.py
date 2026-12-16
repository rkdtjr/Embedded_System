import socket
from collections.abc import Sequence

import numpy as np


class ControlSocketSender:
    """Non-blocking Unix DGRAM sender for vision observations to shadowless_ctrl (C)."""

    def __init__(self, socket_path: str = "/tmp/shadowless_light.sock") -> None:
        self._socket_path = socket_path
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self._seq = 0

    def send_observation(
        self,
        *,
        valid: bool,
        target_xy: Sequence[float] | np.ndarray | None,
        width: int,
        height: int,
        raw_distance_mm: float | None,
        palm_cropped: bool,
        axis_cam: Sequence[float] | np.ndarray | None,
        timestamp_ms: int,
    ) -> None:
        self._seq += 1
        tx, ty = (float(target_xy[0]), float(target_xy[1])) if (valid and target_xy is not None) else (0.0, 0.0)
        dist = float(raw_distance_mm) if (raw_distance_mm is not None and raw_distance_mm > 0.0) else 0.0
        if valid and axis_cam is not None:
            suffix = f",1,{float(axis_cam[0]):.5f},{float(axis_cam[1]):.5f},{float(axis_cam[2]):.5f}"
        else:
            suffix = ",0"
        msg = (
            f"O,{self._seq},{timestamp_ms},{int(valid)},{tx:.2f},{ty:.2f},"
            f"{int(width)},{int(height)},{dist:.2f},{int(palm_cropped)}{suffix}\n"
        )
        try:
            self._sock.sendto(msg.encode(), self._socket_path)
        except OSError:
            pass

    def close(self) -> None:
        self._sock.close()
