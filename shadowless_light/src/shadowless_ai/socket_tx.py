import socket
from collections.abc import Sequence


class ControlSocketSender:
    """Non-blocking Unix DGRAM sender compatible with shadowless_ctrl.c."""

    def __init__(self, socket_path: str = "/tmp/shadowless_light.sock") -> None:
        self._socket_path = socket_path
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self._seq = 0

    def _send_raw(self, msg: str) -> None:
        try:
            self._sock.sendto(msg.encode(), self._socket_path)
        except OSError:
            pass

    def send(
        self,
        valid: bool,
        x: float,
        y: float,
        width: int,
        height: int,
        timestamp_ms: int,
    ) -> None:
        """Legacy 2D pixel target message."""
        self._seq += 1
        msg = f"{self._seq},{timestamp_ms},{int(valid)},{x:.1f},{y:.1f},{width},{height}\n"
        self._send_raw(msg)

    def send_joints(
        self,
        valid: bool,
        joints_deg: Sequence[float],
        timestamp_ms: int,
    ) -> None:
        """4-axis logical joint targets (deg): J1 yaw, J2 arm pitch, J3 wrist roll, J4 wrist pitch."""
        self._seq += 1
        j1, j2, j3, j4 = (float(joints_deg[i]) for i in range(4))
        msg = f"J,{self._seq},{timestamp_ms},{int(valid)},{j1:.2f},{j2:.2f},{j3:.2f},{j4:.2f}\n"
        self._send_raw(msg)

    def close(self) -> None:
        self._sock.close()
