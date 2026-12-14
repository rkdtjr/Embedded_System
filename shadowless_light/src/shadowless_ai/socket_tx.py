import socket


class ControlSocketSender:
    """Non-blocking Unix DGRAM sender compatible with shadowless_ctrl.c."""

    def __init__(self, socket_path: str = "/tmp/shadowless_light.sock") -> None:
        self._socket_path = socket_path
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self._seq = 0

    def send(
        self,
        valid: bool,
        x: float,
        y: float,
        width: int,
        height: int,
        timestamp_ms: int,
    ) -> None:
        self._seq += 1
        msg = f"{self._seq},{timestamp_ms},{int(valid)},{x:.1f},{y:.1f},{width},{height}\n"
        try:
            self._sock.sendto(msg.encode(), self._socket_path)
        except OSError:
            pass

    def close(self) -> None:
        self._sock.close()
