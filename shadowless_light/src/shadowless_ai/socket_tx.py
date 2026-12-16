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

    def send_observation(
        self,
        *,
        valid: bool,
        target_xy: Sequence[float] | None,
        width: int,
        height: int,
        raw_distance_mm: float | None,
        palm_cropped: bool,
        handedness: str | None,
        axis_cam: Sequence[float] | None,
        plane_uv: Sequence[Sequence[float]] | None,
        timestamp_ms: int,
    ) -> None:
        """Send vision observation to the C 4-axis controller daemon."""
        self._seq += 1
        tx, ty = (float(target_xy[0]), float(target_xy[1])) if (valid and target_xy is not None) else (0.0, 0.0)
        dist = float(raw_distance_mm) if (raw_distance_mm is not None and raw_distance_mm > 0.0) else 0.0
        hand = (handedness or "").lower()
        hand_id = 1 if hand == "right" else (2 if hand == "left" else 0)
        if valid and axis_cam is not None:
            suffix = f",1,{float(axis_cam[0]):.5f},{float(axis_cam[1]):.5f},{float(axis_cam[2]):.5f}"
        elif valid and plane_uv is not None and len(plane_uv) == 5:
            coords = ",".join(f"{float(u):.2f},{float(v):.2f}" for u, v in plane_uv)
            suffix = f",2,{coords}"
        else:
            suffix = ",0"
        msg = (
            f"O,{self._seq},{timestamp_ms},{int(valid)},{tx:.2f},{ty:.2f},"
            f"{int(width)},{int(height)},{dist:.2f},{int(palm_cropped)},{hand_id}{suffix}\n"
        )
        self._send_raw(msg)

    def close(self) -> None:
        self._sock.close()
