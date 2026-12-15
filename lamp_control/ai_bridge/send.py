"""AI(Python) -> C 제어기로 손 랜드마크 보내기.

AI 쪽은 이 함수만 부르면 된다. 판단(핀치, 작업 지점, 거리, 가림)은 전부 C가 한다.

    from send import VisionSender
    tx = VisionSender()                                   # /tmp/lamp_vision.sock
    t_cap = time.monotonic()                              # 프레임을 찍은 순간에 잰다
    ...AI 추론...
    tx.send(t_cap, width, height, hands)                  # 손이 없어도 매 프레임 보낸다

hands: 손마다 {"score": float, "side": "L" 또는 "R", "points": 21개 (x, y, z)}
  x, y : 원본 영상의 픽셀 좌표. 화면 표시용 좌우 반전(cv2.flip)을 하기 **전** 좌표.
         손 일부만 보이는 모델이면 화면 밖 점도 추정 좌표 그대로 보낸다(범위 밖 값 허용).
  z    : MediaPipe 형식 상대 깊이(손목 기준, 카메라에 가까울수록 음수, x 정규화와 같은 크기).
         모르면 0.

MediaPipe HandLandmarker 결과는 from_mediapipe()로 바꿀 수 있다.
"""
import socket
import time

SOCKET_PATH = "/tmp/lamp_vision.sock"


class VisionSender:
    def __init__(self, path=SOCKET_PATH):
        self.path = path
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.seq = 0

    def send(self, t_cap_s, width, height, hands):
        """t_cap_s: time.monotonic() 값(초). C 제어기와 같은 시계라서 지연을 잴 수 있다."""
        self.seq += 1
        parts = [f"V1 {self.seq} {int(t_cap_s * 1000)} {int(width)} {int(height)} {len(hands)}"]
        for h in hands:
            pts = h["points"]
            if len(pts) != 21:
                raise ValueError("손마다 21점이 필요합니다")
            side = "L" if str(h.get("side", "R")).upper().startswith("L") else "R"
            parts.append(f"{float(h.get('score', 1.0)):.3f} {side} " +
                         " ".join(f"{x:.1f} {y:.1f} {z:.4f}" for x, y, z in pts))
        try:
            self.sock.sendto(" ".join(parts).encode(), self.path)
            return True
        except (FileNotFoundError, ConnectionRefusedError):
            return False                                   # 제어기가 아직 안 떠 있음


def from_mediapipe(result, width, height):
    """MediaPipe Tasks HandLandmarker 결과 -> hands 목록 (정규화 좌표 -> 픽셀).
    입력 영상을 반전하지 않았다면 handedness 좌우가 반대로 나오는 점만 주의."""
    hands = []
    for lms, hd in zip(result.hand_landmarks, result.handedness):
        cat = hd[0]
        hands.append({"score": cat.score, "side": cat.category_name[:1],
                      "points": [(p.x * width, p.y * height, p.z) for p in lms]})
    return hands


if __name__ == "__main__":
    # 연결 시험: 화면 가운데에서 천천히 오른쪽으로 움직이는 가짜 손을 3초 동안 보낸다
    import math
    tx = VisionSender()
    base = [(-40, 0, 2), (0, 25, -2), (10, 38, -2), (26.5, 51.2, -4.2), (45.6, 66.6, -6.6)]
    for y, n in ((27, 52), (9, 66), (-9, 70), (-27, 58)):
        for f in (0.0, 0.45, 0.75, 1.0):
            base.append((40 + n * f + (8 if f == 1.0 else 0), y, -4 * f))
    t0 = time.monotonic()
    while time.monotonic() - t0 < 3.0:
        t = time.monotonic()
        shift = 60 * math.sin((t - t0) * 2)
        pts = [(320 + shift + 1.6 * yy, 420 - 1.6 * (xx + 40), 0.0) for xx, yy, _ in base]
        tx.send(t, 640, 480, [{"score": 0.95, "side": "R", "points": pts}])
        time.sleep(1 / 30)
    print("sent", tx.seq)
