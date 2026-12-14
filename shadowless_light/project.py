import cv2
import numpy as np
import mediapipe as mp
import time
import os
import socket

from picamera2 import Picamera2


# =====================================================
# 1. 설정
# =====================================================

MODEL_PATH = "hand_landmarker.task"

WIDTH = 640
HEIGHT = 480

# 이전 테스트에서 정상 색상이었던 모드
# 0 = 원본 배열을 BGR로 취급
# 1 = RGB/BGR 채널 교환
COLOR_MODE = 0

PINCH_ENGAGE_RATIO = 0.45
PINCH_RELEASE_RATIO = 0.65

is_pinching = False

# [추가] C 제어 프로세스로 작업 지점을 보내는 소켓 (unix domain socket)
SOCKET_PATH = "/tmp/shadowless_light.sock"

ctrl_sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
ctrl_sock.setblocking(False)

send_seq = 0


def send_target(valid, x, y, w, h, timestamp_ms):
    # 형식: 순번,촬영시각(ms),유효(0/1),x,y,화면폭,화면높이
    # C 프로그램이 실행 중이 아니어도 영상 처리는 계속되도록 오류는 무시
    global send_seq

    send_seq += 1

    msg = f"{send_seq},{timestamp_ms},{int(valid)},{x:.1f},{y:.1f},{w},{h}\n"

    try:
        ctrl_sock.sendto(msg.encode(), SOCKET_PATH)
    except OSError:
        pass


# =====================================================
# 2. 모델 파일 확인
# =====================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "hand_landmarker.task 파일이 없습니다."
    )


# =====================================================
# 3. 손 연결 구조
# =====================================================

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# =====================================================
# 4. 벡터 계산
# =====================================================

def normalize(v):

    length = np.linalg.norm(v)

    if length < 1e-6:
        return np.zeros_like(v)

    return v / length


def cross2d(a, b):

    return a[0] * b[1] - a[1] * b[0]


# =====================================================
# 5. 두 연장선의 교차 및 근접 지점 계산
# =====================================================

def get_ray_intersection(p1, d1, p2, d2, max_dist):

    d1 = normalize(d1)
    d2 = normalize(d2)

    if np.linalg.norm(d1) < 1e-6:
        return (p1 + p2) / 2

    if np.linalg.norm(d2) < 1e-6:
        return (p1 + p2) / 2

    diff = p2 - p1

    denominator = cross2d(d1, d2)

    if abs(denominator) < 1e-4:

        t = max_dist * 0.5
        s = max_dist * 0.5

    else:

        t = cross2d(diff, d2) / denominator
        s = cross2d(diff, d1) / denominator

        t = np.clip(t, 0, max_dist)
        s = np.clip(s, 0, max_dist)

    point1 = p1 + d1 * t
    point2 = p2 + d2 * s

    return (point1 + point2) / 2


# =====================================================
# 6. 랜드마크 항상 표시
# =====================================================

def draw_hand_landmarks(frame, points):

    # 관절 연결선
    for start, end in HAND_CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

    # 관절 점
    for point in points:

        cv2.circle(
            frame,
            point,
            5,
            (255, 100, 0),
            -1,
            cv2.LINE_AA
        )

        cv2.circle(
            frame,
            point,
            2,
            (255, 255, 255),
            -1,
            cv2.LINE_AA
        )


# =====================================================
# 7. 핀치 시각화
# =====================================================

def draw_pinch_visualization(frame, points, hand_scale):

    # 엄지 IP와 TIP
    p3 = np.array(points[3], dtype=np.float32)
    p4 = np.array(points[4], dtype=np.float32)

    # 검지 DIP와 TIP
    p7 = np.array(points[7], dtype=np.float32)
    p8 = np.array(points[8], dtype=np.float32)

    # 손가락 방향
    dir_thumb = normalize(p4 - p3)
    dir_index = normalize(p8 - p7)

    if np.linalg.norm(dir_thumb) < 1e-6:
        return

    if np.linalg.norm(dir_index) < 1e-6:
        return

    # 두 손가락 연장선의 교차점 또는 근접점
    target = get_ray_intersection(
        p4,
        dir_thumb,
        p8,
        dir_index,
        hand_scale * 2.0
    )

    target_pt = target.astype(np.int32)

    # =================================================
    # 연장선 표시
    # =================================================

    thumb_end = (
        p4 + dir_thumb * hand_scale * 2.0
    ).astype(int)

    index_end = (
        p8 + dir_index * hand_scale * 2.0
    ).astype(int)

    overlay = frame.copy()

    thickness = max(
        8,
        int(hand_scale * 0.12)
    )

    cv2.line(
        overlay,
        tuple(p4.astype(int)),
        tuple(thumb_end),
        (0, 255, 255),
        thickness,
        cv2.LINE_AA
    )

    cv2.line(
        overlay,
        tuple(p8.astype(int)),
        tuple(index_end),
        (0, 255, 255),
        thickness,
        cv2.LINE_AA
    )

    cv2.addWeighted(
        overlay,
        0.35,
        frame,
        0.65,
        0,
        frame
    )

    # 중심선
    cv2.line(
        frame,
        tuple(p4.astype(int)),
        tuple(thumb_end),
        (0, 200, 255),
        2,
        cv2.LINE_AA
    )

    cv2.line(
        frame,
        tuple(p8.astype(int)),
        tuple(index_end),
        (0, 200, 255),
        2,
        cv2.LINE_AA
    )

    # =================================================
    # 작업 지점 표시
    # =================================================

    cv2.circle(
        frame,
        tuple(target_pt),
        12,
        (0, 0, 255),
        -1,
        cv2.LINE_AA
    )

    cv2.circle(
        frame,
        tuple(target_pt),
        17,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    # =================================================
    # 조명 방향 계산
    # =================================================

    # 검지 방향에 수직인 두 방향
    perp1 = np.array(
        [-dir_index[1], dir_index[0]],
        dtype=np.float32
    )

    perp2 = np.array(
        [dir_index[1], -dir_index[0]],
        dtype=np.float32
    )

    # 엄지 방향과 비교
    vec_to_thumb = p4 - target

    if np.dot(perp1, vec_to_thumb) > np.dot(perp2, vec_to_thumb):

        light_source_dir = perp1

    else:

        light_source_dir = perp2

    # 화살표 시작점
    arrow_start = (
        target
        + light_source_dir * hand_scale * 0.9
    ).astype(int)

    # 화살표 끝점
    arrow_end = target_pt

    cv2.arrowedLine(
        frame,
        tuple(arrow_start),
        tuple(arrow_end),
        (0, 255, 100),
        4,
        cv2.LINE_AA,
        tipLength=0.25
    )

    cv2.circle(
        frame,
        tuple(arrow_start),
        6,
        (0, 255, 100),
        -1
    )

    # [추가] 작업 지점 좌표를 돌려줌 (서보 제어용)
    return target


# =====================================================
# 8. MediaPipe Vision 초기화
# =====================================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = mp.tasks.vision.HandLandmarker

HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)

VisionRunningMode = mp.tasks.vision.RunningMode


options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),

    running_mode=VisionRunningMode.VIDEO,

    num_hands=1,

    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


# =====================================================
# 9. CSI 카메라 초기화
# =====================================================

picam2 = Picamera2()

config = picam2.create_preview_configuration(
    main={
        "size": (WIDTH, HEIGHT),
        "format": "RGB888"
    }
)

picam2.configure(config)
picam2.start()

time.sleep(2)


# =====================================================
# 10. 실행
# =====================================================

detector = HandLandmarker.create_from_options(options)

start_time = time.monotonic()

print("Dynamic Shadowless Light Started")
print("Press Q to quit.")


try:

    while True:

        # 카메라 영상
        raw_frame = picam2.capture_array()

        if raw_frame is None:
            continue

        raw_frame = cv2.flip(raw_frame, 1)

        # 색상 처리
        if COLOR_MODE == 0:

            frame = raw_frame.copy()

        else:

            frame = cv2.cvtColor(
                raw_frame,
                cv2.COLOR_RGB2BGR
            )

        h, w = frame.shape[:2]

        # MediaPipe RGB 입력
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        rgb_frame = np.ascontiguousarray(rgb_frame)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(
            (time.monotonic() - start_time) * 1000
        )

        results = detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        # [추가] 이번 프레임의 작업 지점 (없으면 None)
        target = None

        # =================================================
        # 손 검출
        # =================================================

        if results.hand_landmarks:

            hand_landmarks = results.hand_landmarks[0]

            points = []

            for lm in hand_landmarks:

                x = int(lm.x * w)
                y = int(lm.y * h)

                points.append((x, y))

            # 랜드마크는 항상 표시
            draw_hand_landmarks(
                frame,
                points
            )

            # 손 크기
            p0 = np.array(
                points[0],
                dtype=np.float32
            )

            p9 = np.array(
                points[9],
                dtype=np.float32
            )

            hand_scale = np.linalg.norm(p9 - p0)

            # 엄지와 검지 끝 사이 거리
            p4 = np.array(
                points[4],
                dtype=np.float32
            )

            p8 = np.array(
                points[8],
                dtype=np.float32
            )

            pinch_dist = np.linalg.norm(p8 - p4)

            if hand_scale > 1e-6:

                pinch_ratio = pinch_dist / hand_scale

                # 핀치 상태 판정
                if is_pinching:

                    if pinch_ratio > PINCH_RELEASE_RATIO:
                        is_pinching = False

                else:

                    if pinch_ratio < PINCH_ENGAGE_RATIO:
                        is_pinching = True

                # 상태 표시
                cv2.putText(
                    frame,
                    f"Pinch Ratio: {pinch_ratio:.3f}",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2
                )

                status = (
                    "PINCHING"
                    if is_pinching
                    else "OPEN"
                )

                status_color = (
                    (0, 255, 0)
                    if is_pinching
                    else (255, 255, 255)
                )

                cv2.putText(
                    frame,
                    status,
                    (15, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    status_color,
                    2
                )

                # 핀치 상태에서만 조명 시각화
                if is_pinching:

                    target = draw_pinch_visualization(
                        frame,
                        points,
                        hand_scale
                    )

        else:

            is_pinching = False

            cv2.putText(
                frame,
                "NO HAND",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        # [추가] 작업 지점을 C 제어 프로세스로 전송
        if target is not None:
            send_target(True, target[0], target[1], w, h, timestamp_ms)
        else:
            send_target(False, 0.0, 0.0, w, h, timestamp_ms)

        # =================================================
        # 화면 출력
        # =================================================

        cv2.imshow(
            "Dynamic Shadowless Light",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        # C 키로 색상 모드 변경
        if key == ord('c'):

            COLOR_MODE = 1 - COLOR_MODE

            print("COLOR MODE:", COLOR_MODE)


finally:

    detector.close()
    ctrl_sock.close()
    picam2.stop()
    cv2.destroyAllWindows()

    print("Program terminated.")
