"""카메라 -> 손 추적 -> 출력 다듬기 -> C 제어기로 전송. 추적기를 골라서 쓴다.

    python run_camera.py                              # 기본: MediaPipe 랜드마크로 따라가기(roi) + 출력 다듬기, Pi 카메라 -> C
    python run_camera.py --tracker fpn                # 팀 릴리즈 모델 (YOLO NCNN + FPN SimCC)
    python run_camera.py --tracker hybrid             # MediaPipe 랜드마크 + 6점 모델 넘겨받기
    python run_camera.py --source 0 --show --mirror --no-send   # PC 웹캠으로 화면만 보기
    python run_camera.py --tracker mediapipe          # MediaPipe 그대로 (비교용)
    python run_camera.py --source video.mp4 --show    # 녹화 영상

--source picam (기본, Raspberry Pi 카메라) | 웹캠 번호 | 영상 파일
보내는 좌표는 좌우 반전하지 않은 원본 영상 기준 (화면 표시만 반전 가능: --mirror).
"""
import argparse
import sys
import pathlib
import time

import cv2
import numpy as np

from hand_tracker import make_tracker

sys.path.insert(0, ".")
# C 쪽으로 보내는 코드는 lamp_control/ai_bridge/send.py 하나만 둔다
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "lamp_control" / "ai_bridge"))


def open_source(src, w, h):
    if src == "picam":
        from picamera2 import Picamera2
        cam = Picamera2()
        # 센서 전체 화각을 쓰는 모드를 고른다. 그냥 두면 출력 크기에 가까운 모드(IMX708 1536x864)를 고르는데,
        # 그 모드는 센서 가운데 2/3만 읽어서 화각이 좁아지고 손이 쉽게 화면을 넘친다.
        # 가로세로 비율도 센서(16:9)와 같아야 위아래·좌우가 잘리지 않는다 (C의 fovy_deg는 전체 세로 화각 기준).
        full = max(cam.sensor_modes, key=lambda m: (m["crop_limits"][2] * m["crop_limits"][3], m["fps"]))
        fw, fh = full["size"]
        if abs(w / h - fw / fh) > 0.02:
            print(f"[camera] {w}x{h}는 센서 비율({fw}x{fh})과 달라 화각이 잘림. 640x{round(640 * fh / fw)} 권장")
        # 'RGB888'은 메모리에 B, G, R 순서로 놓임 -> 아래에서 RGB로 바꿈
        cam.configure(cam.create_preview_configuration(main={"size": (w, h), "format": "RGB888"},
                                                       sensor={"output_size": (fw, fh), "bit_depth": full["bit_depth"]}))
        print(f"[camera] 센서 모드 {fw}x{fh} ({full['fps']:.0f}fps, 전체 화각), 출력 {w}x{h}")
        cam.start()
        time.sleep(1.0)

        def read():
            t = time.monotonic()
            bgr = cam.capture_array()
            return t, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return read, cam.stop
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if src.isdigit():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

    def read():
        t = time.monotonic()
        ok, bgr = cap.read()
        if not ok:
            return t, None
        if bgr.shape[1] != w or bgr.shape[0] != h:
            bgr = cv2.resize(bgr, (w, h))
        return t, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return read, cap.release


def draw(bgr, hands, info):
    for hd in hands:
        p = np.array([q[:2] for q in hd["points"]])
        for a, b in [(0, 5), (5, 9), (9, 13), (13, 17), (0, 17), (0, 1), (1, 2), (2, 3), (3, 4),
                     (5, 6), (6, 7), (7, 8), (9, 10), (10, 11), (11, 12), (13, 14), (14, 15), (15, 16),
                     (17, 18), (18, 19), (19, 20)]:
            cv2.line(bgr, tuple(map(int, p[a])), tuple(map(int, p[b])), (0, 200, 255), 2)
        for i in (0, 4, 5, 8, 9, 17):
            cv2.circle(bgr, tuple(map(int, p[i])), 5, (0, 255, 0), -1)
    cv2.putText(bgr, info, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return bgr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracker", choices=["mediapipe", "roi", "kp6", "hybrid", "fpn"], default="roi",
                    help="hybrid: 평소 roi(MediaPipe 랜드마크), 놓치면 같은 프레임에서 kp6가 넘겨받음")
    ap.add_argument("--fallback-presence", type=float, default=0.3)
    ap.add_argument("--model", default="models/hand_landmarker.task")
    ap.add_argument("--kp6", default="models/kp6v4.onnx")
    ap.add_argument("--presence", type=float, default=0.3, help="roi/kp6: 이보다 낮으면 놓친 것으로")
    ap.add_argument("--source", default="picam")
    ap.add_argument("--size", default=None, help="기본: Pi 카메라 640x360(센서 16:9 전체 화각), 그 외 640x480")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--mirror", action="store_true", help="화면 표시만 좌우 반전")
    ap.add_argument("--no-send", action="store_true")
    ap.add_argument("--raw", action="store_true",
                    help="출력 다듬기 끄기 (기본은 켬: 이상한 뼈대 거르기 + 짧은 끊김 0.17초 메우기 + 떨림 필터)")
    ap.add_argument("--smooth", action="store_true", help=argparse.SUPPRESS)   # 예전 옵션 (이제 기본)
    ap.add_argument("--snap-dir", default="", help="표시 화면을 이 폴더에 주기적으로 저장")
    ap.add_argument("--record", default="", help="표시 화면을 이 mp4로 녹화 (+ 같은 이름_raw.mp4에 원본)")
    ap.add_argument("--snap-every", type=float, default=1.0, help="저장 간격(초)")
    a = ap.parse_args()
    w, h = map(int, (a.size or ("640x360" if a.source == "picam" else "640x480")).split("x"))

    def build(kind, presence):
        if kind == "fpn":
            from yolo_fpn import YoloFpnTracker   # 팀 릴리즈 webcam-hand-tracking-v1.0 (YOLO NCNN + FPN SimCC)
            return YoloFpnTracker()
        if kind == "mediapipe":
            return make_tracker("mediapipe", a.model)
        if kind == "roi":
            return make_tracker("roi", a.model, presence_min=presence)
        if kind == "hybrid":
            return make_tracker("roi", a.model, presence_min=presence, fallback="kp6:" + a.kp6,
                                fallback_presence=a.fallback_presence)
        return make_tracker("roi", a.model, presence_min=presence, landmark="kp6:" + a.kp6)

    kind, presence = a.tracker, a.presence
    tr = build(kind, presence)
    tx = None
    if not a.no_send:
        try:
            from send import VisionSender
            tx = VisionSender()
        except (OSError, AttributeError) as e:          # Windows는 unix datagram 소켓이 없음
            print("send disabled:", e)

    from postproc import PostProcessor
    post = PostProcessor(width=w)
    t_snap = 0.0
    rec = None
    read, close = open_source(a.source, w, h)
    n, t_last, fps = 0, time.monotonic(), 0.0
    try:
        while True:
            t_cap, rgb = read()
            if rgb is None:
                break
            t0 = time.perf_counter()
            hands = tr.process(rgb, int(t_cap * 1000))
            if not a.raw:
                hands = post(hands, t_cap)
            ms = (time.perf_counter() - t0) * 1000
            if tx:
                tx.send(t_cap, w, h, hands)
            n += 1
            if time.monotonic() - t_last > 1.0:
                fps = n / (time.monotonic() - t_last)
                n, t_last = 0, time.monotonic()
            if a.show:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                src = getattr(tr, "source", "")
                if a.mirror:
                    bgr = bgr[:, ::-1].copy()
                    hands_draw = [dict(hd, points=[(w - 1 - x, y, z) for x, y, z in hd["points"]]) for hd in hands]
                else:
                    hands_draw = hands
                pr = "" if kind in ("mediapipe", "fpn") else f" p>={presence}"
                flag = ""
                if hands:
                    flag = " hold" if hands[0].get("hold") else (" coarse" if hands[0].get("coarse") else "")
                bgr = draw(bgr, hands_draw, f"{kind}{pr} {'HAND' if hands else '-'} {src}{flag} {ms:.0f}ms {fps:.0f}fps")
                cv2.putText(bgr, "1 mediapipe  2 roi  3 kp6  4 hybrid  5 fpn  p presence  q quit", (8, h - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.imshow("hands", bgr)
                if a.record:
                    if rec is None:
                        pathlib.Path(a.record).parent.mkdir(parents=True, exist_ok=True)
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        rec = (cv2.VideoWriter(a.record, fourcc, 30, (bgr.shape[1], bgr.shape[0])),
                               cv2.VideoWriter(a.record.replace(".mp4", "_raw.mp4"), fourcc, 30, (w, h)))
                    rec[0].write(bgr)
                    rec[1].write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    cv2.circle(bgr, (w - 18, 18), 7, (0, 0, 255), -1)
                if a.snap_dir and time.monotonic() - t_snap >= a.snap_every:
                    t_snap = time.monotonic()
                    pathlib.Path(a.snap_dir).mkdir(parents=True, exist_ok=True)
                    stem = pathlib.Path(a.snap_dir) / time.strftime("%H%M%S")
                    cv2.imwrite(f"{stem}.jpg", bgr)
                    cv2.imwrite(f"{stem}_raw.jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))   # 표시 없는 원본 (다시 평가용)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                new = {ord("1"): "mediapipe", ord("2"): "roi", ord("3"): "kp6", ord("4"): "hybrid", ord("5"): "fpn"}.get(key)
                if key == ord("p"):
                    presence = {0.5: 0.3, 0.3: 0.1, 0.1: 0.03, 0.03: 0.5}.get(presence, 0.5)
                    new = kind
                if new:
                    kind = new
                    tr = build(kind, presence)
                    post.reset()
    finally:
        if rec is not None:
            rec[0].release()
            rec[1].release()
            print(f"saved {a.record}", flush=True)
        close()


if __name__ == "__main__":
    main()
