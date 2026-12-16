import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from shadowless_ai.backends.base import HandDetectorBackend
from shadowless_ai.backends.hybrid_backend import HybridYOLOMediaPipeBackend
from shadowless_ai.backends.mediapipe_backend import MediaPipeHandBackend
from shadowless_ai.backends.twostage_backend import TwoStageAmodalBackend
from shadowless_ai.backends.yolo_backend import YOLOHandBackend
from shadowless_ai.camera import CameraSource, LatestWebcam, OpenCVCameraSource, PiCamera2Source
from shadowless_ai.socket_tx import ControlSocketSender
from shadowless_ai.tracker import HybridTargetTracker, TrackerOutput

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def draw_hud(
    frame_rgb: np.ndarray,
    out: TrackerOutput,
    fps: float,
    backend_name: str,
    preview_flip: bool,
    filter_on: bool = True,
) -> np.ndarray:
    frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    h, w = frame.shape[:2]

    if out.detection is not None:
        bx = out.detection.bbox_xyxy.astype(int)
        cv2.rectangle(frame, (bx[0], bx[1]), (bx[2], bx[3]), (255, 180, 0), 2)
        if out.detection.landmarks_px is not None:
            pts = out.detection.landmarks_px.astype(int)
            kconf = out.detection.landmarks_conf
            vis = (kconf >= 0.5) if kconf is not None else np.ones(len(pts), dtype=bool)
            for s, e in HAND_CONNECTIONS:
                if vis[s] and vis[e]:
                    cv2.line(frame, tuple(pts[s]), tuple(pts[e]), (0, 255, 0), 2, cv2.LINE_AA)
                elif vis[s] or vis[e]:
                    cv2.line(frame, tuple(pts[s]), tuple(pts[e]), (120, 120, 120), 1, cv2.LINE_AA)
            for idx, pt in enumerate(pts):
                if vis[idx]:
                    cv2.circle(frame, tuple(pt), 4, (255, 100, 0), -1, cv2.LINE_AA)

    if out.valid and out.target_xy is not None:
        tx, ty = int(round(float(out.target_xy[0]))), int(round(float(out.target_xy[1])))
        color = (0, 0, 255) if out.state == "TRACKING" else (0, 165, 255)
        cv2.circle(frame, (tx, ty), 10, color, -1, cv2.LINE_AA)
        cv2.circle(frame, (tx, ty), 15, (255, 255, 255), 2, cv2.LINE_AA)
        if out.light_dir_xy is not None and out.hand_scale > 1.0:
            start = (out.target_xy + out.light_dir_xy * out.hand_scale * 0.8).astype(int)
            cv2.arrowedLine(
                frame, tuple(start), (tx, ty), (0, 255, 100), 3, cv2.LINE_AA, tipLength=0.25
            )

    if preview_flip:
        frame = cv2.flip(frame, 1)

    state_color = {
        "TRACKING": (0, 255, 0),
        "COASTING": (0, 200, 255),
        "IDLE": (220, 220, 220),
        "HOLD": (0, 0, 255),
    }.get(out.state, (255, 255, 255))

    cv2.putText(
        frame,
        f"{out.state} | {fps:.1f} FPS | {backend_name}",
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        state_color,
        2,
    )
    mode_tag = out.detection.source_tag if out.detection is not None and out.detection.source_tag else backend_name
    cv2.putText(
        frame,
        f"pinch={out.pinch_ratio:.2f} | mode={mode_tag} | filter={'ON' if filter_on else 'OFF'} [f]",
        (12, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255) if "MP-S2" in mode_tag else (0, 165, 255),
        2,
    )
    return frame


def build_camera(args: argparse.Namespace) -> CameraSource:
    if args.source == "picam":
        return PiCamera2Source(
            width=args.width,
            height=args.height,
            swap_rb=args.swap_rb,
            full_fov=not args.no_full_fov,
        )
    if args.source == "webcam":
        cam = OpenCVCameraSource(args.camera_index, width=args.width, height=args.height)
        return cam if args.sync_webcam else LatestWebcam(cam)
    if args.source == "video":
        if args.video_path is None:
            raise ValueError("--video-path is required when --source video")
        return OpenCVCameraSource(args.video_path, loop_video=not args.no_loop)
    raise ValueError(f"Unknown source: {args.source}")


def build_backend(args: argparse.Namespace) -> HandDetectorBackend:
    if args.backend == "full-fpn":
        from shadowless_ai.backends.full_fpn import FullFPNBackend
        return FullFPNBackend(args.model_path)
    if args.backend == "yolo":
        return YOLOHandBackend(
            args.model_path,
            name=f"yolo({args.imgsz})",
            threads=args.yolo_threads,
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device,
        )
    if args.backend == "mediapipe":
        pads = (0.0, 0.5, 1.0) if args.mp_pad else (0.0,)
        return MediaPipeHandBackend(
            args.model_path,
            name="mp_padded" if args.mp_pad else "mp",
            min_detection_confidence=args.conf,
            min_presence_confidence=args.conf,
            pad_ratios=pads,
        )
    if args.backend == "hybrid":
        return HybridYOLOMediaPipeBackend(
            args.model_path,
            args.landmark_model,
            name=f"hybrid({args.imgsz}+mp)",
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device,
        )
    if args.backend == "twostage":
        return TwoStageAmodalBackend(
            args.model_path,
            args.pose_model,
            name=f"2stage({args.imgsz}+{args.pose_imgsz})",
            det_imgsz=args.imgsz,
            pose_imgsz=args.pose_imgsz,
            align=args.align,
            detector_threads=args.yolo_threads,
            pose_threads=args.pose_threads,
            conf=args.conf,
            device=args.device,
        )
    raise ValueError(f"Unknown backend: {args.backend}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamic Shadowless Light AI runtime")
    parser.add_argument("--source", choices=["picam", "webcam", "video"], default="picam")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--video-path", type=Path, default=None)
    parser.add_argument("--no-loop", action="store_true")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--swap-rb", action="store_true")
    parser.add_argument("--no-full-fov", action="store_true")

    parser.add_argument("--backend", choices=["yolo", "mediapipe", "hybrid", "twostage", "full-fpn"], default="yolo")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument(
        "--landmark-model",
        type=Path,
        default=Path("data/models/hand_landmarks_detector.tflite"),
    )
    parser.add_argument(
        "--pose-model",
        type=Path,
        default=Path("data/models/simcc_amodal_192.onnx"),
    )
    parser.add_argument("--pose-imgsz", type=int, default=192)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--mp-pad", action="store_true")

    parser.add_argument("--track-mode", choices=["pinch", "always"], default="pinch")
    parser.add_argument("--coast-ms", type=float, default=300.0)
    parser.add_argument("--no-filter", action="store_true", help="Start without One Euro smoothing")
    parser.add_argument("--socket-path", type=str, default="/tmp/shadowless_light.sock")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--align", action="store_true", help="Use wrist-to-middle rotation for aligned pose models")
    parser.add_argument("--preview-flip", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--smooth-rotation", action="store_true", help="Smooth aligned ROI angle only")
    parser.add_argument("--sync-webcam", action="store_true", help="Capture on the inference thread")
    parser.add_argument("--yolo-threads", type=int, help="CPU NCNN detector threads (yolo/twostage)")
    parser.add_argument("--pose-threads", type=int, default=4, help="CPU threads for the second stage")
    args = parser.parse_args()
    if args.pose_threads < 1 or (args.yolo_threads is not None and args.yolo_threads < 1):
        parser.error("Thread counts must be positive")
    if args.yolo_threads and args.backend not in ("twostage","yolo"):
        parser.error("--yolo-threads requires yolo or twostage")
    if args.smooth_rotation and not (args.backend == "twostage" and args.align):
        parser.error("--smooth-rotation requires --backend twostage --align")

    backend = build_backend(args)
    camera = build_camera(args)
    if args.smooth_rotation:
        backend.toggle_rotation()
    tracker = HybridTargetTracker(
        track_mode=args.track_mode,
        coast_timeout_sec=args.coast_ms / 1000.0,
    )
    tracker.smooth_kpts_enabled = not args.no_filter
    sender = ControlSocketSender(args.socket_path)

    start_t = time.monotonic()
    fps_ema = 0.0
    prev_t = start_t
    frame_count = 0

    try:
        while True:
            ok, frame_rgb = camera.read()
            if not ok or frame_rgb is None:
                if args.source == "video" and args.no_loop:
                    break
                time.sleep(0.005)
                continue

            now = time.monotonic()
            ts_ms = int((now - start_t) * 1000)
            detections = backend.detect(frame_rgb)
            out = tracker.update(frame_rgb, detections, now)

            h, w = frame_rgb.shape[:2]
            if out.valid and out.target_xy is not None:
                sender.send(True, float(out.target_xy[0]), float(out.target_xy[1]), w, h, ts_ms)
            else:
                sender.send(False, 0.0, 0.0, w, h, ts_ms)

            dt = max(1e-4, now - prev_t)
            prev_t = now
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema == 0.0 else 0.9 * fps_ema + 0.1 * inst_fps
            frame_count += 1

            if args.headless:
                if frame_count % 30 == 0:
                    print(f"[{out.state:<8}] fps={fps_ema:5.1f} valid={int(out.valid)}")
            else:
                vis = draw_hud(
                    frame_rgb,
                    out,
                    fps_ema,
                    backend.name,
                    args.preview_flip,
                    filter_on=tracker.smooth_kpts_enabled,
                )
                cv2.imshow("Dynamic Shadowless Light", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r") and args.backend == "twostage" and args.align:
                    backend.toggle_rotation()
                if key == ord("f"):
                    tracker.smooth_kpts_enabled = not tracker.smooth_kpts_enabled

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    finally:
        backend.close()
        sender.close()
        camera.close()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
