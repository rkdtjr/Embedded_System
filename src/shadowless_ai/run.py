from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np

from shadowless_ai.backends.base import HandDetection, HandDetectorBackend
from shadowless_ai.camera import CameraSource, LatestWebcam, OpenCVCameraSource, PiCamera2Source
from shadowless_ai.geometry import estimate_target
from shadowless_ai.observation import (
    CAMERA_FOVY_DEG,
    PALM_IN_VIEW_MIN,
    palm_distance_mm,
    palm_points_in_view,
    radial_thumb_axis_camera,
)
from shadowless_ai.postproc import PostProcessor
from shadowless_ai.socket_tx import ControlSocketSender

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def _clean_mode_label(det: HandDetection | None, backend_name: str) -> str:
    if det is None:
        return "--"
    tag = (det.source_tag or "").strip()
    if not tag:
        return "MediaPipe" if backend_name == "mp" else backend_name.split("|")[0].strip()
    if tag == "Joint-3D track":
        return "Pose Track"
    if tag == "Joint-3D":
        return "Detect + Pose"
    if "hold" in tag:
        return "Hold"
    return tag


def draw_hud(
    frame_rgb: np.ndarray,
    det: HandDetection | None,
    target_xy: np.ndarray | None,
    tracking: bool,
    fps: float,
    backend_name: str,
    preview_flip: bool,
    *,
    raw_dist_mm: float | None = None,
    palm_cropped: bool = False,
    axis_cam: np.ndarray | None = None,
) -> np.ndarray:
    frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

    if det is not None:
        bx = det.bbox_xyxy.astype(int)
        cv2.rectangle(frame, (bx[0], bx[1]), (bx[2], bx[3]), (225, 185, 85), 1, cv2.LINE_AA)
        if det.landmarks_px is not None:
            pts = det.landmarks_px.astype(int)
            kconf = det.landmarks_conf
            vis = (kconf >= 0.5) if kconf is not None else np.ones(len(pts), dtype=bool)
            for s, e in HAND_CONNECTIONS:
                if vis[s] and vis[e]:
                    cv2.line(frame, tuple(pts[s]), tuple(pts[e]), (110, 220, 130), 2, cv2.LINE_AA)
                elif vis[s] or vis[e]:
                    cv2.line(frame, tuple(pts[s]), tuple(pts[e]), (155, 155, 155), 1, cv2.LINE_AA)
            for idx, pt in enumerate(pts):
                if vis[idx]:
                    cv2.circle(frame, tuple(pt), 3, (245, 245, 245), -1, cv2.LINE_AA)
                    cv2.circle(frame, tuple(pt), 3, (70, 150, 90), 1, cv2.LINE_AA)

    if tracking and target_xy is not None:
        tx, ty = int(round(float(target_xy[0]))), int(round(float(target_xy[1])))
        cv2.circle(frame, (tx, ty), 6, (65, 85, 240), -1, cv2.LINE_AA)
        cv2.circle(frame, (tx, ty), 11, (250, 250, 250), 1, cv2.LINE_AA)
        if axis_cam is not None:
            tip = (tx + round(60 * float(axis_cam[0])), ty + round(60 * float(axis_cam[1])))
            cv2.arrowedLine(frame, (tx, ty), tip, (70, 210, 255), 2, cv2.LINE_AA, tipLength=0.25)

    if preview_flip:
        frame = cv2.flip(frame, 1)

    h = frame.shape[0]
    panel_w = 248
    panel = np.full((h, panel_w, 3), (248, 249, 250), dtype=np.uint8)
    cv2.line(panel, (0, 0), (0, h), (218, 222, 228), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    ink = (30, 34, 40)
    muted = (128, 134, 145)
    divider = (228, 232, 238)

    state_txt = "TRACKING" if tracking else "HOLD"
    state_dot = (75, 175, 65) if tracking else (65, 75, 220)
    cv2.circle(panel, (24, 34), 6, state_dot, -1, cv2.LINE_AA)
    cv2.putText(panel, state_txt, (40, 40), font, 0.62, ink, 2, cv2.LINE_AA)
    cv2.line(panel, (20, 58), (panel_w - 20, 58), divider, 1)

    dist_val = "--" if raw_dist_mm is None else f"{raw_dist_mm:.0f} mm" + (" (crop)" if palm_cropped else "")
    tgt_val = "--" if not (tracking and target_xy is not None) else f"{int(round(float(target_xy[0])))}, {int(round(float(target_xy[1])))}"
    rows: list[tuple[str, str]] = [
        ("FPS", f"{fps:.1f}"),
        ("MODE", _clean_mode_label(det, backend_name)),
        ("DIST", dist_val),
        ("TARGET", tgt_val),
    ]
    y = 104
    for key, val in rows:
        cv2.putText(panel, key, (20, y), font, 0.46, muted, 1, cv2.LINE_AA)
        (vw, _), _ = cv2.getTextSize(val, font, 0.52, 1)
        cv2.putText(panel, val, (panel_w - 20 - vw, y), font, 0.52, ink, 1, cv2.LINE_AA)
        y += 46

    return np.hstack((frame, panel))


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
        return LatestWebcam(cam)
    raise ValueError(f"Unknown source: {args.source}")


def build_backend(args: argparse.Namespace) -> HandDetectorBackend:
    """Assemble Stage-1 detector and Stage-2 pose estimator directly from model paths."""
    pose: Path = args.pose
    suffix = pose.suffix.lower()
    if args.detector is None:
        if suffix != ".task":
            raise ValueError("Standalone pose without --detector requires a MediaPipe .task model")
        from shadowless_ai.backends.mediapipe_backend import MediaPipeHandBackend
        return MediaPipeHandBackend(
            pose,
            name="mp",
            min_detection_confidence=args.det_conf,
            min_presence_confidence=args.pose_conf,
            video_mode=not args.mp_image,
        )
    if suffix in (".tflite", ".task"):
        from shadowless_ai.backends.hybrid_backend import HybridYOLOMediaPipeBackend
        return HybridYOLOMediaPipeBackend(
            args.detector,
            pose,
            name=f"det({args.det_imgsz})+mp",
            imgsz=args.det_imgsz,
            conf=args.det_conf,
            presence_threshold=args.pose_conf,
            detector_threads=args.det_threads,
            num_threads=args.pose_threads,
            device=args.device,
        )
    if suffix == ".onnx":
        from shadowless_ai.backends.twostage_backend import TwoStageAmodalBackend
        return TwoStageAmodalBackend(
            args.detector,
            pose,
            name=f"det({args.det_imgsz})+pose({args.pose_imgsz})",
            det_imgsz=args.det_imgsz,
            pose_imgsz=args.pose_imgsz,
            align=args.align,
            det_interval=args.det_interval,
            detector_threads=args.det_threads,
            pose_threads=args.pose_threads,
            conf=args.det_conf,
            device=args.device,
        )
    raise ValueError(f"Unsupported pose model suffix: {pose}")


def _optional_path(value: str) -> Path | None:
    return None if value.lower() == "none" else Path(value)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dynamic Shadowless Light AI vision runtime")
    parser.add_argument("--source", choices=["picam", "webcam"], default="picam")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--swap-rb", action="store_true")
    parser.add_argument("--no-full-fov", action="store_true")

    # Stage 1 (hand detector) & Stage 2 (pose estimator) chosen independently
    parser.add_argument("--detector", type=_optional_path, default=None,
                        help="Stage-1 YOLO detector path (omit or 'none' for standalone MediaPipe .task)")
    parser.add_argument("--pose", type=Path, required=True,
                        help="Stage-2 pose model (.onnx Joint-3D, .tflite/.task MediaPipe)")
    parser.add_argument("--det-imgsz", type=int, default=320)
    parser.add_argument("--det-conf", type=float, default=0.30)
    parser.add_argument("--det-threads", type=int, help="CPU NCNN threads for Stage-1 detector")
    parser.add_argument("--pose-imgsz", type=int, default=192)
    parser.add_argument("--pose-conf", type=float, default=0.30, help="MediaPipe presence threshold")
    parser.add_argument("--pose-threads", type=int, default=4, help="CPU threads for Stage-2 pose")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--align", action="store_true", help="Rotate ONNX pose crop along wrist->middle-MCP")
    parser.add_argument("--smooth-rotation", action="store_true", help="Smooth aligned ROI angle only")
    parser.add_argument("--det-interval", type=int, default=None,
                        help="Run Stage-1 detector every N frames while Stage-2 ROI tracking holds (default 6 for ONNX, 1=every frame)")
    parser.add_argument("--mp-image", action="store_true",
                        help="Use stateless MediaPipe IMAGE mode instead of VIDEO ROI tracking")

    parser.add_argument("--hand-scale", type=float, default=1.0)
    parser.add_argument("--no-filter", action="store_true", help="Start without One Euro smoothing")
    parser.add_argument("--no-postproc", action="store_true",
                        help="Skip bone-ratio gate, short-gap hold and One Euro clean-up")
    parser.add_argument("--socket-path", type=str, default="/tmp/shadowless_light.sock")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--preview-flip", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--perf-log", type=Path, default=None,
                        help="Optional CSV path for per-frame latency and FPS logging")
    args = parser.parse_args(argv)

    suffix = args.pose.suffix.lower()
    if args.detector is None and suffix != ".task":
        parser.error("Without --detector, --pose must be a MediaPipe .task file")
    if args.detector is not None and suffix not in (".onnx", ".tflite", ".task"):
        parser.error("--pose must end with .onnx, .tflite, or .task")
    if not (0 <= args.det_conf <= 1 and 0 <= args.pose_conf <= 1):
        parser.error("Confidence thresholds must be in [0, 1]")
    if not np.isfinite(args.hand_scale) or args.hand_scale <= 0:
        parser.error("--hand-scale must be positive and finite")
    if args.pose_threads < 1 or (args.det_threads is not None and args.det_threads < 1):
        parser.error("Thread counts must be positive")
    if args.det_threads is not None and args.detector is None:
        parser.error("--det-threads requires --detector")
    if args.smooth_rotation and not (args.detector is not None and suffix == ".onnx" and args.align):
        parser.error("--smooth-rotation requires --detector with an .onnx --pose and --align")
    if args.det_interval is None:
        args.det_interval = 6 if args.detector is not None and suffix == ".onnx" else 1
    if args.det_interval < 1:
        parser.error("--det-interval must be >= 1")
    if args.det_interval > 1 and not (args.detector is not None and suffix == ".onnx"):
        parser.error("--det-interval > 1 requires --detector with an .onnx --pose")
    return args


def main() -> None:
    args = parse_args()
    backend = build_backend(args)
    camera = build_camera(args)
    if args.smooth_rotation:
        toggle = getattr(backend, "toggle_rotation", None)
        if callable(toggle):
            toggle()
    postproc = None if args.no_postproc else PostProcessor(smooth=not args.no_filter)

    sender = ControlSocketSender(args.socket_path)
    perf_fp = None
    if args.perf_log is not None:
        args.perf_log.parent.mkdir(parents=True, exist_ok=True)
        perf_fp = args.perf_log.open("w", encoding="utf-8", buffering=1)
        perf_fp.write("seq,valid,source_tag,cap_ms,queue_ms,infer_ms,post_ms,vision_ms,frame_dt_ms,fps_inst\n")
    start_t = time.monotonic()
    fps_ema = 0.0
    prev_t = start_t
    frame_count = 0

    try:
        while True:
            ok, frame_rgb = camera.read()
            if not ok or frame_rgb is None:
                time.sleep(0.005)
                continue

            t_read = time.monotonic()
            t_capture = getattr(camera, "last_capture_sec", None) or t_read
            ts_ms = int(round(t_capture * 1000.0))
            detections = backend.detect(frame_rgb)
            t_infer = time.monotonic()
            stale = args.source == "picam" and t_infer - t_capture >= 0.3
            if stale:
                detections = []
            if postproc is not None:
                detections = postproc(detections, t_capture)

            h, w = frame_rgb.shape[:2]
            det = max(detections, key=lambda d: d.score) if detections else None
            est = estimate_target(det) if det is not None and not det.hold else None
            live = est is not None and est.valid and est.target_xy is not None and not stale
            target = est.target_xy if live and est is not None else None
            raw_dist = None
            axis_cam = None
            cropped = False
            if live and det is not None:
                focal = h / (2.0 * math.tan(math.radians(CAMERA_FOVY_DEG) / 2.0))
                raw_dist = palm_distance_mm(det, focal, args.hand_scale)
                cropped = palm_points_in_view(det, w, h) < PALM_IN_VIEW_MIN
                axis_cam = radial_thumb_axis_camera(det)
            sender.send_observation(
                valid=live,
                target_xy=target,
                width=w,
                height=h,
                raw_distance_mm=raw_dist,
                palm_cropped=cropped,
                axis_cam=axis_cam,
                timestamp_ms=ts_ms,
            )
            now = time.monotonic()

            dt = max(1e-4, now - prev_t)
            prev_t = now
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema == 0.0 else 0.9 * fps_ema + 0.1 * inst_fps
            frame_count += 1
            if perf_fp is not None:
                tag = det.source_tag if det is not None and det.source_tag else "none"
                perf_fp.write(
                    f"{frame_count},{int(live)},{tag},{ts_ms},"
                    f"{(t_read - t_capture) * 1000.0:.3f},{(t_infer - t_read) * 1000.0:.3f},"
                    f"{(now - t_infer) * 1000.0:.3f},{(now - t_capture) * 1000.0:.3f},"
                    f"{dt * 1000.0:.3f},{inst_fps:.2f}\n"
                )

            if args.headless:
                if frame_count % 30 == 0:
                    state = "TRACKING" if live else "HOLD"
                    print(f"[{state:<8}] fps={fps_ema:5.1f} valid={int(live)}")
            else:
                vis = draw_hud(
                    frame_rgb,
                    det,
                    target,
                    live,
                    fps_ema,
                    backend.name,
                    args.preview_flip,
                    raw_dist_mm=raw_dist,
                    palm_cropped=cropped,
                    axis_cam=axis_cam,
                )
                cv2.imshow("Dynamic Shadowless Light", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r") and args.align:
                    toggle = getattr(backend, "toggle_rotation", None)
                    if callable(toggle):
                        toggle()
                if key == ord("t"):
                    toggle = getattr(backend, "toggle_tracking", None)
                    if callable(toggle):
                        toggle()
                if key == ord("f") and postproc is not None:
                    postproc.smooth_enabled = not postproc.smooth_enabled

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    finally:
        if perf_fp is not None:
            perf_fp.close()
        backend.close()
        sender.close()
        camera.close()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
