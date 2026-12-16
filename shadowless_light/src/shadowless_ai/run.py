from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np

from shadowless_ai.backends.base import HandDetectorBackend
from shadowless_ai.camera import CameraSource, LatestWebcam, OpenCVCameraSource, PiCamera2Source
from shadowless_ai.observation import (
    CAMERA_FOVY_DEG,
    PALM_IN_VIEW_MIN,
    palm_distance_mm,
    palm_points_in_view,
    radial_thumb_axis_camera,
)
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
    *,
    filter_on: bool = True,
    raw_dist_mm: float | None = None,
    palm_cropped: bool = False,
    axis_cam: np.ndarray | None = None,
) -> np.ndarray:
    frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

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
        cv2.circle(frame, (tx, ty), 10, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (tx, ty), 15, (255, 255, 255), 2, cv2.LINE_AA)
        if axis_cam is not None:
            tip = (tx + round(65 * float(axis_cam[0])), ty + round(65 * float(axis_cam[1])))
            cv2.arrowedLine(frame, (tx, ty), tip, (255, 220, 10), 3, cv2.LINE_AA, tipLength=.25)

    if preview_flip:
        frame = cv2.flip(frame, 1)

    state_color = (0, 255, 0) if out.state == "TRACKING" else (0, 0, 255)
    cv2.putText(frame, f"{out.state} | {fps:.1f} FPS | {backend_name}",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, state_color, 2)
    mode_tag = out.detection.source_tag if out.detection is not None and out.detection.source_tag else backend_name
    dist_txt = "?" if raw_dist_mm is None else f"{raw_dist_mm:.0f}mm"
    crop_txt = " cropped" if palm_cropped else ""
    cv2.putText(frame, f"mode={mode_tag} | filter={'ON' if filter_on else 'OFF'} [f] | d~{dist_txt}{crop_txt}",
                (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 255, 180), 2)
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
        pads = (0.0, 0.5, 1.0) if args.mp_pad else (0.0,)
        return MediaPipeHandBackend(
            pose,
            name="mp_padded" if args.mp_pad else "mp",
            min_detection_confidence=args.det_conf,
            min_presence_confidence=args.pose_conf,
            pad_ratios=pads,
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
                        help="Stage-2 pose model (.onnx for SimCC/Joint-3D, .tflite/.task for MediaPipe)")
    parser.add_argument("--det-imgsz", type=int, default=256)
    parser.add_argument("--det-conf", type=float, default=0.30)
    parser.add_argument("--det-threads", type=int, help="CPU NCNN threads for Stage-1 detector")
    parser.add_argument("--pose-imgsz", type=int, default=192)
    parser.add_argument("--pose-conf", type=float, default=0.30, help="MediaPipe presence threshold")
    parser.add_argument("--pose-threads", type=int, default=4, help="CPU threads for Stage-2 pose")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--align", action="store_true", help="Rotate ONNX pose crop along wrist->middle-MCP")
    parser.add_argument("--smooth-rotation", action="store_true", help="Smooth aligned ROI angle only")
    parser.add_argument("--mp-pad", action="store_true", help="Multi-scale padding for standalone MediaPipe")

    parser.add_argument("--hand-scale", type=float, default=1.0)
    parser.add_argument("--no-filter", action="store_true", help="Start without One Euro smoothing")
    parser.add_argument("--no-postproc", action="store_true",
                        help="Skip bone-ratio gate, short-gap hold and One Euro clean-up for 3D models")
    parser.add_argument("--socket-path", type=str, default="/tmp/shadowless_light.sock")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--preview-flip", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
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
    return args


def _uses_3d_postproc(args: argparse.Namespace, backend: HandDetectorBackend) -> bool:
    return (args.pose.suffix.lower() in (".tflite", ".task")
            or getattr(backend, "has_joint_depth", False))


def main() -> None:
    args = parse_args()
    backend = build_backend(args)
    camera = build_camera(args)
    if args.smooth_rotation:
        backend.toggle_rotation()
    tracker = HybridTargetTracker()
    postproc = None
    if _uses_3d_postproc(args, backend) and not args.no_postproc:
        from shadowless_ai.postproc import PostProcessor
        postproc = PostProcessor(smooth=not args.no_filter)
        tracker.smooth_kpts_enabled = False
    else:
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
                time.sleep(0.005)
                continue

            t_capture = getattr(camera, "last_capture_sec", None) or time.monotonic()
            ts_ms = int((t_capture - start_t) * 1000)
            detections = backend.detect(frame_rgb)
            now = time.monotonic()
            stale = args.source == "picam" and now - t_capture >= 0.3
            if stale:
                detections = []
            if postproc is not None:
                detections = postproc(detections, t_capture)
            out = tracker.update(frame_rgb, detections, now)

            h, w = frame_rgb.shape[:2]
            live = out.valid and not stale and out.target_xy is not None and out.detection is not None
            raw_dist = None
            axis_cam = None
            cropped = False
            if live:
                focal = h / (2.0 * math.tan(math.radians(CAMERA_FOVY_DEG) / 2.0))
                raw_dist = palm_distance_mm(out.detection, focal, args.hand_scale)
                cropped = palm_points_in_view(out.detection, w, h) < PALM_IN_VIEW_MIN
                axis_cam = radial_thumb_axis_camera(out.detection)
            sender.send_observation(
                valid=live,
                target_xy=out.target_xy if live else None,
                width=w,
                height=h,
                raw_distance_mm=raw_dist,
                palm_cropped=cropped,
                axis_cam=axis_cam,
                timestamp_ms=ts_ms,
            )

            dt = max(1e-4, now - prev_t)
            prev_t = now
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema == 0.0 else 0.9 * fps_ema + 0.1 * inst_fps
            frame_count += 1

            if args.headless:
                if frame_count % 30 == 0:
                    print(f"[{out.state:<8}] fps={fps_ema:5.1f} valid={int(live)}")
            else:
                filter_on = postproc.smooth_enabled if postproc is not None else tracker.smooth_kpts_enabled
                vis = draw_hud(
                    frame_rgb,
                    out,
                    fps_ema,
                    backend.name,
                    args.preview_flip,
                    filter_on=filter_on,
                    raw_dist_mm=raw_dist,
                    palm_cropped=cropped,
                    axis_cam=axis_cam,
                )
                cv2.imshow("Dynamic Shadowless Light", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r") and args.align and hasattr(backend, "toggle_rotation"):
                    backend.toggle_rotation()
                if key == ord("f"):
                    if postproc is not None:
                        postproc.smooth_enabled = not postproc.smooth_enabled
                    else:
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
