from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

import math

from shadowless_ai.backends.base import HandDetectorBackend
from shadowless_ai.camera import CameraSource, LatestWebcam, OpenCVCameraSource, PiCamera2Source
from shadowless_ai.hardware_constants import CAMERA_FOVY_DEG
from shadowless_ai.image_control import (
    PALM_IN_VIEW_MIN,
    ImageController,
    extract_plane_uv,
    light_axis_camera,
    palm_distance_mm,
    palm_points_in_view,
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
    filter_on: bool = True,
    image_ctrl: ImageController | None = None,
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
        if image_ctrl is not None and image_ctrl.light_axis is not None:
            nx, ny, _ = image_ctrl.light_axis
            tip = (tx + round(65 * nx), ty + round(65 * ny))
            cv2.arrowedLine(frame, (tx, ty), tip, (255, 220, 10), 3, cv2.LINE_AA, tipLength=.25)

    if preview_flip:
        frame = cv2.flip(frame, 1)

    state_color = {
        "TRACKING": (0, 255, 0),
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
    if image_ctrl is not None:
        dist = image_ctrl.distance_mm
        label = "?" if dist is None else f"{dist:.0f}"
        align = image_ctrl.align_error_deg
        side = "-" if align is None else f"{align:.0f}deg"
        flags = "".join(f" {name}" for name, on in (("shrink-lock", image_ctrl.shrink_locked),
                                                     ("cropped", image_ctrl.palm_cropped)) if on)
        cv2.putText(frame, f"2D palm ~{label}mm / goal {image_ctrl.target_mm:.0f}mm | "
                    f"{image_ctrl.light_axis_mode} {side}{flags}",
                    (12, 84), cv2.FONT_HERSHEY_SIMPLEX, .52, (180, 255, 180), 2)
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
    if args.backend == "yolo":
        from shadowless_ai.backends.yolo_backend import YOLOHandBackend
        return YOLOHandBackend(
            args.model_path,
            name=f"yolo({args.imgsz})",
            threads=args.yolo_threads,
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device,
        )
    if args.backend == "mediapipe":
        from shadowless_ai.backends.mediapipe_backend import MediaPipeHandBackend
        pads = (0.0, 0.5, 1.0) if args.mp_pad else (0.0,)
        return MediaPipeHandBackend(
            args.model_path,
            name="mp_padded" if args.mp_pad else "mp",
            min_detection_confidence=args.conf,
            min_presence_confidence=args.conf,
            pad_ratios=pads,
        )
    if args.backend == "hybrid":
        from shadowless_ai.backends.hybrid_backend import HybridYOLOMediaPipeBackend
        return HybridYOLOMediaPipeBackend(
            args.model_path,
            args.landmark_model,
            name=f"hybrid({args.imgsz}+mp)",
            imgsz=args.imgsz,
            conf=args.conf,
            presence_threshold=args.mp_presence_conf,
            detector_threads=args.yolo_threads,
            num_threads=args.pose_threads,
            device=args.device,
        )
    if args.backend == "twostage":
        from shadowless_ai.backends.twostage_backend import TwoStageAmodalBackend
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


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dynamic Shadowless Light AI runtime")
    parser.add_argument("--source", choices=["picam", "webcam", "video"], default="picam")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--video-path", type=Path, default=None)
    parser.add_argument("--no-loop", action="store_true")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--swap-rb", action="store_true")
    parser.add_argument("--no-full-fov", action="store_true")

    parser.add_argument("--backend", choices=["yolo", "mediapipe", "hybrid", "twostage"], default="twostage")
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
    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--conf", type=float, help="First detector confidence threshold")
    parser.add_argument("--mp-hybrid", action="store_true",
                        help="Keep the first detector and use MediaPipe landmarks, both thresholds 0.30")
    parser.add_argument("--mp-presence-conf", type=float, help="Hybrid MediaPipe presence threshold")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--mp-pad", action="store_true")

    parser.add_argument("--track-mode", choices=["pinch", "always"], default="always")
    parser.add_argument("--control-owner", choices=["c", "python"], default="c",
                        help="c: send vision observations to shadowless_ctrl (C); python: solve joints in Python")
    parser.add_argument("--hand-scale", type=float, default=1.0)
    parser.add_argument("--light-axis", choices=["normal", "radial", "ulnar", "radial-thumb"],
                        default="radial-thumb")
    parser.add_argument("--target-dist-mm", type=float, default=336.0)
    parser.add_argument("--distance-tolerance-mm", type=float, default=20.0)
    parser.add_argument("--camera-yaw-deg", type=float, default=180.0)
    parser.add_argument("--max-speed-deg-s", type=float, default=45.0)
    parser.add_argument("--no-filter", action="store_true", help="Start without One Euro smoothing")
    parser.add_argument("--no-postproc", action="store_true",
                        help="Skip bone-ratio gate, short-gap hold and One Euro clean-up for 3D models")
    parser.add_argument("--socket-path", type=str, default="/tmp/shadowless_light.sock")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--align", action="store_true", help="Use wrist-to-middle rotation for aligned pose models")
    parser.add_argument("--preview-flip", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--smooth-rotation", action="store_true", help="Smooth aligned ROI angle only")
    parser.add_argument("--sync-webcam", action="store_true", help="Capture on the inference thread")
    parser.add_argument("--yolo-threads", type=int, help="CPU NCNN detector threads (yolo/twostage/hybrid)")
    parser.add_argument("--pose-threads", type=int, default=4, help="CPU threads for the second stage")
    args = parser.parse_args(argv)
    if args.mp_hybrid:
        args.backend = "hybrid"
        args.smooth_rotation = False
        args.align = False
    if args.conf is None:
        args.conf = .30 if args.mp_hybrid else .25
    if args.mp_presence_conf is None:
        args.mp_presence_conf = .30 if args.mp_hybrid else .45
    if not (0 <= args.conf <= 1 and 0 <= args.mp_presence_conf <= 1):
        parser.error("Confidence thresholds must be in [0, 1]")
    for value in (args.target_dist_mm, args.distance_tolerance_mm, args.hand_scale, args.max_speed_deg_s):
        if not np.isfinite(value) or value <= 0:
            parser.error("Distance, tolerance, hand scale and speed must be positive and finite")
    if args.pose_threads < 1 or (args.yolo_threads is not None and args.yolo_threads < 1):
        parser.error("Thread counts must be positive")
    if args.yolo_threads and args.backend not in ("twostage", "yolo", "hybrid"):
        parser.error("--yolo-threads requires yolo, hybrid or twostage")
    if args.smooth_rotation and not (args.backend == "twostage" and args.align):
        parser.error("--smooth-rotation requires --backend twostage --align")

    return args


def main() -> None:
    args = parse_args()
    backend = build_backend(args)
    camera = build_camera(args)
    if args.smooth_rotation:
        backend.toggle_rotation()
    tracker = HybridTargetTracker(track_mode=args.track_mode)
    postproc = None
    if (args.backend in ("mediapipe", "hybrid") or getattr(backend, "has_joint_depth", False)) and not args.no_postproc:
        from shadowless_ai.postproc import PostProcessor
        postproc = PostProcessor(smooth=not args.no_filter)
        # PostProcessor owns smoothing; keep tracker's filter off to avoid stacking two filters.
        tracker.smooth_kpts_enabled = False
    else:
        tracker.smooth_kpts_enabled = not args.no_filter

    image_ctrl = None
    if args.control_owner == "python":
        image_ctrl = ImageController(
            target_mm=args.target_dist_mm,
            tolerance_mm=args.distance_tolerance_mm,
            hand_scale=args.hand_scale,
            speed_deg_s=args.max_speed_deg_s,
            camera_yaw_deg=args.camera_yaw_deg,
            light_axis=args.light_axis,
        )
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
            if image_ctrl is not None:
                active, angles = image_ctrl.step(
                    out.target_xy if out.valid and not stale else None,
                    out.detection, w, h, now,
                )
                sender.send_joints(active, angles, ts_ms)
            else:
                live = out.valid and not stale and out.target_xy is not None and out.detection is not None
                raw_dist = None
                axis_cam = None
                plane_uv = None
                cropped = False
                if live:
                    focal = h / (2.0 * math.tan(math.radians(CAMERA_FOVY_DEG) / 2.0))
                    raw_dist = palm_distance_mm(out.detection, focal, args.hand_scale)
                    cropped = palm_points_in_view(out.detection, w, h) < PALM_IN_VIEW_MIN
                    axis_cam = light_axis_camera(out.detection, args.light_axis)
                    if axis_cam is None:
                        plane_uv = extract_plane_uv(out.detection, args.light_axis)
                sender.send_observation(
                    valid=live,
                    target_xy=out.target_xy if live else None,
                    width=w,
                    height=h,
                    raw_distance_mm=raw_dist,
                    palm_cropped=cropped,
                    handedness=out.detection.handedness if live else None,
                    axis_cam=axis_cam,
                    plane_uv=plane_uv,
                    timestamp_ms=ts_ms,
                )

            dt = max(1e-4, now - prev_t)
            prev_t = now
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema == 0.0 else 0.9 * fps_ema + 0.1 * inst_fps
            frame_count += 1

            if args.headless:
                if frame_count % 30 == 0:
                    print(f"[{out.state:<8}] fps={fps_ema:5.1f} valid={int(out.valid)}")
            else:
                filter_on = postproc.smooth_enabled if postproc is not None else tracker.smooth_kpts_enabled
                vis = draw_hud(
                    frame_rgb,
                    out,
                    fps_ema,
                    backend.name,
                    args.preview_flip,
                    filter_on=filter_on,
                    image_ctrl=image_ctrl,
                )
                cv2.imshow("Dynamic Shadowless Light", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r") and args.backend == "twostage" and args.align:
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
