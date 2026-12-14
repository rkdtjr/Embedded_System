import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from benchmarks.dataset import (
    CroppedSample,
    HandSample,
    load_yolo_pose_samples,
    make_closeup_crop,
    make_edge_crop,
)
from shadowless_ai.backends.base import HandDetection, HandDetectorBackend
from shadowless_ai.backends.mediapipe_backend import MediaPipeHandBackend
from shadowless_ai.backends.yolo_backend import YOLOHandBackend

ZOOM_RATIOS = (1.0, 0.85, 0.70, 0.55, 0.40, 0.25)
EDGE_CLIP_FRACS = (0.20, 0.35, 0.50, 0.65)
CLOSEUP_THRESHOLD = 0.55
PCK_NORM_THRESHOLD = 0.15
AMODAL_PCK_THRESHOLD = 0.25


@dataclass(slots=True)
class LevelMetrics:
    ratio: float
    num_samples: int
    mean_visible_kpt_frac: float
    mean_hand_area_ratio: float
    detection_rate: float
    fingertip_pck: float
    amodal_pck: float
    mean_latency_ms: float


@dataclass(slots=True)
class BackendBenchmarkResult:
    backend_name: str
    zoom_levels: list[LevelMetrics]
    edge_small_levels: list[LevelMetrics]
    mDR_zoom: float
    mPCK_zoom: float
    mDR_closeup: float
    mPCK_closeup: float
    mDR_edge_small: float
    mPCK_edge_small: float
    mPCK_amodal: float
    mDR_all: float
    mPCK_all: float
    mean_latency_ms: float


def bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


def best_matching_detection(
    detections: list[HandDetection], gt_bbox: np.ndarray
) -> tuple[HandDetection | None, float]:
    best_det = None
    best_iou = 0.0
    for det in detections:
        iou = bbox_iou(det.bbox_xyxy, gt_bbox)
        if iou > best_iou:
            best_iou = iou
            best_det = det
    return best_det, best_iou


def evaluate_axis(
    backend: HandDetectorBackend,
    samples: list[HandSample],
    images_rgb: list[np.ndarray],
    ratios: tuple[float, ...],
    transform_fn: Callable[[np.ndarray, HandSample, float, np.random.Generator], CroppedSample],
    axis_label: str,
    seed: int,
) -> list[LevelMetrics]:
    levels: list[LevelMetrics] = []

    for ratio_idx, ratio in enumerate(ratios):
        rng = np.random.default_rng(seed + ratio_idx * 1009)
        detected_count = 0
        pck_hits = 0
        pck_eligible = 0
        amodal_hits = 0
        amodal_eligible = 0
        vis_fracs: list[float] = []
        area_ratios: list[float] = []
        latencies_ms: list[float] = []

        for sample, img_rgb in tqdm(
            zip(samples, images_rgb),
            total=len(samples),
            desc=f"{backend.name} {axis_label}={ratio:.2f}",
            leave=False,
        ):
            cropped = transform_fn(img_rgb, sample, ratio, rng)
            vis_fracs.append(cropped.visible_kpt_fraction)
            area_ratios.append(cropped.hand_area_ratio)

            t0 = time.perf_counter()
            detections = backend.detect(cropped.image_rgb)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            best_det, iou = best_matching_detection(detections, cropped.gt_bbox_xyxy)
            is_detected = best_det is not None and iou >= 0.1
            if is_detected:
                detected_count += 1

            tips_visible = bool(cropped.gt_visible[4] and cropped.gt_visible[8])
            if tips_visible:
                pck_eligible += 1
                if is_detected and best_det is not None and best_det.landmarks_px is not None:
                    gt_diag = float(
                        np.hypot(
                            cropped.gt_bbox_xyxy[2] - cropped.gt_bbox_xyxy[0],
                            cropped.gt_bbox_xyxy[3] - cropped.gt_bbox_xyxy[1],
                        )
                    )
                    if gt_diag > 1e-6:
                        err4 = float(
                            np.linalg.norm(
                                best_det.landmarks_px[4] - cropped.gt_keypoints_px[4]
                            )
                        )
                        err8 = float(
                            np.linalg.norm(
                                best_det.landmarks_px[8] - cropped.gt_keypoints_px[8]
                            )
                        )
                        if max(err4, err8) / gt_diag <= PCK_NORM_THRESHOLD:
                            pck_hits += 1

            # Evaluate out-of-frame amodal keypoints (known in full sample, clipped out of crop)
            amodal_mask = sample.visible & (~cropped.gt_visible)
            if amodal_mask.any():
                full_diag = float(
                    np.hypot(
                        sample.bbox_xyxy[2] - sample.bbox_xyxy[0],
                        sample.bbox_xyxy[3] - sample.bbox_xyxy[1],
                    )
                )
                if full_diag > 1e-6:
                    n_amodal = int(amodal_mask.sum())
                    amodal_eligible += n_amodal
                    if is_detected and best_det is not None and best_det.landmarks_px is not None:
                        errs = np.linalg.norm(
                            best_det.landmarks_px[amodal_mask] - cropped.gt_keypoints_px[amodal_mask],
                            axis=1,
                        )
                        amodal_hits += int((errs / full_diag <= AMODAL_PCK_THRESHOLD).sum())

        n = len(samples)
        levels.append(
            LevelMetrics(
                ratio=ratio,
                num_samples=n,
                mean_visible_kpt_frac=float(np.mean(vis_fracs)),
                mean_hand_area_ratio=float(np.mean(area_ratios)),
                detection_rate=detected_count / n if n else 0.0,
                fingertip_pck=pck_hits / pck_eligible if pck_eligible else 0.0,
                amodal_pck=amodal_hits / amodal_eligible if amodal_eligible else 0.0,
                mean_latency_ms=float(np.mean(latencies_ms)),
            )
        )

    return levels


def evaluate_backend(
    backend: HandDetectorBackend,
    samples: list[HandSample],
    images_rgb: list[np.ndarray],
    seed: int = 42,
) -> BackendBenchmarkResult:
    zoom_levels = evaluate_axis(
        backend, samples, images_rgb, ZOOM_RATIOS, make_closeup_crop, "zoom", seed
    )
    edge_levels = evaluate_axis(
        backend,
        samples,
        images_rgb,
        EDGE_CLIP_FRACS,
        make_edge_crop,
        "edge",
        seed + 50000,
    )

    closeup = [m for m in zoom_levels if m.ratio <= CLOSEUP_THRESHOLD + 1e-6]
    all_levels = zoom_levels + edge_levels
    amodal_levels = [m for m in all_levels if m.mean_visible_kpt_frac < 0.99]

    return BackendBenchmarkResult(
        backend_name=backend.name,
        zoom_levels=zoom_levels,
        edge_small_levels=edge_levels,
        mDR_zoom=float(np.mean([m.detection_rate for m in zoom_levels])),
        mPCK_zoom=float(np.mean([m.fingertip_pck for m in zoom_levels])),
        mDR_closeup=float(np.mean([m.detection_rate for m in closeup])),
        mPCK_closeup=float(np.mean([m.fingertip_pck for m in closeup])),
        mDR_edge_small=float(np.mean([m.detection_rate for m in edge_levels])),
        mPCK_edge_small=float(np.mean([m.fingertip_pck for m in edge_levels])),
        mPCK_amodal=float(np.mean([m.amodal_pck for m in amodal_levels])) if amodal_levels else 0.0,
        mDR_all=float(np.mean([m.detection_rate for m in all_levels])),
        mPCK_all=float(np.mean([m.fingertip_pck for m in all_levels])),
        mean_latency_ms=float(np.mean([m.mean_latency_ms for m in all_levels])),
    )


def save_plot(results: list[BackendBenchmarkResult], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))

    for res in results:
        z_ord = sorted(res.zoom_levels, key=lambda m: m.ratio, reverse=True)
        e_ord = sorted(res.edge_small_levels, key=lambda m: m.ratio)

        axes[0, 0].plot(
            [m.ratio for m in z_ord],
            [m.detection_rate * 100.0 for m in z_ord],
            marker="o",
            linewidth=2,
            label=f"{res.backend_name} (mDR@close={res.mDR_closeup*100:.1f}%)",
        )
        axes[0, 1].plot(
            [m.ratio for m in z_ord],
            [m.fingertip_pck * 100.0 for m in z_ord],
            marker="s",
            linewidth=2,
            label=f"{res.backend_name} (mPCK@close={res.mPCK_closeup*100:.1f}%)",
        )
        axes[1, 0].plot(
            [m.ratio for m in e_ord],
            [m.detection_rate * 100.0 for m in e_ord],
            marker="o",
            linewidth=2,
            label=f"{res.backend_name} (mDR@edge={res.mDR_edge_small*100:.1f}%)",
        )
        axes[1, 1].plot(
            [m.ratio for m in e_ord],
            [m.fingertip_pck * 100.0 for m in e_ord],
            marker="s",
            linewidth=2,
            label=f"{res.backend_name} (mPCK@edge={res.mPCK_edge_small*100:.1f}%)",
        )

    configs = [
        (axes[0, 0], "Axis A (@close): Close-up Zoom — Detection Rate", "Crop Ratio (1.0 -> 0.25)", "DR (%)", True),
        (axes[0, 1], "Axis A (@close): Close-up Zoom — Fingertip PCK@0.15", "Crop Ratio (1.0 -> 0.25)", "PCK (%)", True),
        (axes[1, 0], "Axis B (@edge): Edge Clipping — Detection Rate", "Border Clip Fraction (0.20 -> 0.65)", "DR (%)", False),
        (axes[1, 1], "Axis B (@edge): Edge Clipping — Fingertip PCK@0.15", "Border Clip Fraction (0.20 -> 0.65)", "PCK (%)", False),
    ]
    for ax, title, xlabel, ylabel, invert_x in configs:
        if invert_x:
            ax.invert_xaxis()
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_ylim(-2, 105)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def print_summary(results: list[BackendBenchmarkResult]) -> None:
    print("\n=== Dual-Axis Benchmark Summary (mDR / mPCK) ===")
    header = (
        f"{'Backend':<26} | {'mDR@close':>9} | {'mPCK@close':>10} | "
        f"{'mDR@edge':>8} | {'mPCK@edge':>9} | {'mPCK@amod':>9} | {'mDR@all':>7} | {'ms':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.backend_name:<26} | {r.mDR_closeup*100:8.2f}% | {r.mPCK_closeup*100:9.2f}% | "
            f"{r.mDR_edge_small*100:7.2f}% | {r.mPCK_edge_small*100:8.2f}% | "
            f"{r.mPCK_amodal*100:8.2f}% | {r.mDR_all*100:6.2f}% | {r.mean_latency_ms:5.1f}"
        )

    print("\n=== Axis B: Edge + Small Detection Rate (%) ===")
    scales = [m.ratio for m in results[0].edge_small_levels]
    cols = " | ".join(f"s={s:.2f}" for s in scales)
    print(f"{'Backend':<26} | {cols}")
    print("-" * (29 + len(cols)))
    for res in results:
        vals = " | ".join(f"{m.detection_rate*100:5.1f}%" for m in res.edge_small_levels)
        print(f"{res.backend_name:<26} | {vals}")

    vis_info = " | ".join(f"{m.mean_visible_kpt_frac*100:5.1f}%" for m in results[0].edge_small_levels)
    area_info = " | ".join(f"{m.mean_hand_area_ratio*100:5.1f}%" for m in results[0].edge_small_levels)
    print(f"{'[GT visible kpts %]':<26} | {vis_info}")
    print(f"{'[GT hand area / frame %]':<26} | {area_info}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/datasets"))
    parser.add_argument("--model", type=Path, default=Path("data/models/hand_landmarker.task"))
    parser.add_argument("--yolo-model", type=Path, default=Path("data/models/hand_yolov8n.pt"))
    parser.add_argument("--yolo-pose-model", type=Path, default=None)
    parser.add_argument("--pose-imgsz", type=int, default=416)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    samples = load_yolo_pose_samples(args.dataset, split="val", max_samples=args.samples, seed=args.seed)
    images_rgb = [
        cv2.cvtColor(cv2.imread(str(s.image_path)), cv2.COLOR_BGR2RGB)
        for s in samples
    ]
    print(f"Loaded {len(samples)} validation hand samples.")

    backends: list[HandDetectorBackend] = [
        MediaPipeHandBackend(
            args.model,
            name="mp_baseline (conf=0.5)",
            min_detection_confidence=0.5,
            min_presence_confidence=0.5,
            pad_ratios=(0.0,),
        ),
        MediaPipeHandBackend(
            args.model,
            name="mp_padded (0.0->0.5->1.0)",
            min_detection_confidence=0.3,
            min_presence_confidence=0.3,
            pad_ratios=(0.0, 0.5, 1.0),
        ),
        YOLOHandBackend(
            args.yolo_model,
            name="yolo8n_hand (320px)",
            imgsz=320,
            conf=0.25,
            device="cpu",
        ),
        YOLOHandBackend(
            args.yolo_model,
            name="yolo8n_hand (640px)",
            imgsz=640,
            conf=0.25,
            device="cpu",
        ),
    ]
    if args.yolo_pose_model is not None:
        backends.append(
            YOLOHandBackend(
                args.yolo_pose_model,
                name=f"yolo11n_pose ({args.pose_imgsz}px)",
                imgsz=args.pose_imgsz,
                conf=0.25,
                device="cpu",
            )
        )

    results: list[BackendBenchmarkResult] = []
    try:
        for backend in backends:
            results.append(evaluate_backend(backend, samples, images_rgb, seed=args.seed))
    finally:
        for backend in backends:
            backend.close()

    print_summary(results)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "crop_benchmark.json"
    plot_path = args.out_dir / "crop_benchmark.png"
    json_path.write_text(json.dumps([asdict(r) for r in results], indent=2))
    save_plot(results, plot_path)
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved Plot: {plot_path}")


if __name__ == "__main__":
    main()
