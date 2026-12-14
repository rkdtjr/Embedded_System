from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(slots=True)
class HandSample:
    image_path: Path
    bbox_xyxy: np.ndarray
    keypoints_px: np.ndarray
    visible: np.ndarray


@dataclass(slots=True)
class CroppedSample:
    image_rgb: np.ndarray
    gt_bbox_xyxy: np.ndarray
    gt_keypoints_px: np.ndarray
    gt_visible: np.ndarray
    crop_ratio: float
    visible_kpt_fraction: float
    hand_area_ratio: float


def load_yolo_pose_samples(
    dataset_root: Path,
    split: str = "val",
    max_samples: int = 200,
    seed: int = 42,
) -> list[HandSample]:
    """Load single-hand samples from a YOLO pose dataset (21 keypoints)."""
    img_dir = dataset_root / "images" / split
    lbl_dir = dataset_root / "labels" / split

    image_paths = sorted(
        p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    rng = np.random.default_rng(seed)
    rng.shuffle(image_paths)

    samples: list[HandSample] = []
    for img_path in image_paths:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        lines = [ln.strip() for ln in lbl_path.read_text().splitlines() if ln.strip()]
        if len(lines) != 1:
            continue

        parts = [float(x) for x in lines[0].split()]
        if len(parts) < 5 + 21 * 3:
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        cx, cy, bw, bh = parts[1:5]
        x1 = (cx - bw / 2.0) * w
        y1 = (cy - bh / 2.0) * h
        x2 = (cx + bw / 2.0) * w
        y2 = (cy + bh / 2.0) * h

        raw_kpts = np.array(parts[5 : 5 + 21 * 3], dtype=np.float32).reshape(21, 3)
        kpts_px = np.column_stack([raw_kpts[:, 0] * w, raw_kpts[:, 1] * h]).astype(
            np.float32
        )
        vis = raw_kpts[:, 2] > 0

        if vis[4] and vis[8]:
            samples.append(
                HandSample(
                    image_path=img_path,
                    bbox_xyxy=np.array([x1, y1, x2, y2], dtype=np.float32),
                    keypoints_px=kpts_px,
                    visible=vis,
                )
            )
            if len(samples) >= max_samples:
                break

    return samples


def make_closeup_crop(
    image_rgb: np.ndarray,
    sample: HandSample,
    crop_ratio: float,
    rng: np.random.Generator,
) -> CroppedSample:
    """Crop a window of size (crop_ratio * W, crop_ratio * H) anchored near fingertips."""
    h, w = image_rgb.shape[:2]
    if crop_ratio >= 0.999:
        gt_bbox = np.clip(
            sample.bbox_xyxy, [0, 0, 0, 0], [w, h, w, h]
        ).astype(np.float32)
        hand_area = max(0.0, (gt_bbox[2] - gt_bbox[0]) * (gt_bbox[3] - gt_bbox[1]))
        return CroppedSample(
            image_rgb=image_rgb,
            gt_bbox_xyxy=gt_bbox,
            gt_keypoints_px=sample.keypoints_px.copy(),
            gt_visible=sample.visible.copy(),
            crop_ratio=1.0,
            visible_kpt_fraction=float(sample.visible.mean()),
            hand_area_ratio=hand_area / float(w * h),
        )

    crop_w = max(64, int(round(w * crop_ratio)))
    crop_h = max(64, int(round(h * crop_ratio)))

    # Anchor near thumb/index/middle fingertips so wrist/palm naturally clip out at small ratios
    tip_indices = [4, 8, 12]
    valid_tips = [sample.keypoints_px[i] for i in tip_indices if sample.visible[i]]
    anchor = np.mean(valid_tips, axis=0) if valid_tips else (
        (sample.bbox_xyxy[:2] + sample.bbox_xyxy[2:]) / 2.0
    )

    jitter_x = rng.uniform(-0.15, 0.15) * crop_w
    jitter_y = rng.uniform(-0.15, 0.15) * crop_h

    cx = float(anchor[0]) + jitter_x
    cy = float(anchor[1]) + jitter_y

    x0 = int(round(np.clip(cx - crop_w / 2.0, 0, w - crop_w)))
    y0 = int(round(np.clip(cy - crop_h / 2.0, 0, h - crop_h)))
    x1 = x0 + crop_w
    y1 = y0 + crop_h

    cropped_rgb = image_rgb[y0:y1, x0:x1]

    shifted_kpts = sample.keypoints_px - np.array([x0, y0], dtype=np.float32)
    in_bounds = (
        (shifted_kpts[:, 0] >= 0)
        & (shifted_kpts[:, 0] < crop_w)
        & (shifted_kpts[:, 1] >= 0)
        & (shifted_kpts[:, 1] < crop_h)
    )
    new_vis = sample.visible & in_bounds

    gt_bbox = np.array(
        [
            np.clip(sample.bbox_xyxy[0] - x0, 0, crop_w),
            np.clip(sample.bbox_xyxy[1] - y0, 0, crop_h),
            np.clip(sample.bbox_xyxy[2] - x0, 0, crop_w),
            np.clip(sample.bbox_xyxy[3] - y0, 0, crop_h),
        ],
        dtype=np.float32,
    )
    hand_area = max(0.0, (gt_bbox[2] - gt_bbox[0]) * (gt_bbox[3] - gt_bbox[1]))

    return CroppedSample(
        image_rgb=cropped_rgb,
        gt_bbox_xyxy=gt_bbox,
        gt_keypoints_px=shifted_kpts,
        gt_visible=new_vis,
        crop_ratio=crop_ratio,
        visible_kpt_fraction=float(new_vis.mean()),
        hand_area_ratio=hand_area / float(crop_w * crop_h),
    )


def make_edge_crop(
    image_rgb: np.ndarray,
    sample: HandSample,
    clip_frac: float,
    rng: np.random.Generator,
) -> CroppedSample:
    """Crop real image pixels so the hand sits flush against a frame border with `clip_frac` clipped."""
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in sample.bbox_xyxy]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    # Candidate crops pushing the hand onto each border while keeping natural background
    candidates: list[tuple[int, int, int, int]] = [
        (int(round(np.clip(x1 + bw * clip_frac, 0, w - 32))), 0, w, h),  # left border
        (0, 0, int(round(np.clip(x2 - bw * clip_frac, 32, w))), h),      # right border
        (0, int(round(np.clip(y1 + bh * clip_frac, 0, h - 32))), w, h),  # top border
        (0, 0, w, int(round(np.clip(y2 - bh * clip_frac, 32, h)))),      # bottom border
    ]

    valid = [
        c for c in candidates
        if (c[2] - c[0]) >= w * 0.45 and (c[3] - c[1]) >= h * 0.45
    ]
    pool = valid if valid else [max(candidates, key=lambda c: (c[2] - c[0]) * (c[3] - c[1]))]
    cx0, cy0, cx1, cy1 = pool[int(rng.integers(0, len(pool)))]

    cropped_rgb = image_rgb[cy0:cy1, cx0:cx1]
    cw, ch = cx1 - cx0, cy1 - cy0

    shifted_kpts = sample.keypoints_px - np.array([cx0, cy0], dtype=np.float32)
    in_bounds = (
        (shifted_kpts[:, 0] >= 0)
        & (shifted_kpts[:, 0] < cw)
        & (shifted_kpts[:, 1] >= 0)
        & (shifted_kpts[:, 1] < ch)
    )
    new_vis = sample.visible & in_bounds

    gt_bbox = np.array(
        [
            np.clip(x1 - cx0, 0, cw),
            np.clip(y1 - cy0, 0, ch),
            np.clip(x2 - cx0, 0, cw),
            np.clip(y2 - cy0, 0, ch),
        ],
        dtype=np.float32,
    )
    hand_area = max(0.0, (gt_bbox[2] - gt_bbox[0]) * (gt_bbox[3] - gt_bbox[1]))

    return CroppedSample(
        image_rgb=cropped_rgb,
        gt_bbox_xyxy=gt_bbox,
        gt_keypoints_px=shifted_kpts,
        gt_visible=new_vis,
        crop_ratio=clip_frac,
        visible_kpt_fraction=float(new_vis.mean()),
        hand_area_ratio=hand_area / float(cw * ch),
    )
