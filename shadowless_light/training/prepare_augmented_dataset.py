import argparse
import os
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from benchmarks.dataset import HandSample, make_closeup_crop, make_edge_crop

HAND_KEYPOINTS_URL = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/hand-keypoints.zip"
)


def ensure_base_dataset(base_dir: Path) -> None:
    if (base_dir / "images" / "train").exists() and (base_dir / "labels" / "train").exists():
        return
    base_dir.mkdir(parents=True, exist_ok=True)
    zip_path = base_dir / "hand-keypoints.zip"
    if not zip_path.exists():
        print(f"Downloading hand-keypoints dataset to {zip_path}...")
        urllib.request.urlretrieve(HAND_KEYPOINTS_URL, zip_path)
    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(base_dir)


def parse_single_hand_label(lbl_path: Path, img_w: int, img_h: int) -> HandSample | None:
    lines = [ln.strip() for ln in lbl_path.read_text().splitlines() if ln.strip()]
    if len(lines) != 1:
        return None
    parts = [float(x) for x in lines[0].split()]
    if len(parts) < 5 + 21 * 3:
        return None

    cx, cy, bw, bh = parts[1:5]
    bbox = np.array(
        [
            (cx - bw / 2.0) * img_w,
            (cy - bh / 2.0) * img_h,
            (cx + bw / 2.0) * img_w,
            (cy + bh / 2.0) * img_h,
        ],
        dtype=np.float32,
    )
    raw_kpts = np.array(parts[5 : 5 + 21 * 3], dtype=np.float32).reshape(21, 3)
    kpts_px = np.column_stack([raw_kpts[:, 0] * img_w, raw_kpts[:, 1] * img_h]).astype(
        np.float32
    )
    vis = raw_kpts[:, 2] > 0
    return HandSample(image_path=lbl_path, bbox_xyxy=bbox, keypoints_px=kpts_px, visible=vis)


def format_yolo_pose_label(
    bbox_xyxy: np.ndarray,
    kpts_px: np.ndarray,
    visible: np.ndarray,
    img_w: int,
    img_h: int,
) -> str | None:
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw = x2 - x1
    bh = y2 - y1
    if bw < 4.0 or bh < 4.0 or int(visible.sum()) < 4:
        return None

    cx = (x1 + x2) / (2.0 * img_w)
    cy = (y1 + y2) / (2.0 * img_h)
    nw = bw / img_w
    nh = bh / img_h

    tokens = ["0", f"{cx:.6f}", f"{cy:.6f}", f"{nw:.6f}", f"{nh:.6f}"]
    for (kx, ky), vis in zip(kpts_px, visible):
        if vis:
            nx = float(np.clip(kx / img_w, 0.0, 1.0))
            ny = float(np.clip(ky / img_h, 0.0, 1.0))
            tokens.extend([f"{nx:.6f}", f"{ny:.6f}", "2"])
        else:
            tokens.extend(["0.000000", "0.000000", "0"])
    return " ".join(tokens) + "\n"


def link_original_split(base_dir: Path, out_dir: Path, split: str) -> None:
    for sub in ("images", "labels"):
        src_dir = base_dir / sub / split
        dst_dir = out_dir / sub / split
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src in src_dir.iterdir():
            dst = dst_dir / src.name
            if not dst.exists():
                os.symlink(src.resolve(), dst)


def write_dataset_yaml(out_dir: Path) -> Path:
    yaml_path = out_dir / "data.yaml"
    # Horizontal flip of a single hand preserves all 0..20 landmark indices
    flip_idx = list(range(21))
    yaml_path.write_text(
        f"path: {out_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n\n"
        f"kpt_shape: [21, 3]\n"
        f"flip_idx: {flip_idx}\n\n"
        f"names:\n"
        f"  0: hand\n"
    )
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=Path("data/datasets"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/datasets_aug"))
    parser.add_argument("--closeup-prob", type=float, default=0.5)
    parser.add_argument("--edge-prob", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=0, help="0 = process all train images")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ensure_base_dataset(args.base_dir)
    link_original_split(args.base_dir, args.out_dir, "val")
    link_original_split(args.base_dir, args.out_dir, "train")

    train_img_dir = args.base_dir / "images" / "train"
    train_lbl_dir = args.base_dir / "labels" / "train"
    out_img_dir = args.out_dir / "images" / "train"
    out_lbl_dir = args.out_dir / "labels" / "train"

    image_paths = sorted(
        p for p in train_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if args.limit > 0:
        image_paths = image_paths[: args.limit]

    rng = np.random.default_rng(args.seed)
    closeup_added = 0
    edge_added = 0

    for img_path in tqdm(image_paths, desc="Generating close-up + edge crops"):
        lbl_path = train_lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        do_closeup = rng.random() < args.closeup_prob
        do_edge = rng.random() < args.edge_prob
        if not do_closeup and not do_edge:
            continue

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        sample = parse_single_hand_label(lbl_path, w, h)
        if sample is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if do_closeup:
            ratio = float(rng.uniform(0.30, 0.72))
            cropped = make_closeup_crop(img_rgb, sample, ratio, rng)
            ch, cw = cropped.image_rgb.shape[:2]
            lbl_txt = format_yolo_pose_label(
                cropped.gt_bbox_xyxy, cropped.gt_keypoints_px, cropped.gt_visible, cw, ch
            )
            if lbl_txt is not None:
                stem = f"{img_path.stem}_aug_closeup"
                cv2.imwrite(
                    str(out_img_dir / f"{stem}.jpg"),
                    cv2.cvtColor(cropped.image_rgb, cv2.COLOR_RGB2BGR),
                )
                (out_lbl_dir / f"{stem}.txt").write_text(lbl_txt)
                closeup_added += 1

        if do_edge:
            clip_frac = float(rng.uniform(0.20, 0.60))
            cropped = make_edge_crop(img_rgb, sample, clip_frac, rng)
            ch, cw = cropped.image_rgb.shape[:2]
            lbl_txt = format_yolo_pose_label(
                cropped.gt_bbox_xyxy, cropped.gt_keypoints_px, cropped.gt_visible, cw, ch
            )
            if lbl_txt is not None:
                stem = f"{img_path.stem}_aug_edge"
                cv2.imwrite(
                    str(out_img_dir / f"{stem}.jpg"),
                    cv2.cvtColor(cropped.image_rgb, cv2.COLOR_RGB2BGR),
                )
                (out_lbl_dir / f"{stem}.txt").write_text(lbl_txt)
                edge_added += 1

    yaml_path = write_dataset_yaml(args.out_dir)
    print(f"Prepared augmented dataset: +{closeup_added} close-up, +{edge_added} edge-clipped")
    print(f"Dataset YAML: {yaml_path}")


if __name__ == "__main__":
    main()
