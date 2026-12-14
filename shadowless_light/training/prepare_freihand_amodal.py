import argparse
import json
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from tqdm import tqdm

from training.prepare_augmented_dataset import ensure_base_dataset, link_original_split, write_dataset_yaml

FREIHAND_URL = "https://lmb.informatik.uni-freiburg.de/data/freihand/FreiHAND_pub_v2.zip"
FREIHAND_GS_COUNT = 32560
FREIHAND_IMG_SIZE = 224


def ensure_freihand(freihand_dir: Path) -> None:
    if (
        (freihand_dir / "training_xyz.json").exists()
        and (freihand_dir / "training_K.json").exists()
        and (freihand_dir / "training" / "rgb").exists()
    ):
        return
    freihand_dir.mkdir(parents=True, exist_ok=True)
    zip_path = freihand_dir / "FreiHAND_pub_v2.zip"
    if not zip_path.exists():
        print(f"Downloading FreiHAND v2 to {zip_path}...")
        urllib.request.urlretrieve(FREIHAND_URL, zip_path)
    print(f"Extracting FreiHAND gs subset + annotations from {zip_path}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in tqdm(zf.infolist(), desc="Extracting FreiHAND"):
            name = member.filename
            if name in {"training_xyz.json", "training_K.json"}:
                zf.extract(member, freihand_dir)
            elif name.startswith("training/rgb/") and name.endswith(".jpg"):
                stem = Path(name).stem
                if stem.isdigit() and int(stem) < FREIHAND_GS_COUNT:
                    zf.extract(member, freihand_dir)


def project_xyz_to_uv(xyz: np.ndarray, K: np.ndarray) -> np.ndarray:
    uv = (K @ xyz.T).T
    return uv[:, :2] / np.clip(uv[:, 2:3], 1e-6, None)


def format_freihand_label(uv: np.ndarray, img_w: int = FREIHAND_IMG_SIZE, img_h: int = FREIHAND_IMG_SIZE) -> str | None:
    in_x = (uv[:, 0] >= 0.0) & (uv[:, 0] <= img_w)
    in_y = (uv[:, 1] >= 0.0) & (uv[:, 1] <= img_h)
    in_frame = in_x & in_y
    if int(in_frame.sum()) < 4:
        return None

    vis_uv = uv[in_frame]
    x1, y1 = float(vis_uv[:, 0].min()), float(vis_uv[:, 1].min())
    x2, y2 = float(vis_uv[:, 0].max()), float(vis_uv[:, 1].max())
    pad_x = max((x2 - x1) * 0.12, 4.0)
    pad_y = max((y2 - y1) * 0.12, 4.0)
    bx1 = max(0.0, x1 - pad_x)
    by1 = max(0.0, y1 - pad_y)
    bx2 = min(float(img_w), x2 + pad_x)
    by2 = min(float(img_h), y2 + pad_y)
    bw, bh = bx2 - bx1, by2 - by1
    if bw < 4.0 or bh < 4.0:
        return None

    cx = (bx1 + bx2) / (2.0 * img_w)
    cy = (by1 + by2) / (2.0 * img_h)
    tokens = ["0", f"{cx:.6f}", f"{cy:.6f}", f"{bw / img_w:.6f}", f"{bh / img_h:.6f}"]
    # FreiHAND follows the standard 0..20 MANO/MediaPipe keypoint order
    for (kx, ky), inside in zip(uv, in_frame):
        if inside:
            tokens.extend([f"{kx / img_w:.6f}", f"{ky / img_h:.6f}", "2"])
        else:
            tokens.extend(["0.000000", "0.000000", "0"])
    return " ".join(tokens) + "\n"


def add_freihand_split(freihand_dir: Path, out_dir: Path, val_count: int = 1560) -> tuple[int, int]:
    xyz_list = json.loads((freihand_dir / "training_xyz.json").read_text())
    K_list = json.loads((freihand_dir / "training_K.json").read_text())
    rgb_dir = freihand_dir / "training" / "rgb"

    total = min(len(xyz_list), len(K_list), FREIHAND_GS_COUNT)
    train_end = total - val_count
    train_added = 0
    val_added = 0

    for idx in tqdm(range(total), desc="Linking FreiHAND gs"):
        src_img = rgb_dir / f"{idx:08d}.jpg"
        if not src_img.exists():
            continue
        uv = project_xyz_to_uv(
            np.asarray(xyz_list[idx], dtype=np.float32),
            np.asarray(K_list[idx], dtype=np.float32),
        )
        label_str = format_freihand_label(uv)
        if label_str is None:
            continue

        split = "train" if idx < train_end else "val"
        dst_img = out_dir / "images" / split / f"freihand_gs_{idx:08d}.jpg"
        dst_lbl = out_dir / "labels" / split / f"freihand_gs_{idx:08d}.txt"
        if not dst_img.exists():
            os.symlink(src_img.resolve(), dst_img)
        dst_lbl.write_text(label_str)
        if split == "train":
            train_added += 1
        else:
            val_added += 1

    return train_added, val_added


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified hand-keypoints + FreiHAND gs dataset for online Amodal training")
    parser.add_argument("--base-dir", type=Path, default=Path("data/datasets"))
    parser.add_argument("--freihand-dir", type=Path, default=Path("data/freihand"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/datasets_amodal"))
    parser.add_argument("--freihand-val-count", type=int, default=1560)
    args = parser.parse_args()

    ensure_base_dataset(args.base_dir)
    ensure_freihand(args.freihand_dir)

    link_original_split(args.base_dir, args.out_dir, "train")
    link_original_split(args.base_dir, args.out_dir, "val")

    fh_train, fh_val = add_freihand_split(args.freihand_dir, args.out_dir, val_count=args.freihand_val_count)
    yaml_path = write_dataset_yaml(args.out_dir)

    total_train = sum(1 for _ in (args.out_dir / "images" / "train").iterdir())
    total_val = sum(1 for _ in (args.out_dir / "images" / "val").iterdir())
    print(f"FreiHAND gs added: train={fh_train}, val={fh_val}")
    print(f"Unified dataset ready at {args.out_dir}: train={total_train}, val={total_val}")
    print(f"data.yaml -> {yaml_path}")


if __name__ == "__main__":
    main()
