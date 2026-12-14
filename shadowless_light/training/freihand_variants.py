"""Audit official FreiHAND projections and build a background-balanced adaptation split."""
from pathlib import Path
import argparse
import json
import zipfile
from collections import Counter

import cv2
import numpy as np

from training.prepare_freihand_amodal import FREIHAND_GS_COUNT as N, format_freihand_label


def prepare(source, existing, out):
    xyz = np.asarray(json.loads((source / "training_xyz.json").read_text()), dtype=np.float32)
    K = np.asarray(json.loads((source / "training_K.json").read_text()), dtype=np.float32)
    if xyz.shape != (N, 21, 3) or K.shape != (N, 3, 3):
        raise ValueError("Unexpected camera or landmark dimensions")
    projected = xyz @ K.transpose(0, 2, 1)
    if not np.isfinite(projected).all() or (projected[:, :, 2] <= 0).any():
        raise ValueError("Invalid 3D projection")
    uv = projected[:, :, :2] / projected[:, :, 2:]
    on = ((uv >= 0) & (uv <= 224)).all(axis=2)
    dist = np.linalg.norm(uv - uv[:, :1], axis=2)
    ratio = dist[:, 8::4] / np.maximum(dist[:, 6::4], 1e-6)
    valid = on[:, [0,6,8,10,12,14,16,18,20]].all(axis=1)
    mixed = (ratio > 1.1).any(1) & (ratio < .9).any(1)
    out.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    for split in ["train", "val"]:
        for kind in ["labels", "images", "all_labels"]:
            (out / kind / split).mkdir(parents=True)
        for path in sorted((existing / "labels" / split).glob("*.txt")):
            if path.name.startswith("freihand_"):
                continue
            image = existing / "images" / split / path.with_suffix(".jpg").name
            if not image.exists():
                image = image.with_suffix(".png")
            for kind, item in [("images", image), ("labels", path)]:
                (out / kind / split / item.name).symlink_to(item.resolve(strict=True))
            counts[split + "_base"] += 1
    variants = np.random.default_rng(42).integers(1, 4, N)
    with zipfile.ZipFile(source / "FreiHAND_pub_v2.zip") as archive:
        for i, points in enumerate(uv):
            split = "train" if i < N - 1560 else "val"
            orig = existing / "labels" / split / f"freihand_gs_{i:08d}.txt"
            line = format_freihand_label(points)
            if not line or not np.allclose(np.fromstring(line, sep=" "), np.fromstring(orig.read_text(), sep=" "), atol=2e-6):
                raise ValueError(f"Projection differs from original at {i}")
            counts[split + "_projected"] += 1
            if valid[i]:
                counts[split + "_usable"] += 1
                counts[split + "_mixed"] += int(mixed[i])
                counts[split + "_uniform_binary"] += int((ratio[i] > 1).all() or (ratio[i] <= 1).all())
            selected = variants[i] if split == "train" else 0
            for variant in range(4):
                index = i + N * variant
                name = f"freihand_{index:08d}"
                member = f"training/rgb/{index:08d}.jpg"
                archive.getinfo(member)
                label = out / "all_labels" / split / (name + ".txt")
                label.write_text(line)
                counts[split + "_all_labels"] += 1
                if variant != selected:
                    continue
                jpg = archive.read(member)
                img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if img is None or img.shape != (224, 224, 3):
                    raise ValueError(member)
                (out / "images" / split / (name + ".jpg")).write_bytes(jpg)
                (out / "labels" / split / label.name).symlink_to(label.resolve())
                counts[f"{split}_variant{variant}"] += 1
            if i % 5000 == 0:
                print(i, flush=True)
    (out / "audit.json").write_text(json.dumps(counts, indent=2))
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=Path("data/freihand"))
    p.add_argument("--existing", type=Path, default=Path("data/datasets_amodal"))
    args = p.parse_args()
    prepare(args.source, args.existing, args.out)
