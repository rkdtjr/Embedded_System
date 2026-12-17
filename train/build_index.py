"""Pack train/val hand pose splits and wrist-relative 3D labels without copying images."""
import argparse
import json
from pathlib import Path

import numpy as np

DTYPE = np.dtype([("path", "S192"), ("box", "4f4"), ("points", "f4", (21, 3)),
                  ("spatial", "f4", (21, 4))])


def relative(xyz, depth_px, unit):
    xyz = np.asarray(xyz, np.float32)[:, :3] * unit
    z = np.asarray(depth_px, np.float32)
    target = np.column_stack((xyz - xyz[:1], z - z[0]))
    if target.shape != (21, 4) or not np.isfinite(target).all():
        raise ValueError("invalid XYZ")
    return target


def build(out):
    base = Path("runs/simcc_pose/bend_1215/data")
    extra = Path("runs/simcc_pose/roi_1216/data")
    frei = Path("data/freihand")
    xyz = np.asarray(json.loads((frei/"training_xyz.json").read_text()), np.float32)
    k = np.asarray(json.loads((frei/"training_K.json").read_text()), np.float32)
    out.mkdir(exist_ok=True, parents=True)
    held_out = {f.stem for f in (base/"labels/val").glob("*.txt")}
    for split in ("val", "train"):
        index = []
        seen = set()
        def add(root, stem, spatial=None, *, _split=split, _index=index, _seen=seen):
            img = root/"images"/_split/(stem+".jpg")
            if not img.exists():
                img = img.with_suffix(".png")
            if not img.exists() or len(bytes(img)) > 192:
                raise ValueError(str(img))
            for line in (root/"labels"/_split/(stem+".txt")).read_text().splitlines():
                values = np.fromstring(line, sep=" ", dtype=np.float32)
                if not len(values):
                    continue
                pts = values[5:].reshape(21, 3)
                if (pts[:, 2] > 0).sum() < 6:
                    continue
                center, half = values[1:3], values[3:5]/2
                box = np.concatenate((center-half, center+half))
                _index.append((bytes(img), box, pts, np.nan if spatial is None else spatial))
                _seen.add(stem)

        for label in sorted((base/"labels"/split).glob("*.txt")):
            stem = label.stem
            if stem.startswith("bg_"):
                continue
            if split == "train" and stem in held_out:
                raise ValueError(f"val overlap {stem}")
            target = None
            if stem.startswith("freihand_"):
                i = int(stem.split("_")[-1])
                if (i < 31000) != (split == "train"):
                    raise ValueError(stem)
                z = xyz[i, :, 2]
                target = relative(xyz[i], (z-z[0])*k[i, 0, 0]/z[0], 1.)
            add(base, stem, target)
        print(split, "base", len(index), flush=True)
        if split == "train":
            for source, unit in (("anyhand", 1.), ("interhand", .001)):
                directory = extra/source
                with (directory/"xyz.jsonl").open() as f:
                    for row in map(json.loads, f):
                        stem = row["id"]
                        if stem not in seen and stem not in held_out:
                            add(directory, stem, relative(row["xyz"], row["depth_px"], unit))
                print(source, len(index), flush=True)
        data = np.asarray(index, dtype=DTYPE)
        has = np.isfinite(data["spatial"][:, 0, 0])
        spans = np.linalg.norm(data["spatial"][has, 9, :3], axis=-1)
        print(split, "samples", len(data), "3D", has.sum(), "palm_m", np.percentile(spans,[1,50,99]))
        if not .04 < np.median(spans) < .15:
            raise ValueError("incorrect units")
        np.save(out/(split+".npy"), data, allow_pickle=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
