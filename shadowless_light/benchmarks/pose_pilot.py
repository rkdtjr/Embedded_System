"""Build a reproducible local pilot from single-hand YOLO labels, without camera data."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def group(points):
    # Same +/-10% wrist-distance criterion as pose_distribution, ignoring the thumb.
    if not (points[[0, 6, 8, 10, 12, 14, 16, 18, 20], 2] == 2).all():
        return None
    distance = np.linalg.norm(points[:, :2] - points[0, :2], axis=1)
    ratio = distance[8::4] / np.maximum(distance[6::4], 1e-6)
    if (ratio > 1.1).any() and (ratio < .9).any():
        return 'mixed'
    if (ratio > 1.1).all():
        return 'extended'
    if (ratio < .9).all():
        return 'folded'


def build(root, out, seed):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=False)
    for src, quotas in [('train', {'train': [288, 96, 96], 'val': [48, 24, 24]}),
                        ('val', {'test': [120, 60, 60]})]:
        pending = {g: [s for s, counts in quotas.items() for _ in range(counts[i])]
                   for i, g in enumerate(('mixed', 'extended', 'folded'))}
        for split in quotas:
            for folder in ['images', 'labels']:
                (out / folder / split).mkdir(parents=True)
        labels = sorted((root / 'labels' / src).glob('*.txt'))
        rng.shuffle(labels)
        for label in labels:
            tokens = label.read_text().split()
            if len(tokens) != 68:
                continue
            img = root / 'images' / src / label.with_suffix('.jpg').name
            points = np.array(tokens[5:], float).reshape(21, 3)
            with Image.open(img) as im:
                points[:, :2] *= im.size
            name = group(points)
            if not pending.get(name):
                continue
            split = pending[name].pop()
            for folder, path in [('images', img), ('labels', label)]:
                (out / folder / split / f'base__{name}__{path.name}').symlink_to(path.resolve())
            if not any(pending.values()):
                break
        if any(pending.values()):
            raise ValueError(f'Insufficient {src} examples')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('data/datasets'))
    p.add_argument('--out', type=Path, default=Path('data/pose_pilot'))
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    build(a.root, a.out, a.seed)
