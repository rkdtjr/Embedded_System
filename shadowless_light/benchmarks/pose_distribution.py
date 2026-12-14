"""Audit projected finger extension patterns in YOLO hand labels."""
from pathlib import Path
from collections import Counter
import argparse
import numpy as np
from PIL import Image


def audit(root, split):
    groups = {}
    for f in sorted((root/'labels'/split).glob('*.txt')):
        name = 'freihand' if f.stem.startswith('freihand_') else 'base'
        img = root/'images'/split/f.with_suffix('.jpg').name
        with Image.open(img if img.exists() else img.with_suffix('.png')) as im:
            size = im.size
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            pts = np.array(line.split()[5:], float).reshape(21, 3)
            pts[:, :2] *= size
            groups.setdefault(name, []).append(pts)
    for name, rows in groups.items():
        p = np.stack(rows)
        good = (p[:, [0,6,8,10,12,14,16,18,20], 2] > 0).all(axis=1)
        xy = p[good,:,:2]
        d = np.linalg.norm(xy - xy[:, :1], axis=2)
        ratio = d[:,8::4] / np.maximum(d[:,6::4], 1e-6)
        print(split, name, len(rows), 'usable', len(ratio))
        for margin in (.05,.10,.15):
            states = np.where(ratio > 1+margin, 'E', np.where(ratio < 1-margin, 'F', '?'))
            counts = Counter(map(''.join, states))
            print(margin, counts.most_common(8), 'mixed', sum(n for k,n in counts.items() if 'E' in k and 'F' in k))
        counts = Counter(map(''.join,np.where(ratio>1,'E','F')))
        print('binary',counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path, nargs='?', default=Path('data/datasets'))
    args = parser.parse_args()
    for split in ('train','val'):
        audit(args.root, split)
