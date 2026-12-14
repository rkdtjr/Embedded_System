"""Measure raw single-hand accuracy with annotated boxes and with deployment detection."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from shadowless_ai.backends.twostage_backend import TwoStageAmodalBackend
from training.train_simcc_pose import _load_pose_index


def measure(pred, gt, box):
    # A missing detection misses every visible joint, including every visible tip.
    visible = gt[:, 2] == 2
    tips = visible & np.isin(np.arange(21), [4, 8, 12, 16, 20])
    side = max(box[2:] - box[:2])
    hit = np.zeros(21, bool)
    if pred is not None:
        hit = np.linalg.norm(pred - gt[:, :2], axis=1) <= .05 * side
    return np.array([(hit & visible).sum(), visible.sum(), (hit & tips).sum(), tips.sum()])


def summarize(rows):
    counts = np.sum(rows, axis=0)
    scores = {'frames': len(rows), 'detections': int(counts[0]),
              'visible_joints': int(counts[2]), 'visible_tips': int(counts[4])}
    for i, mode in enumerate(['gt_crop', 'pipeline']):
        for j, part in enumerate(['joints', 'tips']):
            hits, n = counts[1 + i*4 + j*2:3 + i*4 + j*2]
            scores[mode + '_' + part] = round(float(hits / n), 5) if n else None
    return scores


def evaluate(backend, items):
    groups = defaultdict(list)
    for path, bbox, points in items:
        camera, pose, _ = path.stem.split('__', 2)
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        box = bbox * [w, h, w, h]
        gt = points * [w, h, 1]
        oracle, _ = backend.pose_on_box(rgb, box)
        best = max(backend.detect(rgb), key=lambda det: det.score, default=None)
        pred = best.landmarks_px if best else None
        row = np.r_[int(best is not None), measure(oracle, gt, box), measure(pred, gt, box)]
        for key in ('overall', camera, camera + '/' + pose):
            groups[key].append(row)
    return {key: summarize(rows) for key, rows in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/real_pose'))
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--detector', type=Path, default=Path('data/models/yolo11n_amodal_256_ncnn_model'))
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    items = _load_pose_index(args.data_dir, args.split)
    if not items:
        parser.error('Empty split')
    backend = TwoStageAmodalBackend(args.detector, args.model)
    try:
        report = dict(model=str(args.model), detector=str(args.detector), dataset=str(args.data_dir),
                      split=args.split, pck_fraction_of_long_side=.05, scores=evaluate(backend, items))
    finally:
        backend.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['scores'], indent=2))


if __name__ == '__main__':
    main()
