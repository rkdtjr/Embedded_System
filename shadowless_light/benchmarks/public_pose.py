"""Camera-free benchmark on hand-keypoints and paired FreiHAND validation images."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from benchmarks.dataset import HandSample, make_closeup_crop, make_edge_crop
from benchmarks.pose_pilot import group

THRESHOLDS = np.array([.05, .10, .15])
TIPS = np.isin(np.arange(21), [4, 8, 12, 16, 20])


def parse_label(text, width, height):
    fields = np.asarray(text.split(), dtype=float)
    if fields.size != 68 or not np.isfinite(fields).all():
        raise ValueError("Expected one hand with 21 annotated joints")
    center, size = fields[1:3], fields[3:5]
    box = np.r_[center - size/2, center + size/2] * [width, height, width, height]
    points = fields[5:].reshape(21, 3) * [width, height, 1]
    return box, points


def base_samples(root, count, seed):
    from PIL import Image

    paths = sorted((root / 'labels/val').glob('*.txt'))
    np.random.default_rng(seed).shuffle(paths)
    groups = {name: [] for name in ('extended', 'folded', 'mixed')}
    for label in paths:
        path = root / 'images/val' / label.with_suffix('.jpg').name
        with Image.open(path) as im:
            box, points = parse_label(label.read_text(), *im.size)
        key = group(points)
        if key and len(groups[key]) < count:
            groups[key].append(HandSample(path, box, points[:, :2], points[:, 2] == 2))
        if all(len(items) == count for items in groups.values()):
            return groups
    raise ValueError(f"Insufficient single-hand validation images for {count} per group")


class Metrics:
    def __init__(self):
        self.frames = self.detected = 0
        self.hits = {k: np.zeros(3, dtype=int) for k in ('joints', 'tips', 'outside')}
        self.totals = dict.fromkeys(self.hits, 0)

    def add(self, pred, gt, visible, outside, side):
        self.frames += 1
        self.detected += int(pred is not None)
        errors = np.full(21, np.inf) if pred is None else np.linalg.norm(pred - gt, axis=1) / side
        for k, mask in [('joints', visible), ('tips', visible & TIPS), ('outside', outside)]:
            self.hits[k] += (errors[mask, None] <= THRESHOLDS).sum(axis=0)
            self.totals[k] += int(mask.sum())

    def report(self):
        out = {'frames': self.frames, 'with_prediction': self.detected}
        for k, n in self.totals.items():
            out[k] = {'n': n, 'pck': (self.hits[k] / n).round(5).tolist() if n else None}
        return out


def benchmark(backend, args):
    metrics = {}
    def score(name, image, gt, visible, known, box):
        best = max(backend.detect(image), key=lambda d: d.score, default=None)
        pred = best.landmarks_px if best is not None else None
        metrics.setdefault(name, Metrics()).add(pred, gt, visible, known & ~visible, max(box[2:] - box[:2]))
        if hasattr(backend, 'pose_on_box') and name.startswith(('background/', 'pose/')):
            pose, _ = backend.pose_on_box(image, box, gt)
            metrics.setdefault('gt_box/' + name, Metrics()).add(
                pose, gt, visible, known & ~visible, max(box[2:] - box[:2]))

    groups = base_samples(args.base, args.count, args.seed)
    rng = np.random.default_rng(args.seed)
    for key, items in groups.items():
        for sample in items:
            rgb = cv2.cvtColor(cv2.imread(str(sample.image_path)), cv2.COLOR_BGR2RGB)
            score('pose/' + key, rgb, sample.keypoints_px, sample.visible, sample.visible, sample.bbox_xyxy)
            for axis, transform, ratios in [('close', make_closeup_crop, (.55, .4, .25)),
                                             ('edge', make_edge_crop, (.2, .35, .5, .65))]:
                for ratio in ratios:
                    crop = transform(rgb, sample, ratio, rng)
                    score(f'{axis}/{ratio}', crop.image_rgb, crop.gt_keypoints_px, crop.gt_visible,
                          sample.visible, sample.bbox_xyxy)

    indices = np.random.default_rng(args.seed).permutation(np.arange(31000, 32560))[:args.pairs]
    with ZipFile(args.frei) as archive:
        for idx in indices:
            box, points = parse_label(archive.read(f'{idx:08d}.txt').decode(), 224, 224)
            visible = points[:, 2] == 2
            for version, name in enumerate(('green', 'hom', 'sample', 'auto')):
                data = archive.read(f'{idx + version * 32560:08d}.jpg')
                rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), 1), cv2.COLOR_BGR2RGB)
                score('background/' + name, rgb, points[:, :2], visible, visible, box)
    return {k: m.report() for k, m in metrics.items()}


def main():
    from shadowless_ai.backends.twostage_backend import TwoStageAmodalBackend
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=Path('data/datasets'))
    p.add_argument('--frei', type=Path, default=Path('data/frei_eval/val_rgb.zip'))
    p.add_argument('--count', type=int, default=40, help='Number per finger configuration')
    p.add_argument('--pairs', type=int, default=120, help='Number of matched four-version samples')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--detector', type=Path, default=Path('data/models/yolo11n_amodal_256_ncnn_model'))
    p.add_argument('--model', type=Path, default=Path('data/models/simcc_mnv4_conv_m_192.onnx'))
    p.add_argument('--out', type=Path, default=Path('results/public_pose.json'))
    p.add_argument('--align', action='store_true')
    p.add_argument("--full-fpn", action="store_true")
    p.add_argument("--yolo-size", type=int, help="Evaluate standalone YOLO at this input size")
    args = p.parse_args()
    if not 1 <= args.pairs <= 1560 or args.count < 1:
        p.error('Expected 1..1560 pairs and a positive count')
    if args.full_fpn:
        from shadowless_ai.backends.full_fpn import FullFPNBackend
        backend = FullFPNBackend(args.model)
    elif args.yolo_size:
        from shadowless_ai.backends.yolo_backend import YOLOHandBackend
        backend = YOLOHandBackend(args.model, imgsz=args.yolo_size)
    elif args.model.suffix == '.task':
        from shadowless_ai.backends.mediapipe_backend import MediaPipeHandBackend
        backend = MediaPipeHandBackend(args.model)
    else:
        backend = TwoStageAmodalBackend(args.detector, args.model, align=args.align)
    try:
        scores = benchmark(backend, args)
    finally:
        backend.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(settings=vars(args), thresholds=THRESHOLDS.tolist(),
                                        normalization='original box long side', scores=scores),
                                   indent=2, default=str) + '\n')
    for name, row in scores.items():
        print(name, row['frames'], row['tips'])


if __name__ == '__main__':
    main()
