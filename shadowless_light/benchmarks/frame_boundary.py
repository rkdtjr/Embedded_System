"""Measure frame re-entry and detections on regions outside the annotated hand."""
from pathlib import Path
import json
import cv2
import numpy as np
from benchmarks.public_pose import base_samples
from benchmarks.dataset import make_edge_crop


def background(image, box):
    h, w = image.shape[:2]
    x, y, r, b = box
    margin = .15 * max(r-x, b-y)
    strips = [image[:, :max(0, int(x-margin))], image[:, int(r+margin):],
              image[:max(0, int(y-margin))], image[int(b+margin):]]
    strip = max(strips, key=lambda s: s.size)
    return strip if min(strip.shape[:2]) >= 64 else None


def evaluate(backend, groups):
    rng = np.random.default_rng(42)
    scores = []
    counts = dict(frames=0, detected=0, outside=0, yolo_inside=0,
                  pose_inside=0, pose_inside_visible=0, visible=0, pose_outside=0)
    for samples in groups.values():
        for sample in samples:
            image = cv2.cvtColor(cv2.imread(str(sample.image_path)), cv2.COLOR_BGR2RGB)
            bg = background(image, sample.bbox_xyxy)
            if bg is not None:
                scores.append(max((d.score for d in backend._detector.detect(bg)), default=0))
            crop = make_edge_crop(image, sample, .65, rng)
            counts['frames'] += 1
            det = max(backend._detector.detect(crop.image_rgb), key=lambda d: d.score, default=None)
            if det is None:
                continue
            counts['detected'] += 1
            pose, vis = backend.pose_on_box(crop.image_rgb, det.bbox_xyxy, det.landmarks_px)
            def inside(p):
                return ((p >= 0) & (p < crop.image_rgb.shape[1::-1])).all(axis=1)
            outside = sample.visible & ~crop.gt_visible
            counts['outside'] += int(outside.sum())
            counts['yolo_inside'] += int((outside & inside(det.landmarks_px)).sum())
            counts['pose_inside'] += int((outside & inside(pose)).sum())
            counts['pose_inside_visible'] += int((outside & inside(pose) & (vis >= .5)).sum())
            counts['visible'] += int(crop.gt_visible.sum())
            counts['pose_outside'] += int((crop.gt_visible & ~inside(pose)).sum())
    return dict(edge65=counts, background_candidates=len(scores),
                background_detections=sum(s > 0 for s in scores), max_score=max(scores, default=None))


if __name__ == '__main__':
    from shadowless_ai.backends.twostage_backend import TwoStageAmodalBackend
    root = Path('runs/simcc_pose/aligned_1212')
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=root/"B/best_simcc_192.onnx")
    args = parser.parse_args()
    backend = TwoStageAmodalBackend(root/'yolo/best_256_ncnn_model', args.model, align=True)
    result = evaluate(backend, base_samples(Path('data/datasets'), 40, 42))
    print(json.dumps(result, indent=2))
