"""Paired validation of three detectors with a fixed aligned pose model."""
from argparse import Namespace
from pathlib import Path
from zipfile import ZipFile
import json

import cv2
from benchmarks import public_pose, hint_pose, frame_boundary
from shadowless_ai.backends.twostage_backend import TwoStageAmodalBackend

OUT = Path("results/fpn_detectors")
ROOT = Path("runs/simcc_pose")
POSE = ROOT/"fpn_1216/crop/best.onnx"
DETECTORS = {
    "background": ROOT/"background_1215/yolo/weights/best_256_ncnn_model",
    "cropfix": ROOT/"cropfix_1215/best_256_ncnn_model",
    "original": Path("data/models/yolo11n_amodal_256_ncnn_model"),
}


def main():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    args = Namespace(base=Path('data/datasets'),frei=Path('data/frei_eval/val_rgb.zip'),
                     count=40,seed=42,pairs=120)
    groups = public_pose.base_samples(args.base,args.count,args.seed)
    for name, detector in DETECTORS.items():
        backend = TwoStageAmodalBackend(detector,POSE,align=True)
        try:
            for test in ['public','boundary','hint']:
                path = OUT/f'{name}_{test}.json'
                if path.exists():
                    continue
                print(name,test,flush=True)
                if test == 'public':
                    scores = public_pose.benchmark(backend,args)
                elif test == 'boundary':
                    scores = frame_boundary.evaluate(backend,groups)
                else:
                    with ZipFile('data/hint/partial.zip') as z:
                        scores = hint_pose.evaluate(backend,z,300)
                payload = dict(model=POSE,detector=detector,align=True,settings=vars(args),
                               hint_split='VAL',hint_limit=300,scores=scores)
                path.write_text(json.dumps(payload,default=str,indent=2))
        finally:
            backend.close()


if __name__ == '__main__':
    main()
