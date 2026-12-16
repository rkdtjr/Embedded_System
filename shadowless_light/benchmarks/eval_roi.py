"""Evaluate a server-side ROI checkpoint under the aligned FPN benchmark settings."""
from argparse import Namespace
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
from benchmarks import public_pose, hint_pose, frame_boundary
from shadowless_ai.backends.twostage_backend import TwoStageAmodalBackend


def main(test, run='roi_finetune'):
    cv2.setNumThreads(1)
    args = Namespace(base=Path('data/datasets'),frei=Path('data/frei_eval/val_rgb.zip'),
                     count=40,seed=42,pairs=120)
    detector = Path('runs/simcc_pose/cropfix_1215/best_256_ncnn_model')
    pose = Path(run)/'best.onnx'
    backend = TwoStageAmodalBackend(detector,pose,align=True)
    try:
        if test == 'public':
            scores = public_pose.benchmark(backend,args)
        elif test == 'boundary':
            groups = public_pose.base_samples(args.base,args.count,args.seed)
            scores = frame_boundary.evaluate(backend,groups)
        elif test == 'hint':
            archive = 'val300.zip' if Path('val300.done').exists() else 'partial.zip'
            with ZipFile(Path('data/hint')/archive) as z:
                scores = hint_pose.evaluate(backend,z,300)
        else:
            raise ValueError(test)
        payload = dict(model=pose,detector=detector,align=True,settings=vars(args),
                       hint_split='VAL',hint_limit=300,scores=scores)
        (pose.parent/f'{test}.json').write_text(json.dumps(payload,default=str,indent=2))
        print(test,'done')
    finally:
        backend.close()


if __name__ == '__main__':
    main(*sys.argv[1:])
