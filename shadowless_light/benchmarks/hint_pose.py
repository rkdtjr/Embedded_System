"""HInt VAL or TEST evaluation for isolated hand localization and full-frame detection."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from benchmarks.public_pose import Metrics


def overlap(box, other):
    def area(size):
        return float(np.prod(np.maximum(0, size)))
    inter = area(np.minimum(box[2:], other[2:]) - np.maximum(box[:2], other[:2]))
    return inter / max(1e-6, area(box[2:] - box[:2])+area(other[2:] - other[:2])-inter)


def samples(z, subset, limit, split="VAL"):
    files = set(z.namelist())
    names = sorted(k for k in files if f'/{split}_{subset}_img/' in k and k.endswith('.json')
                   and k[:-5]+'.jpg' in files)
    np.random.default_rng(42).shuffle(names)
    if not names:
        raise ValueError(f"No {split} pairs for {subset}")
    for k in names[:limit or None]:
        labels = json.loads(z.read(k))
        bgr = cv2.imdecode(np.frombuffer(z.read(k[:-5]+'.jpg'),np.uint8),cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for label in labels:
            xy = np.asarray(label['keypoints'],float).reshape(21,2)
            box = np.asarray(label['bbox'],float).reshape(4)
            valid = (np.asarray(label['existence'])>0) & np.isfinite(xy).all(1)
            occluded = np.asarray(label['occlusion'])>0
            if not valid.any() or (box[2:]<=box[:2]).any():
                continue
            yield rgb, xy, box, valid, occluded


def evaluate(backend, z, limit, mp=False, split="VAL"):
    scores = {}
    for subset in ('newdays','epick'):
        for img,xy,box,valid,occ in samples(z,subset,limit,split):
            # Multiple hands can be present. Match to the annotated hand only for scoring.
            dets = backend.detect(img)
            best = max(dets,key=lambda d:overlap(box,d.bbox_xyxy),default=None)
            pred = best.landmarks_px if best and overlap(box,best.bbox_xyxy)>=.3 else None
            modes = {'frame':pred}
            if valid[0] and valid[9]:
                if mp:
                    # MP full graph on a GT region, original orientation.
                    side = max(box[2:]-box[:2])*1.5
                    offset = (box[:2]+box[2:]-side)/2
                    crop = cv2.warpAffine(img,np.column_stack([np.eye(2),-offset]),(round(side),)*2)
                    local = backend.detect(crop)
                    item = max(local,key=lambda d:overlap(box,d.bbox_xyxy+np.tile(offset,2)),default=None)
                    modes['gt_region'] = (item.landmarks_px+offset if item and
                        overlap(box,item.bbox_xyxy+np.tile(offset,2))>=.3 else None)
                else:
                    modes['gt_region'] = backend.pose_on_box(img,box,xy)[0]
            for mode,out in modes.items():
                for name,mask in [('all',valid),('visible',valid & ~occ),('occluded',valid & occ)]:
                    key = f'{subset}/{mode}/{name}'
                    scores.setdefault(key,Metrics()).add(out,xy,mask,np.zeros(21,bool),max(box[2:]-box[:2]))
    return {k:m.report() for k,m in scores.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--detector',type=Path,default=Path('data/models/yolo11n_amodal_256_ncnn_model'))
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--limit',type=int,default=300,help='Per source, 0 for all')
    parser.add_argument('--align',action='store_true')
    parser.add_argument("--split", choices=["VAL","TEST"], default="VAL")
    args = parser.parse_args()
    mp = args.model.suffix=='.task'
    if mp:
        from shadowless_ai.backends.mediapipe_backend import MediaPipeHandBackend
        backend = MediaPipeHandBackend(args.model,num_hands=2)
    else:
        from shadowless_ai.backends.twostage_backend import TwoStageAmodalBackend
        backend = TwoStageAmodalBackend(args.detector,args.model,align=args.align)
    try:
        with ZipFile('data/hint/partial.zip') as z:
            result = evaluate(backend,z,args.limit,mp,args.split)
    finally:
        backend.close()
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(dict(settings=vars(args),scores=result),indent=2,default=str)+'\n')
    for k,v in result.items():
        print(k,v['frames'],v['with_prediction'],v['tips'])


if __name__ == '__main__':
    main()
