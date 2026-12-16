"""Cache highest confidence Cropfix YOLO proposal. Never modify labels."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils import ops
from training.train_amodal_hand_pose import AmodalPoseModel, AmodalPoseLoss


def read(label):
    p=label.parents[2]/'images'/label.parent.name/label.with_suffix('.jpg').name
    if not p.exists():
        p=p.with_suffix('.png')
    x=cv2.imread(str(p))
    if x is None:
        raise ValueError(p)
    return x


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('split')
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    ops.clip_coords=lambda coords,shape:coords
    detector=YOLO('runs/simcc_pose/cropfix_1215/yolo/weights/best.pt',task='pose')
    files=[p for p in sorted((args.root/'labels'/args.split).glob('*.txt')) if p.stat().st_size]
    assert files
    print('total',len(files))
    tmp=args.out.with_suffix('.partial')
    hits=0
    with tmp.open('w') as out, ThreadPoolExecutor(4) as pool:
        for start in range(0,len(files),64):
            batch=files[start:start+64]
            frames=list(pool.map(read,batch))
            preds=detector.predict(frames,imgsz=256,rect=False,device=0,conf=.25,verbose=False)
            for label,im,pred in zip(batch,frames,preds,strict=True):
                row={'id':label.stem}
                if len(pred.boxes):
                    h,w=im.shape[:2]
                    i=int(pred.boxes.conf.argmax())
                    box=pred.boxes.xyxy[i].cpu().numpy()/[w,h,w,h]
                    pts=pred.keypoints.xy[i].cpu().numpy()
                    v=pts[9]-pts[0]
                    if np.isfinite(box).all() and np.isfinite(v).all() and v.any():
                        row.update(box=box.tolist(),angle=float(np.degrees(np.arctan2(v[1],v[0])))+90,
                                   score=float(pred.boxes.conf[i]))
                        hits+=1
                print(json.dumps(row),file=out)
            if start%3200==0:
                out.flush()
                print(start+len(batch),hits,flush=True)
    print('detections',hits,'of',len(files))
    if hits<len(files)*.25:
        raise RuntimeError('Unusually few detections')
    tmp.replace(args.out)


if __name__=='__main__':
    main()
