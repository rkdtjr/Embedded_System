"""Interleave paired detector + pose trials on a fixed public image sequence."""
from time import perf_counter
import json
from pathlib import Path
import cv2
import numpy as np
from benchmarks.tune_fpn import DET,MODELS
from benchmarks.public_pose import base_samples
from shadowless_ai.backends.twostage_backend import TwoStageAmodalBackend


def main():
    images=[]
    for group in base_samples(Path('data/datasets'),12,42).values():
        for s in group:
            rgb=cv2.cvtColor(cv2.imread(str(s.image_path)),cv2.COLOR_BGR2RGB)
            h,w=rgb.shape[:2]
            ratio=min(640/w,480/h)
            mat=np.float32([[ratio,0,320-ratio*w/2],[0,ratio,240-ratio*h/2]])
            images.append(cv2.warpAffine(rgb,mat,(640,480)))
    np.random.default_rng(42).shuffle(images)
    configs=[(6,4,'ort'),(2,4,'ort'),(2,8,'ort'),(2,2,'ort'),(2,4,'ncnn'),(3,4,'ort')]
    samples={}
    reference=None
    for order in (configs,configs[::-1]):
        for y,p,engine in order:
            model=TwoStageAmodalBackend(DET,MODELS[engine],align=True,pose_threads=p,detector_threads=y)
            model.toggle_rotation()
            key=f'{y}-{p}-{engine}'
            times=[]
            for img in images[:6]:
                model.detect(img)
            model.toggle_rotation()
            count=[]
            for img in images:
                start=perf_counter()
                ds=model.detect(img)
                times.append((perf_counter()-start)*1000)
                count.append(len(ds))
            if reference is None:
                reference=count
            print(key,sum(count),np.percentile(times,[50,95]).round(2),'count changes',sum(a!=b for a,b in zip(count,reference)))
            samples.setdefault(key,[]).extend(times)
            del model
    Path('results/tune_pair.json').write_text(json.dumps(samples))
    for k,v in samples.items():
        print('TOTAL',k,np.round([np.median(v),np.mean(v),np.percentile(v,95)],2))


if __name__=='__main__':
    main()
