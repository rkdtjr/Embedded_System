"""Paired CPU timing, including YOLO preprocessing/postprocessing and FPN crop/decode."""
from pathlib import Path
import json
from time import perf_counter
import cv2
import numpy as np
from benchmarks.public_pose import base_samples
from shadowless_ai.backends.twostage_backend import TwoStageAmodalBackend

ROOT = Path('runs/simcc_pose')
CROP = ROOT/'fpn_1216/crop'
DET = ROOT/'cropfix_1215/best_256_ncnn_model'
MODELS = {'ort':CROP/'best.onnx', 'ncnn':CROP/'ncnn/model.ncnn.param'}


def run():
    images=[]
    for group in base_samples(Path('data/datasets'),16,42).values():
        for sample in group:
            rgb=cv2.cvtColor(cv2.imread(str(sample.image_path)),cv2.COLOR_BGR2RGB)
            images.append(cv2.resize(rgb,(640,480)))
    np.random.default_rng(42).shuffle(images)
    ref = TwoStageAmodalBackend(DET,MODELS['ort'],align=True,detector_threads=6)
    det = ref._detector
    boxes = [max(det.detect(im),key=lambda d:d.score,default=None) for im in images]
    def pose(m):
        return lambda i:m.pose_on_box(images[i],boxes[i].bbox_xyxy,boxes[i].landmarks_px)
    ids = [i for i,d in enumerate(boxes) if d is not None]
    targets = {i:pose(ref)(i) for i in ids}
    print('paired frames',len(ids))

    def measure(fn, indices):
        for i in indices[:6]:
            fn(i)
        times=[]
        for i in indices:
            t=perf_counter()
            fn(i)
            times.append((perf_counter()-t)*1000)
        return times
    results={}
    for rep,order in enumerate(([6,2,4,1,3,8],[8,3,1,4,2,6])):
        for n in order:
            det.threads=n
            times=measure(lambda i:det.detect(images[i]),list(range(len(images))))
            assert det._model.predictor.model.net.opt.num_threads==n
            key=f'yolo-{n}'
            results.setdefault(key,[]).extend(times)
            print(key,np.round(np.percentile(times,[50,95]),2))
            for kind in (['ort','ncnn'] if not rep else ['ncnn','ort']):
                # Use one active ORT thread pool at a time.
                model=TwoStageAmodalBackend(DET,MODELS[kind],align=True,pose_threads=n)
                times=measure(pose(model),ids)
                key=f'{kind}-{n}'
                results.setdefault(key,[]).extend(times)
                print(key,np.round(np.percentile(times,[50,95]),2))
                if n==4 and not rep:
                    diffs=[]
                    for i in ids:
                        xy,v=pose(model)(i)
                        diffs.append([np.linalg.norm(xy-targets[i][0],axis=1).max(),abs(v-targets[i][1]).max()])
                    print('max XY px, visibility',np.max(diffs,axis=0))
                del model
    Path('results/tune_fpn.json').write_text(json.dumps(results))
    for key,values in results.items():
        print('TOTAL',key,np.round(np.percentile(values,[50,95]),2))


if __name__=='__main__':
    run()
