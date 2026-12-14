"""Paired rotation diagnostic. GT angle is privileged, never used in deployment."""
import json
from zipfile import ZipFile

import cv2
import numpy as np
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter
from scipy.special import softmax

from benchmarks.public_pose import parse_label, TIPS


def main():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    net = ort.InferenceSession('runs/mnv4_sets123_60/best_simcc_192.onnx', opts)
    mp = Interpreter(model_path='data/models/hand_landmarks_detector.tflite', num_threads=3)
    mp.allocate_tensors()
    bins = np.linspace(-.5,1.5,384,dtype='f')

    def infer(name,crop):
        x = crop.astype('f')/255
        if name=='mp':
            mp.set_tensor(mp.get_input_details()[0]['index'],x[None])
            mp.invoke()
            return mp.get_tensor(mp.get_output_details()[0]['index']).reshape(21,3)[:,:2]/224
        x = (x-np.array([.485,.456,.406],'f'))/np.array([.229,.224,.225],'f')
        sx,sy,_ = net.run(None,{net.get_inputs()[0].name:x.transpose(2,0,1)[None]})
        return (softmax(np.stack([sx[0],sy[0]],axis=1)/.25,axis=-1)*bins).sum(-1)

    rng = np.random.default_rng(42)
    scores = {}
    with ZipFile('data/frei_eval/val_rgb.zip') as z:
        for i in range(31000,32560):
            v = int(rng.integers(1,4))
            box,pts = parse_label(z.read(f'{i:08d}.txt').decode(),224,224)
            if not (pts[:,2]==2).all():
                continue
            img = cv2.imdecode(np.frombuffer(z.read(f'{i+32560*v:08d}.jpg'),np.uint8),1)[:,:,::-1].copy()
            xy = pts[:,:2]
            center = (box[:2]+box[2:])/2
            side = max(box[2:]-box[:2])
            dx,dy = xy[9]-xy[0]
            angle = np.degrees(np.arctan2(dy,dx))+90
            tips = xy[TIPS]
            a,b = np.triu_indices(5,1)
            near = np.linalg.norm(tips[a]-tips[b],axis=1).min()<.08*np.ptp(xy,axis=0).max()
            for mode,theta in [('raw',0),('gt_angle',angle)]:
                for name,n in [('mp',224),('simcc',192)]:
                    M = cv2.getRotationMatrix2D(tuple(center),theta,n/(1.5*side))
                    M[:,2] += n/2-center
                    pred = infer(name,cv2.warpAffine(img,M,(n,n)))
                    gt = (xy@M[:,:2].T+M[:,2])/n
                    err = np.linalg.norm(pred-gt,axis=1)*1.5
                    for group in ['all','near' if near else 'apart']:
                        scores.setdefault(f'{name}/{mode}/{group}',[]).append(err)
    out = {}
    for k,rows in scores.items():
        e = np.stack(rows)
        out[k] = dict(n=len(rows),all05=round(100*(e<=.05).mean(),2),
                      tips05=round(100*(e[:,TIPS]<=.05).mean(),2),
                      gross=round(100*(e[:,TIPS]>.15).mean(),2))
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
