"""Isolate pose errors on fixed FreiHAND composite validation crops."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import onnxruntime as ort
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax, expit

from benchmarks.public_pose import parse_label


def score(session, image, box, points):
    side = max(box[2:] - box[:2])
    scale = 192 / (1.5 * side)
    shift = 96 - (box[:2]+box[2:]) * .5 * scale
    matrix = np.column_stack((np.eye(2)*scale, shift))
    crop = cv2.warpAffine(image, matrix, (192,192))
    x = (crop[...,::-1].astype('f') / 255 - np.array([.485,.456,.406],'f')) / np.array([.229,.224,.225],'f')
    sx, sy, vis = session.run(None, {session.get_inputs()[0].name:x.transpose(2,0,1)[None]})
    logits = np.stack((sx[0],sy[0]),axis=1)
    bins = np.linspace(-.5,1.5,logits.shape[-1],dtype='f')
    truth = (points[:,:2]*scale+shift)/192
    tips = [4,8,12,16,20]
    def errors(pred):
        return np.linalg.norm(pred-truth,axis=1)*1.5
    pred = (softmax(logits/.25,axis=-1)*bins).sum(-1)
    err = errors(pred)
    cost = np.linalg.norm(pred[tips,None,:]-truth[None,tips,:],axis=-1)*1.5
    match = linear_sum_assignment(cost>.05)
    return dict(train_metric=(err<=.12).mean(),all05=(err<=.05).mean(),
                tips12=(err[tips]<=.12).mean(),tips05=(err[tips]<=.05).mean(),
                anonymous05=(cost[match]<=.05).mean(),argmax05=(errors(bins[logits.argmax(-1)])[tips]<=.05).mean(),
                temp1_05=(errors((softmax(logits,axis=-1)*bins).sum(-1))[tips]<=.05).mean(),
                confident_misses=((err[tips]>.05)&(expit(vis[0,tips])>.9)).mean(),
                gross=(err[tips]>.15).mean(), **{f'tip{i}':float(err[i]<=.05) for i in tips})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    args = p.parse_args()
    opt = ort.SessionOptions()
    opt.intra_op_num_threads=3
    session = ort.InferenceSession(str(args.model),opt,providers=['CPUExecutionProvider'])
    groups = {}
    rng = np.random.default_rng(42)
    with ZipFile('data/frei_eval/val_rgb.zip') as z:
        for i in range(31000,32560):
            v = int(rng.integers(1,4))
            box,pts = parse_label(z.read(f'{i:08d}.txt').decode(),224,224)
            if not (pts[:,2]==2).all():
                continue
            img = cv2.imdecode(np.frombuffer(z.read(f'{i+32560*v:08d}.jpg'),np.uint8),1)
            row = score(session,img,box,pts)
            xy = pts[:,:2]
            tips = xy[4::4]
            a,b = np.triu_indices(5,1)
            near = np.linalg.norm(tips[a]-tips[b],axis=1).min()<.08*np.ptp(xy,axis=0).max()
            order = tips[:,0].argsort().tolist()
            names = ['all','near' if near else 'apart']
            if order in ([0,4,1,3,2],[2,3,1,4,0]):
                names.append('target_order')
            for name in names:
                groups.setdefault(name,[]).append(row)
    print(json.dumps({name:dict(n=len(rows),**{k:round(float(np.mean([r[k] for r in rows]))*100,2)
                       for k in rows[0]}) for name,rows in groups.items()},indent=2))


if __name__=='__main__':
    main()
