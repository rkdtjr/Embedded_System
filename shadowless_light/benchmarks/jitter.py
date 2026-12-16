"""Paired webcam replay. No images or control messages leave this process."""
import json
import time
from pathlib import Path
import cv2
import numpy as np
from shadowless_ai.backends.twostage_backend import TwoStageAmodalBackend, _softmax
from shadowless_ai.camera import OpenCVCameraSource

TITLE = 'Hand jitter | Cropfix + FPN 192'
POSES = ['Normal / open', 'Normal / pinch', 'Close / open', 'Close / pinch']
MODES = ['live', 'fixed_box', 'fixed_angle', 'fixed_both']
ROOT = Path('runs/simcc_pose')
TIPS = [4,8]


class CaptureLogits:
    def __init__(self, session):
        self.session = session

    def run(self, *args):
        outputs = self.session.run(*args)
        self.axes = np.stack([_softmax(x[0,TIPS]) for x in outputs[:2]],axis=1)
        return outputs


def backend():
    model = TwoStageAmodalBackend(ROOT/'cropfix_1215/best_256_ncnn_model',
                                  ROOT/'fpn_1216/crop/best.onnx', align=True)
    model._pose_sess = CaptureLogits(model._pose_sess)
    return model


def peak_stats(p):
    # Last axis is a SimCC distribution. Only distinct local maxima count.
    entropy = -(p*np.log2(np.maximum(p,1e-30))).sum(-1)
    local = (p > np.pad(p[...,:-1],[(0,0)]*(p.ndim-1)+[(1,0)])) & (
        p >= np.pad(p[...,1:],[(0,0)]*(p.ndim-1)+[(0,1)]))
    peaks = np.where(local,p,0)
    indices = np.argsort(peaks,axis=-1)[...,-2:]
    second,first = np.moveaxis(np.take_along_axis(peaks,indices,-1),-1,0)
    gap = np.abs(indices[...,1]-indices[...,0]) * (second>0)
    return entropy,second/np.maximum(first,1e-30),gap


def direction(det):
    v = det.landmarks_px[9,:2]-det.landmarks_px[0,:2]
    return np.arctan2(v[1],v[0]) if v.any() else -np.pi/2


def median_angle(angles):
    center = np.angle(np.exp(1j*angles).mean())
    return center + np.median(np.angle(np.exp(1j*(angles-center))))


def analyze(model, records, progress=lambda x: None, shifts=None):
    ids = np.array([i for i,(_,d,_) in enumerate(records) if d is not None])
    pairs = np.diff(ids)==1
    report = dict(frames=len(records),detected=len(ids),pairs=int(pairs.sum()))
    if pairs.sum()<5:
        return report
    boxes = np.stack([records[i][1].bbox_xyxy for i in ids])
    angles = np.array([direction(records[i][1]) for i in ids])
    fixed_box = np.median(boxes,axis=0)
    a = median_angle(angles)
    fixed = np.zeros((21,2),'f')
    fixed[9] = [np.cos(a),np.sin(a)]
    sides = (boxes[:,2:]-boxes[:,:2]).max(1)
    side = float(max(1,np.median(sides)))
    def diff(v):
        return np.diff(v,axis=0)[pairs]
    def rms(v):
        return np.sqrt(np.mean(np.square(v),axis=0))
    report.update(side_px=side, interval_ms=float(np.median(diff([records[i][2] for i in ids]))*1000),
                  center_rms_px=float(rms(np.linalg.norm(diff((boxes[:,2:]+boxes[:,:2])/2),axis=1))),
                  side_rms_px=float(rms(diff(sides))), angle_rms_deg=float(rms(np.degrees(diff(np.unwrap(angles))))))
    report["detector_steps"] = dict(pair_end=ids[1:][pairs].tolist(),
        center_px=np.linalg.norm(diff((boxes[:,2:]+boxes[:,:2])/2),axis=1).tolist(),
        side_px=diff(sides).tolist(),angle_deg=np.degrees(diff(np.unwrap(angles))).tolist())
    for mode in MODES:
        points,probs,visibility = [],[],[]
        for j,i in enumerate(ids):
            rgb,d,_ = records[i]
            box = fixed_box if mode in ('fixed_box','fixed_both') else d.bbox_xyxy
            lm = fixed if mode in ('fixed_angle','fixed_both') else d.landmarks_px
            xy,vis = model.pose_on_box(rgb,box,lm)
            points.append(xy if shifts is None else xy-shifts[i])
            probs.append(model._pose_sess.axes)
            visibility.append(vis)
            if j%10==0:
                progress((MODES.index(mode)+j/len(ids))/4)
        step = np.linalg.norm(diff(points),axis=-1)
        per_joint = rms(step)
        tips = step[:,TIPS]
        ent,ratio,gap = peak_stats(np.array(probs))
        report[mode] = dict(joint_rms_px=per_joint.tolist(),joint_rms_pct=(100*per_joint/side).tolist(),
            tip_rms_px=float(np.sqrt(np.mean(tips**2))),tip_p95_px=float(np.percentile(tips,95)),
            pinch_distance_rms_px=float(rms(diff(np.linalg.norm(np.array(points)[:,4]-np.array(points)[:,8],axis=1)))),
            visible_fraction=(np.array(visibility)[:,TIPS]>=.5).mean(0).tolist(),
            entropy_bits=ent.mean(0).tolist(),secondary_ratio=ratio.mean(0).tolist(),
            peak_gap_bins=gap.mean(0).tolist(),
            trace=dict(frame=ids.tolist(),entropy_bits=ent.tolist(),secondary_ratio=ratio.tolist(),
                       peak_gap_bins=gap.tolist(),tip_step_px=tips.tolist(),pair_end=ids[1:][pairs].tolist()))
    return report


def synthetic(model, rgb):
    # Same source image, known translation and brightness variation, no hand motion.
    rng = np.random.default_rng(42)
    shifts = rng.integers(-2,3,(20,2))
    rows = []
    for i,(x,y) in enumerate(shifts):
        img = cv2.warpAffine(rgb,np.float32([[1,0,x],[0,1,y]]),rgb.shape[1::-1],borderMode=cv2.BORDER_REPLICATE)
        img = cv2.convertScaleAbs(img,alpha=float(rng.uniform(.97,1.03)))
        d = max(model._detector.detect(img),key=lambda d:d.score,default=None)
        rows.append((img,d,i/30))
    return analyze(model,rows,shifts=shifts)


def show(img, title, msg, frac=0):
    view = cv2.flip(cv2.cvtColor(img,cv2.COLOR_RGB2BGR),1)
    canvas = cv2.copyMakeBorder(view,72,8,0,0,cv2.BORDER_CONSTANT,value=(30,25,20))
    cv2.putText(canvas,title,(13,27),0,.68,(210,245,255),2,cv2.LINE_AA)
    cv2.putText(canvas,msg,(13,55),0,.52,(185,230,160),1,cv2.LINE_AA)
    cv2.line(canvas,(0,68),(int(frac*view.shape[1]),68),(50,205,255),4)
    cv2.imshow(TITLE,canvas)
    key=cv2.waitKey(1)&255
    if key in (27,ord('q')) or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)<1:
        raise KeyboardInterrupt
    return key


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--compare', action='store_true')
    compare = parser.parse_args().compare
    if compare:
        from benchmarks import crop_stability
    measure = crop_stability.analyze if compare else analyze
    model=backend()
    cam=OpenCVCameraSource()
    dest=Path('results/crop_stability' if compare else 'results/jitter')/time.strftime('%Y%m%d-%H%M%S')
    dest.mkdir(parents=True,exist_ok=True)
    print(dest,flush=True)
    try:
        for idx,pose in enumerate(POSES,1):
            title=f'{idx}/4   {pose}'
            start=None
            rows=[]
            while True:
                ok,img=cam.read()
                if not ok:
                    raise RuntimeError('Camera read failed')
                now=time.monotonic()
                det=max(model._detector.detect(img),key=lambda d:d.score,default=None)
                status='Hand detected' if det else 'No hand'
                if start is None:
                    if show(img,title,f'{status}    SPACE  start     Q  exit')==32:
                        start=now+2
                    continue
                t=now-start
                if t<0:
                    show(img,title,f'Get ready   {-t:.1f}s    {status}')
                elif t<5:
                    rows.append((img,det,now))
                    show(img,title,f'Hold still   {5-t:.1f}s    {status}',t/5)
                else:
                    result=measure(model,rows,lambda p:show(img,title,'Analyzing ...  You can relax',p))
                    if not result.get('pairs',0) >= 5:
                        start=None
                        rows.clear()
                        print('Insufficient consecutive detections, retry',pose,flush=True)
                        continue
                    if not compare:
                        good=[r[0] for r in rows if r[1] is not None]
                        show(img,title,'Testing small image changes ...',1)
                        result['synthetic']=synthetic(model,good[len(good)//2])
                        del good
                    result['pose']=pose
                    path=dest/f'{idx}.json'
                    path.write_text(json.dumps(result,indent=1))
                    if compare:
                        print(pose,[round(result[k]['rms'],2) for k in crop_stability.MODES],flush=True)
                    else:
                        print(pose, [round(result[k]['tip_rms_px'],2) for k in MODES],flush=True)
                    rows.clear()
                    break
        show(img,'Done  /  4 of 4','Saved measurements only. Closing ...',1)
        cv2.waitKey(1500)
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
        model.close()
        cv2.destroyAllWindows()


if __name__=='__main__':
    main()
