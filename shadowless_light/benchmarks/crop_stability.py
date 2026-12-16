"""Matched static replay and controlled 1 Hz translation, without saving images."""
import numpy as np
import cv2
from benchmarks.jitter import direction, TIPS
from shadowless_ai.filters import OneEuroFilterArray

MODES = ('raw','rotation','crop','joints')


class CropFilter:
    def __init__(self):
        self.filter = OneEuroFilterArray()
        self.theta = None

    def update(self, det, t):
        angle = direction(det)
        if self.theta is not None:
            angle = self.theta + np.angle(np.exp(1j*(angle-self.theta)))
        self.theta = angle
        box = det.bbox_xyxy
        center = (box[:2]+box[2:])*.5
        side = max(24.,max(box[2:]-box[:2]))
        # Scale radians to displacement in pixels at a 160px radius.
        x,y,s,a = self.filter.filter(np.array([*center,side,160*angle]),t)
        lm = np.zeros((21,2),np.float32)
        lm[9] = [np.cos(a/160),np.sin(a/160)]
        return np.array([x-s/2,y-s/2,x+s/2,y+s/2]),lm


def replay(model, records, progress):
    crop = CropFilter()
    joints = OneEuroFilterArray()
    out = np.full((len(records),4,21,2),np.nan)
    for i,(img,det,t) in enumerate(records):
        if i%6==0:
            progress(i/len(records))
        if det is None:
            crop = CropFilter()
            joints.reset()
            continue
        box,lm = crop.update(det,t)
        raw = model.pose_on_box(img,det.bbox_xyxy,det.landmarks_px)[0]
        out[i,0] = raw
        out[i,1] = model.pose_on_box(img,det.bbox_xyxy,lm)[0]
        out[i,2] = model.pose_on_box(img,box,lm)[0]
        out[i,3] = joints.filter(raw,t)
    return out


def analyze(model, records, progress):
    valid = np.array([d is not None for _,d,_ in records])
    pairs = valid[1:] & valid[:-1]
    if pairs.sum()<5:
        return {}
    out = replay(model,records,lambda p:progress(.55*p))
    diff = np.diff(out,axis=0)[pairs]
    step = np.linalg.norm(diff,axis=-1)
    gap = np.linalg.norm(out[:,:,4]-out[:,:,8],axis=-1)
    report = dict(frames=len(records),detected=int(valid.sum()),pairs=int(pairs.sum()),
                  interval_ms=float(np.median(np.diff([t for _,_,t in records]))*1000))
    for i,name in enumerate(MODES):
        v = step[:,i,TIPS]
        report[name] = dict(rms=float(np.sqrt(np.mean(v**2))),p95=float(np.percentile(v,95)),
            joint_rms=np.sqrt(np.mean(step[:,i]**2,axis=0)).tolist(),
            gap_rms=float(np.sqrt(np.mean(np.diff(gap[:,i])[pairs]**2))))
    idx = np.flatnonzero(valid)[valid.sum()//2]
    img = records[idx][0]
    # Translate the whole static image by +/-24px for 2.5 cycles at 30 fps.
    # Fit the final two cycles to estimate phase delay and amplitude response.
    seq=[]
    for i in range(75):
        if i%6==0:
            progress(.55+.16*i/75)
        dx = 24*np.sin(2*np.pi*i/30)
        moved = cv2.warpAffine(img,np.float32([[1,0,dx],[0,1,0]]),img.shape[1::-1],
                               borderMode=cv2.BORDER_REPLICATE)
        det = max(model._detector.detect(moved),key=lambda d:d.score,default=None)
        seq.append((moved,det,i/30))
    pred = replay(model,seq,lambda p:progress(.71+.29*p))[15:,:,TIPS,0].mean(-1)
    report['motion'] = response(pred)
    return report


def response(pred):
    phase = 2*np.pi*np.arange(15,75)/30
    fit = np.column_stack([np.sin(phase),np.cos(phase),np.ones_like(phase)])
    ok = np.isfinite(pred).all(1)
    result = {'samples':int(ok.sum())}
    if ok.sum()<45:
        return result
    coeff = np.linalg.lstsq(fit[ok],pred[ok],rcond=None)[0]
    residual = np.sqrt(np.mean((fit[ok]@coeff-pred[ok])**2,axis=0))
    for j,key in enumerate(MODES):
        s,c = coeff[:2,j]
        result[key] = dict(lag_ms=float(np.arctan2(-c,s)*1000/(2*np.pi)),
                           gain=float(np.hypot(s,c)/24),residual_px=float(residual[j]))
    return result
