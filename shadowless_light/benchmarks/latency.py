"""WSL V4L2 webcam latency probe. No image logging or control messages."""
from pathlib import Path
from time import monotonic
from threading import Condition, Thread, Event
import cv2
import numpy as np
from shadowless_ai.run import draw_hud
from shadowless_ai.camera import OpenCVCameraSource
from shadowless_ai.tracker import HybridTargetTracker
from shadowless_ai.backends.twostage_backend import TwoStageAmodalBackend

def now():
    return monotonic()*1000

def probe(model, latest, force_pose):
    cam = OpenCVCameraSource()
    tracker = HybridTargetTracker(track_mode='always')
    stop = Event()
    condition = Condition()
    slot = []
    def capture():
        ok, img = cam.read()
        return img if ok else None, cam._cap.get(cv2.CAP_PROP_POS_MSEC)
    def producer():
        while not stop.is_set():
            pair = capture()
            with condition:
                slot[:] = [pair]
                condition.notify()
    worker = Thread(target=producer, daemon=True)
    if latest:
        worker.start()
    rows = []
    prev = now()
    try:
        for i in range(90):
            if latest:
                with condition:
                    if not condition.wait_for(lambda: bool(slot), timeout=5):
                        raise TimeoutError
                    img, ts = slot.pop()
            else:
                img, ts = capture()
            t = now()
            if img is None:
                continue
            if not -5 < t-ts < 10000:
                raise RuntimeError('V4L2 timestamp outside monotonic clock range')
            dets = model._detector.detect(img)
            d = now()
            if not dets and force_pose:
                model.pose_on_box(img,np.array([150,60,490,400]),np.zeros((21,2)))
            for det in dets:
                det.landmarks_px,det.landmarks_conf = model.pose_on_box(img,det.bbox_xyxy,det.landmarks_px)
            p = now()
            out = tracker.update(img,dets,t/1000)
            r = now()
            vis = draw_hud(img,out,1000/max(1,t-prev),model.name,True,filter_on=True)
            cv2.imshow('Latency probe - Q to stop',vis)
            key=cv2.waitKey(1)
            end=now()
            if key==ord('q'):
                return False
            if i>=10:
                rows.append([len(dets),t-prev,t-ts,d-t,p-d,r-p,end-r,r-ts,end-ts,end-prev])
            prev=end
    finally:
        stop.set()
        if latest:
            worker.join()
        cam.close()
    a=np.array(rows)
    print('latest',latest,'force minimum one pose',force_pose,'frames',len(a),'actual detections',np.unique(a[:,0],return_counts=True))
    for col,values in zip('read age yolo pose tracker gui result preview cycle'.split(),a.T[1:]):
        print(col,*np.percentile(values,[50,95]).round(1))
    return True

if __name__=='__main__':
    root=Path('runs/simcc_pose')
    model=TwoStageAmodalBackend(root/'aligned_1212/yolo/best_256_ncnn_model',root/'edge_1215/best_simcc_192.onnx',align=True)
    try:
        for mode in [(False,False),(False,True),(True,True)]:
            if not probe(model,*mode):
                break
    finally:
        model.close()
        cv2.destroyAllWindows()
