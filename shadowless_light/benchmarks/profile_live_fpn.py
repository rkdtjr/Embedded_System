"""Measure actual Cropfix + FPN 192 on a V4L2 webcam, saving timings only."""
from pathlib import Path
import argparse
from time import monotonic
import cv2
import numpy as np
from shadowless_ai.backends.twostage_backend import TwoStageAmodalBackend
from shadowless_ai.camera import OpenCVCameraSource, LatestWebcam
from shadowless_ai.run import draw_hud
from shadowless_ai.tracker import HybridTargetTracker


def now():
    return monotonic()*1000


def timed(obj,name,stats,key):
    fn=getattr(obj,name)
    def measure(*args,**kwargs):
        start=now()
        output=fn(*args,**kwargs)
        stats[key]=stats.get(key,0.)+now()-start
        return output
    setattr(obj,name,measure)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--latest',action='store_true')
    parser.add_argument('--count',type=int,default=360)
    parser.add_argument('--yolo-threads',type=int)
    parser.add_argument('--pose-threads',type=int,default=4)
    parser.add_argument('--ncnn', action='store_true')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--compare',action='store_true',help='Alternate two tuned webcam configurations')
    parser.add_argument('--public',action='store_true',help='Use public hand frames paced by the webcam')
    args=parser.parse_args()
    args.frames=[]
    if args.public:
        from benchmarks.public_pose import base_samples
        for group in base_samples(Path('data/datasets'),10,42).values():
            for sample in group:
                rgb=cv2.cvtColor(cv2.imread(str(sample.image_path)),cv2.COLOR_BGR2RGB)
                h,w=rgb.shape[:2]
                scale=min(640/w,480/h)
                mat=np.float32([[scale,0,320-scale*w/2],[0,scale,240-scale*h/2]])
                args.frames.append(cv2.warpAffine(rgb,mat,(640,480)))
    if args.compare:
        args.latest=True
        trials=[(2,2,False),(2,4,True)]
        if args.public:
            trials.insert(0,(6,4,False))
        for i,(y,p,ncnn) in enumerate(trials+trials[::-1]):
            args.yolo_threads=y
            args.ncnn=ncnn
            args.pose_threads=p
            prefix="paced" if args.public else "live"
            args.out=Path(f"results/{prefix}_pair_{i}.csv")
            print('NCNN' if ncnn else 'ORT',args.out)
            if not profile(args):
                break
    else:
        profile(args)


def profile(args):
    root=Path('runs/simcc_pose')
    pose=root/'fpn_1216/crop'/('ncnn/model.ncnn.param' if args.ncnn else 'best.onnx')
    backend=TwoStageAmodalBackend(root/'cropfix_1215/best_256_ncnn_model',
                                  pose,align=True,detector_threads=args.yolo_threads,pose_threads=args.pose_threads)
    backend.toggle_rotation()
    stats={}
    timed(backend._detector,'detect',stats,'yolo')
    timed(backend,'_smooth_direction',stats,'angle')
    timed(backend,'pose_on_box',stats,'pose')
    timed(backend._pose_sess,'run',stats,'pose_net')
    cam=OpenCVCameraSource()
    tracker=HybridTargetTracker(track_mode='always',coast_timeout_sec=0)
    tracker.smooth_kpts_enabled=False
    rows=[]
    print(cam._cap.getBackendName(),cam._cap.get(cv2.CAP_PROP_BUFFERSIZE),cam._cap.get(cv2.CAP_PROP_FPS))
    if args.latest:
        cam=LatestWebcam(cam)
    window='FPN 192 - webcam timing - Q stops'
    if args.frames:
        window='Public hand test - camera timing only'
    try:
        prev=now()
        fps=0.
        for i in range(args.count+60):
            ok,img=cam.read()
            ts=cam.timestamp_ms
            t=now()
            if not ok or not -5<t-ts<10000:
                raise RuntimeError('Invalid camera read or timestamp')
            if args.frames:
                img=args.frames[i%len(args.frames)]
            stats.clear()
            dets=backend.detect(img)
            d=now()
            out=tracker.update(img,dets,t/1000)
            r=now()
            vis=draw_hud(img,out,fps,backend.name,True,filter_on=False)
            cv2.putText(vis,'Warmup' if i<60 else f'{i-59}/{args.count} ' + ('NCNN' if args.ncnn else 'ORT'),(10,450),0,.7,(0,255,255),2)
            cv2.imshow(window,vis)
            key=cv2.waitKey(1)
            end=now()
            fps=.9*fps+.1*1000/max(.1,end-prev)
            if i>=60:
                rows.append([len(dets),ts,t-prev,t-ts,*(stats.get(k,0.) for k in ('yolo','angle','pose','pose_net')),
                             d-t,r-d,end-r,r-ts,end-ts,end-prev])
            prev=end
            if key==ord('q'):
                break
    finally:
        cam.close()
        backend.close()
        cv2.destroyAllWindows()
    if not rows:
        return
    a=np.array(rows)
    fields='hands ts read age yolo angle pose pose_net inference tracker gui result preview cycle'.split()
    np.savetxt(args.out or ('results/live_fpn_latest.csv' if args.latest else 'results/live_fpn.csv'),a,delimiter=',',header=','.join(fields))
    print('frames',len(a),'fps',1000/a[:,-1].mean(),'detections',np.unique(a[:,0],return_counts=True))
    for group in [a,a[a[:,0]==1]]:
        print('n',len(group))
        if len(group):
            for key,values in zip(fields[2:],group.T[2:]):
                print(key,*np.percentile(values,[50,95]).round(3))

    return key != ord('q')


if __name__=='__main__':
    main()
