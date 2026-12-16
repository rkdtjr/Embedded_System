"""Two application checks on HInt VAL. Never opens a camera or control socket."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

from shadowless_ai.postproc import PostProcessor
from shadowless_ai.run import HAND_CONNECTIONS, build_backend, parse_args
from shadowless_ai.tracker import HybridTargetTracker

SIZE = (640, 360)
ROOT = Path('runs/simcc_pose')
DETECTOR = ROOT / 'cropfix_1215/best_256_ncnn_model'
POSE = {'A0': ROOT / 'fpn_1216/crop/best.onnx', 'A2': ROOT / 'roi_1216/A2/best.onnx'}
GRIPS = Path(__file__).with_name('hint_grips.txt')


def model(name):
    opts = ['--det-conf', '0.30', '--pose-conf', '0.30']
    if name == 'MP':
        opts += ['--pose', 'data/models/hand_landmarker.task']
    else:
        opts += ['--detector', str(DETECTOR), '--det-imgsz', '256', '--det-threads', '2', '--pose-threads', '2']
        if name == 'Hybrid':
            opts += ['--pose', 'data/models/hand_landmarks_detector.tflite']
        else:
            opts += ['--pose', str(POSE.get(name, name)), '--align', '--smooth-rotation']
    return build_backend(parse_args(opts))


def inside(xy):
    return ((xy >= 0) & (xy < SIZE)).all(axis=1)


def score(gt, known, pred, shown, tolerance):
    """Same anatomical ID and near the label. Missing and invented points both cost."""
    truth = known & inside(gt)
    if pred is None:
        return 0.
    guessed = known & shown & inside(pred)
    hit = truth & guessed & (np.linalg.norm(gt - pred, axis=1) <= tolerance)
    return 2 * int(hit.sum()) / max(1, int(truth.sum() + guessed.sum()))


def window(center, height, shape):
    wh = height * np.array([16/9, 1.])
    if (wh > shape).any():
        return None
    return np.r_[np.clip(center-wh/2, 0, shape-wh), height]


def project(xy, view):
    return (xy - view[:2]) * (SIZE[1]/view[2])


def cases(z):
    keys = {Path(k).name: k for k in z.namelist() if k.endswith('.json') and
            ('/VAL_newdays_img/' in k or '/VAL_epick_img/' in k)}
    grips = GRIPS.read_text().splitlines()
    others = sorted(set(keys) - set(grips))
    np.random.default_rng(42).shuffle(others)
    used = {k.split('_frame')[0] for k in grips}
    n = 0
    for name in grips + others:
        partial = name not in grips
        source = name.split('_frame')[0]
        if partial and source in used:
            continue
        key = keys[name]
        row, = json.loads(z.read(key))
        xy = np.asarray(row['keypoints'], float).reshape(21, 2)
        known = (np.asarray(row['existence']) > 0) & np.isfinite(xy).all(1)
        side = np.ptp(xy[known], axis=0).max()
        if partial and (not known.all() or side < 180):
            continue
        im = cv2.imdecode(np.frombuffer(z.read(key[:-5] + '.jpg'), np.uint8), 1)
        if im is None:
            raise ValueError(name)
        shape = np.array(im.shape[1::-1])
        center = (xy[known].max(0) + xy[known].min(0))/2
        start = window(center, min(1.8*side, shape[1], shape[0]*9/16), shape)
        if start is None:
            raise ValueError(name)
        if not partial:
            yield 'grip', name, im, xy, known, side, [start]
            continue
        if not inside(project(xy, start)).all():
            continue
        # Choose without model outputs. Alternate one and two fingers and vary the anchor.
        end = None
        for tip in np.roll([8, 4, 12, 16, 20], -n % 5):
            if row['occlusion'][tip]:
                continue
            for factor in (.44, .34, .26, .20):
                view = window(xy[tip], side*factor, shape)
                mask = inside(project(xy, view))
                if not mask[0] and mask.sum() >= 2 and mask[1:].reshape(5,4).any(1).sum() == 1+n%2:
                    end = view
                    break
            if end is not None:
                break
        if end is None:
            continue
        used.add(source)
        # Settling frames exceed the five-frame hold. Only the last frame is scored.
        yield 'partial', name, im, xy, known, side, [*np.linspace(start, end, 12), *([end]*6)]
        n += 1
        if n == len(grips):
            return
    raise ValueError(f'Only {n} partial cases')


def track(name, backend, frames):
    tracker = HybridTargetTracker()
    rotated = name not in ('MP', 'Hybrid')
    post = PostProcessor() if not rotated or backend.has_joint_depth else None
    tracker.smooth_kpts_enabled = post is None
    if rotated:
        if backend.rotation_filter:
            backend.toggle_rotation()
        backend.toggle_rotation()
    clock = None
    out = None
    with ExitStack() as stack:
        # Replay the same video clock for ROI rotation, independent of host CPU load.
        if rotated:
            clock = stack.enter_context(patch('shadowless_ai.backends.twostage_backend.time'))
        for i, frame in enumerate(frames):
            t = i/15.
            if clock is not None:
                clock.monotonic.return_value = t
            detections = backend.detect(frame)
            if post:
                detections = post(detections, t)
            out = tracker.update(detections, t)
    if out is None:
        return None, None
    d = out.detection
    if not out.valid or d is None or d.hold or d.landmarks_px is None:
        return None, None
    visible = np.ones(21, bool) if d.landmarks_conf is None else d.landmarks_conf >= .5
    return d.landmarks_px, visible


def tile(im, xy, mask, title):
    pic = cv2.resize(im, (320,180), interpolation=cv2.INTER_AREA)
    if xy is not None:
        pts = np.rint(xy/2).astype(int)
        mask = mask & inside(xy)
        for a,b in HAND_CONNECTIONS:
            if mask[a] and mask[b]:
                cv2.line(pic, tuple(pts[a]), tuple(pts[b]), (60,255,100), 2)
        for j in np.flatnonzero(mask):
            cv2.circle(pic, tuple(pts[j]), 3, (255,120,0), -1)
            cv2.putText(pic, str(j), tuple(pts[j]+[2,-2]), 0, .32, (0,255,255), 1)
    pic = cv2.copyMakeBorder(pic, 23,0,0,0,cv2.BORDER_CONSTANT)
    cv2.putText(pic, title, (6,16), 0, .5, (245,245,245), 1, cv2.LINE_AA)
    return pic


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', default=['MP','Hybrid','A0','A2'])
    p.add_argument('--out', type=Path, default=Path('results/grip_partial'))
    args = p.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    rows = []
    with ZipFile('data/hint/partial.zip') as z, ExitStack() as stack:
        nets = {}
        for name in args.models:
            net = model(name)
            stack.callback(net.close)
            nets[name] = net
        for group,key,im,xy,known,side,views in cases(z):
            frames = []
            for view in views:
                mat = np.column_stack((np.eye(2),-view[:2])) * (SIZE[1]/view[2])
                frames.append(cv2.warpAffine(im, mat, SIZE)[:,:,::-1].copy())
            gt = project(xy, views[-1])
            tolerance = .10 * min(side*SIZE[1]/views[-1][2], SIZE[1])
            bg = frames[-1][:,:,::-1]
            tiles = [tile(bg,None,None,group), tile(bg,gt,known,'HInt')]
            metrics = {}
            for name,net in nets.items():
                pred, mask = track(name,net,frames)
                f1 = score(gt, known, pred, mask, tolerance)
                metrics[name] = dict(f1=f1, missing=pred is None)
                label = 'miss' if pred is None else f'{100*f1:.1f}'
                tiles.append(tile(bg,pred,mask,Path(name).stem+'  '+label))
            file = f'{len(rows):03}.jpg'
            if not cv2.imwrite(str(args.out/file), np.hstack(tiles)):
                raise OSError(file)
            rows.append(dict(group=group,key=key,file=file,window=views[-1].tolist(),
                             frames=len(frames),tolerance_px=tolerance,
                             fingers=int((known & inside(gt))[1:].reshape(5,4).any(1).sum()),
                             metrics=metrics))
            if len(rows)%10 == 0:
                print(len(rows),flush=True)
    (args.out/'scores.json').write_text(json.dumps(rows,indent=2))
    from benchmarks.task_report import report
    report(args.out)


if __name__ == '__main__':
    main()
