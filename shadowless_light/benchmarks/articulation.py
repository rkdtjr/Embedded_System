"""Non-thumb PIP/DIP bends, in degrees from straight. No user footage."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from benchmarks.public_pose import parse_label


def angles(x):
    x = np.asarray(x, dtype=float)
    finger = x[..., 5:, :].reshape(*x.shape[:-2], 4, 4, x.shape[-1])
    v = np.diff(finger, axis=-2)
    length = np.linalg.norm(v, axis=-1)
    v /= np.maximum(length[..., None], 1e-10)
    cos = (v[..., 1:, :] * v[..., :-1, :]).sum(-1)
    return np.degrees(np.arccos(cos.clip(-1, 1))), np.minimum(length[..., :-1], length[..., 1:])


def distribution(x):
    a, _ = angles(x)
    pip = a[..., 0]
    return dict(n=len(x), mean_deg=a.mean(0).round(1).tolist(),
                pip60_pct=((pip >= 60).mean(0)*100).round(1).tolist(),
                pip60_count=np.bincount((pip >= 60).sum(1), minlength=5).tolist(),
                mixed=int(((pip.max(1) >= 60) & (pip.min(1) <= 25)).sum()))


def audit(frei):
    from benchmarks.interhand_order import records
    ids = {int(p.stem.split('_')[-1]) for p in Path('data/extra/interhand/labels/train').glob('*.txt')}
    selected = {item['id']: item['xyz'] for item, _ in records() if item['id'] in ids}
    assert len(selected) == len(ids) > 0
    np.savez_compressed('results/interhand_xyz.npz', ids=list(selected), xyz=list(selected.values()))
    return {'frei_train': distribution(frei[:31000]), 'interhand_sample': distribution(list(selected.values()))}


def evaluate(model, frei, size):
    import cv2
    from shadowless_ai.backends.yolo_backend import YOLOHandBackend
    backend = YOLOHandBackend(model, imgsz=size)
    gt, pred, actual, matched = [], [], [], []
    with ZipFile('data/frei_eval/val_rgb.zip') as z:
        for i in range(31000, 32560):
            if f'{i:08d}.txt' not in z.namelist():
                continue
            box, pts = parse_label(z.read(f'{i:08d}.txt').decode(), 224, 224)
            data = z.read(f'{i + (1+i%3)*32560:08d}.jpg')
            img = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
            det = max(backend.detect(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),key=lambda d:d.score, default=None)
            ok = False
            if det is not None:
                b = det.bbox_xyxy
                inter = np.maximum(np.minimum(box[2:],b[2:])-np.maximum(box[:2],b[:2]),0).prod()
                area = np.prod(box[2:]-box[:2])+np.prod(b[2:]-b[:2])-inter
                ok = inter >= .3*area
            matched.append(ok)
            gt.append(np.where(pts[:,2:] == 2, pts[:,:2], np.nan))
            pred.append(det.landmarks_px if ok else np.full((21,2),np.nan))
            actual.append(frei[i])
    a, length = angles(gt)
    b, bl = angles(pred)
    true, _ = angles(actual)
    valid = length >= 3
    # Separate large physical bends that also have a clear 2D bend.
    bent = valid & (true >= 60) & (a >= 45)
    straight = valid & (true <= 25) & (a <= 25)
    result = dict(frames=len(gt), matched=sum(map(int, matched)))
    for j,name in enumerate(['PIP','DIP']):
        mask = bent[:,:,j]
        seen = mask & (bl[:,:,j] > 1e-5)
        flat = seen & (b[:,:,j] <= 25)
        result[name] = dict(bent=int(mask.sum()), measurable=int(seen.sum()),
            predicted_straight=int(flat.sum()), retained45=int((seen & (b[:,:,j]>=45)).sum()),
            bent_mae_deg=float(abs(a[:,:,j]-b[:,:,j])[seen].mean()) if seen.any() else None,
            straight=int(straight[:,:,j].sum()), false_bend=int((straight[:,:,j] & (b[:,:,j]>=45)).sum()),
            by_finger_seen=seen.sum(0).tolist(),by_finger_flat=flat.sum(0).tolist())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--size',type=int,default=256)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    xyz = np.array(json.loads(Path('data/frei_eval/training_xyz.json').read_text()))
    result = evaluate(args.model,xyz,args.size) if args.model else audit(xyz)
    args.out.write_text(json.dumps(result,indent=2))
    print(result)
