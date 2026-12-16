"""Train aligned 192px pose or single-pass 320px hand presence and pose."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from training.spatial_fpn import SpatialFPN
from training.train_simcc_pose import (AmodalHandCropDataset, _load_pose_index,
                                       AmodalSimCCLoss, decode_simcc)


def dataset(root, split, full, roi_dir=None, extra_train=()):
    rows = _load_pose_index(root, split)
    if split == 'train' and extra_train:
        seen = {p.stem for p, _, _ in rows}
        held_out = {p.stem for p in (root/'labels/val').glob('*.txt')}
        for source in extra_train:
            extra = _load_pose_index(source, split)
            if not extra:
                raise ValueError(f'No training samples in {source}')
            added = overlap = 0
            for row in extra:
                key = row[0].stem
                if key in held_out:
                    overlap += 1
                elif key not in seen:
                    rows.append(row)
                    seen.add(key)
                    added += 1
            print(source, 'loaded', len(extra), 'added', added, 'val overlaps', overlap,
                  'duplicates', len(extra)-added-overlap)
    if roi_dir:
        if full:
            raise ValueError("ROI training requires crop mode")
        with (roi_dir/f'{split}.jsonl').open() as f:
            cache = {r['id']: r for r in map(json.loads, f) if 'box' in r}
        matched, angles = [], []
        for path, gt, pts in rows:
            r = cache.get(path.stem)
            if r is None:
                continue
            b = np.array(r['box'], dtype=np.float32)
            inter = np.maximum(0, np.minimum(gt[2:], b[2:])-np.maximum(gt[:2], b[:2])).prod()
            union = (gt[2:]-gt[:2]).prod() + (b[2:]-b[:2]).prod() - inter
            if inter < .3 * union:
                continue
            matched.append((path, b, pts))
            angles.append(r['angle'])
        print(split, 'matched', len(matched), 'of', len(rows))
        return AmodalHandCropDataset(matched, augment=split=='train', roi_angles=angles,
                                     p_edge=0., p_closeup=0.)
    if full:
        rows += [(p, np.array([0,0,1,1], 'f'), np.zeros((21,3),'f'))
                 for p in sorted((root/'images'/split).glob('bg_*.jpg'))]
    return AmodalHandCropDataset(rows, img_size=320 if full else 192, align=not full,
                                 augment=split=='train', full_frame=full)


def objective(outputs, xy, flags, criterion):
    loss = criterion(*outputs[:3], xy, flags)[0]
    if len(outputs) == 4:
        present = (flags > .5).any(1)
        loss = loss + F.binary_cross_entropy_with_logits(outputs[3][:,0], present.float())
    return loss


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    tally = torch.zeros(6, device='cuda')
    for x, xy, flags in loader:
        out = model(x.cuda(non_blocking=True))
        xy, flags = xy.cuda(), flags.cuda()
        visible = flags >= 1.5
        known = (flags > .5).any(1)
        found = out[3][:,0] >= 0 if model.full else known
        pred = decode_simcc(*out[:3])[0]
        hits = ((pred-xy).norm(dim=-1) <= .05) & visible & found[:,None]
        tally += torch.stack([hits.sum(),visible.sum(),hits[:,4::4].sum(),
                              visible[:,4::4].sum(),(found & ~known).sum(),(~known).sum()])
    n,v,t,k,fp,bg = tally.tolist()
    return n/v, t/k, fp/max(1,bg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['crop','full'])
    parser.add_argument('--data',type=Path,default=Path('runs/simcc_pose/bend_1215/data'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=60)
    parser.add_argument('--roi-dir', type=Path)
    parser.add_argument('--init', type=Path)
    parser.add_argument('--extra-train', type=Path, nargs='+', default=[])
    args = parser.parse_args()
    full = args.mode=='full'
    size = 320 if full else 192
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    args.out.mkdir(parents=True,exist_ok=True)
    train, val = [DataLoader(dataset(args.data,s,full,args.roi_dir,args.extra_train),batch_size=128,shuffle=s=='train',
                             pin_memory=True,num_workers=8) for s in ('train','val')]
    print(args.mode,len(train.dataset),len(val.dataset))
    model = SpatialFPN(full, pretrained=args.init is None).cuda()
    if args.init:
        model.load_state_dict(torch.load(args.init,map_location='cpu',weights_only=True)['state_dict'])
        print('initial PCK05, tips, bg_fp', evaluate(model,val))
    opt = torch.optim.AdamW(model.parameters(),lr=.0001 if args.init else .001,weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=1e-5)
    scaler = torch.amp.GradScaler('cuda')
    criterion = AmodalSimCCLoss(size*2).cuda()
    best = -1.
    for epoch in range(1,args.epochs+1):
        start = time.monotonic()
        model.train()
        total = 0.
        for i,(x,xy,flags) in enumerate(train,1):
            x,xy,flags = (v.cuda(non_blocking=True) for v in (x,xy,flags))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                loss = objective(model(x),xy,flags,criterion)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            if i in (1,100,300) or i % 500 == 0:
                print(f'epoch {epoch} batch {i}/{len(train)} loss {total/i:.4f} elapsed={time.monotonic()-start:.1f}s')
        sched.step()
        pck,tips,fp = evaluate(model,val)
        print(f'Epoch {epoch}/{args.epochs} loss={total/i:.4f} PCK05={pck:.4f} tips={tips:.4f} bg_fp={fp:.4f} {time.monotonic()-start:.1f}s')
        if pck > best:
            best = pck
            torch.save(dict(state_dict=model.state_dict(),full=full,epoch=epoch,pck=pck,
                            tips=tips,bg_fp=fp),args.out/'best.pt')
    model.load_state_dict(torch.load(args.out/'best.pt',map_location='cpu',weights_only=True)['state_dict'])
    names = ['simcc_x','simcc_y','vis_logits'] + (['presence_logits'] if full else [])
    torch.onnx.export(model.cpu().eval(),torch.zeros(1,3,size,size),str(args.out/'best.onnx'),
                      input_names=['image'], output_names=names,opset_version=17,dynamo=False)
    (args.out/'done').touch()


if __name__=='__main__':
    main()
