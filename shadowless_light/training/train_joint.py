"""Train or time a fixed slice of the joint model. Profiling never saves weights."""
import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from training.joint_pose import JointPose, JointDataset, OUTPUTS, objective
from training.pose_data import IMAGENET_MEAN, IMAGENET_STD, AmodalSimCCLoss, decode_simcc, seed_worker


def export(model, path):
    model.cpu().eval()
    torch.onnx.export(model, (torch.zeros(1, 3, 192, 192),), str(path), input_names=['image'],
                      output_names=OUTPUTS, opset_version=17, dynamo=False)


def loader(args, train, fast):
    split = 'train' if train else 'val'
    ds = JointDataset(args.index / (split+'.npy'), train, fast)
    return DataLoader(ds, batch_size=args.batch, shuffle=train, num_workers=args.workers,
                      pin_memory=True, generator=torch.Generator().manual_seed(args.seed),
                      worker_init_fn=seed_worker,
                      persistent_workers=fast and args.workers > 0)


class Batches:
    def __init__(self, mode):
        self.fast = mode != 'baseline'
        self.dtype = torch.bfloat16 if mode == 'bf16' else torch.float16
        self.mean = torch.as_tensor(IMAGENET_MEAN, device='cuda')
        self.std = torch.as_tensor(IMAGENET_STD, device='cuda')

    def __call__(self, batch):
        x, xy, flags, spatial = (v.cuda(non_blocking=True) for v in batch)
        if self.fast:
            x = ((x.float()/255 - self.mean)/self.std).permute(0,3,1,2)
        return x, xy, flags, spatial


@torch.no_grad()
def evaluate(model, val, prepare):
    model.eval()
    tally = torch.zeros(7, device='cuda', dtype=torch.float64)
    for batch in val:
        x, xy, flags, spatial = prepare(batch)
        out = model(x)
        hits = (decode_simcc(*out[:3])[0]-xy).norm(dim=-1) <= .05
        visible = flags >= 1.5
        ok = hits & visible
        valid = torch.isfinite(spatial[:, 1:]).all(-1)
        error = (out[3][:, 1:] - spatial[:, 1:, :3]).norm(dim=-1) * 1000
        dz = (out[4][:, 1:] - spatial[:, 1:, 3]).abs() * 192
        tally += torch.stack((ok.sum(), visible.sum(), ok[:,4::4].sum(), visible[:,4::4].sum(),
                              error.masked_fill(~valid,0).sum(), dz.masked_fill(~valid,0).sum(), valid.sum()))
    p,n,t,k,mm,z,m = tally.tolist()
    metrics = dict(pck=p/n, tips=t/k, mpjpe_mm=mm/m, relative_z_crop_px=z/m)
    if not all(map(math.isfinite,metrics.values())):
        raise ValueError(metrics)
    return metrics


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def run(args, mode):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    prepare = Batches(mode)
    train = loader(args, True, prepare.fast)
    val = loader(args, False, prepare.fast)
    model = JointPose().cuda()
    if prepare.fast:
        model.to(memory_format=torch.channels_last)
    criterion = AmodalSimCCLoss().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-4,
                            fused=True if prepare.fast else None)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler('cuda', enabled=prepare.dtype == torch.float16, init_scale=1024.)
    print('start',mode,'params',sum(p.numel() for p in model.parameters()),
          'data',len(train.dataset),len(val.dataset),'steps',len(train),flush=True)  # type: ignore[arg-type]
    best = -1.
    best_mm = math.inf
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, args.epochs+1):
        model.train()
        total = torch.zeros((),device='cuda')
        begin = now()
        previous = begin
        measure = begin
        elapsed = 0.0
        wait_time = 0.0
        steps_run = 0
        for i, batch in enumerate(train, 1):
            steps_run = i
            if args.profile:
                wait_time += time.perf_counter() - previous
            x, xy, flags, spatial = prepare(batch)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=prepare.dtype):
                outputs = model(x)
                loss = objective(outputs, xy, flags, spatial, criterion)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            total += loss.detach()
            if not prepare.fast:
                loss.item()  # Original per-step synchronization in train_fpn.
            if args.profile:
                if i == args.warmup:
                    print(mode,'warmup',i,'loss',total.item()/i,'s',now()-begin,flush=True)
                    measure = now()
                    wait_time = 0.
                if i == args.warmup + args.steps:
                    elapsed = now()-measure
                    break
                previous = time.perf_counter()
            elif i == 1 or i%250 == 0:
                print(epoch,i,'loss',total.item()/i,'s',now()-begin,flush=True)
        elapsed_train = now() - begin
        mean_loss = total.item() / max(1, steps_run)
        if not math.isfinite(mean_loss):
            raise ValueError('nonfinite loss')
        tick = now()
        metrics = evaluate(model, val, prepare)
        val_sec = now()-tick
        if args.profile:
            step = elapsed/args.steps
            result = dict(mode=mode, seed=args.seed, batch=args.batch, workers=args.workers, steps=args.steps,
                          host_loader_wait_ms=wait_time*1000/args.steps,
                          warmup=args.warmup, loss=mean_loss, step_ms=step*1000,
                          samples_s=args.batch/step, val_s=val_sec, scale=scaler.get_scale(),
                          peak_gib=torch.cuda.max_memory_allocated()/2**30,
                          epoch_s=step*len(train)+val_sec, **metrics)
            print(json.dumps(result), flush=True)
            return
        sched.step()
        print(json.dumps(dict(epoch=epoch,loss=mean_loss,train_s=elapsed_train,val_s=val_sec,**metrics)))
        checkpoint = dict(epoch=epoch,state_dict=model.state_dict(),**metrics)
        if metrics['pck'] > best:
            best = metrics['pck']
            torch.save(checkpoint,args.out/'best.pt')
        if metrics['mpjpe_mm'] < best_mm:
            best_mm = metrics['mpjpe_mm']
            torch.save(checkpoint,args.out/'best_3d.pt')
    for stem in ('best','best_3d'):
        model.load_state_dict(torch.load(args.out/(stem+'.pt'),map_location='cpu',weights_only=True)['state_dict'])
        export(model,args.out/(stem+'.onnx'))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--index',type=Path,required=True)
    action=p.add_mutually_exclusive_group(required=True)
    action.add_argument('--profile',action='store_true')
    action.add_argument('--out',type=Path)
    p.add_argument('--mode',choices=['baseline','fast','bf16'],default='fast')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--steps',type=int,default=80)
    p.add_argument('--warmup',type=int,default=20)
    args=p.parse_args()
    if min(args.epochs,args.steps,args.warmup,args.batch)<1:
        p.error("counts must be positive")
    if args.profile:
        count = len(np.load(args.index/'train.npy',mmap_mode='r'))
        if (args.steps+args.warmup)*args.batch>count:
            p.error("profile must fit in one epoch")
    else:
        args.out.mkdir(exist_ok=False,parents=True)
    cv2.setNumThreads(1)
    run(args,args.mode)


if __name__=='__main__':
    main()
