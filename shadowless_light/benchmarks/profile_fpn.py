"""Bounded GPU timing probe. Random weights, no checkpoint output."""
import gc
import json
import time
from pathlib import Path
import cv2
import numpy as np
import timm
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from training.train_simcc_pose import (AmodalHandCropDataset, AmodalSimCCLoss,
    AmodalSimCCPose, _load_pose_index, decode_simcc)

MED = 'mobilenetv4_conv_medium.e500_r256_in1k'


def refine():
    return nn.Sequential(nn.Conv2d(64,64,3,padding=1,groups=64,bias=False),
                         nn.BatchNorm2d(64),nn.SiLU(),nn.Conv2d(64,64,1,bias=False),
                         nn.BatchNorm2d(64),nn.SiLU())


class ProbeFPN(nn.Module):
    def __init__(self, full):
        super().__init__()
        self.body = timm.create_model('mobilenetv4_conv_small' if full else MED,
                                      pretrained=False,features_only=True,out_indices=(-4,-3,-2,-1))
        info = self.body.feature_info
        print(info.channels(),info.reduction(),flush=True)
        assert info.reduction() == [4,8,16,32]
        self.proj = nn.ModuleList(nn.Conv2d(c,64,1) for c in reversed(info.channels()))
        self.blocks = nn.ModuleList(refine() for _ in range(3))
        self.maps = nn.Conv2d(64,21,1)
        side = 80 if full else 48
        self.x = nn.Linear(side,side*8)
        self.y = nn.Linear(side,side*8)
        self.vis = nn.Linear(64,22 if full else 21)
        self.full = full

    def forward(self,x):
        feats = self.body(x)[::-1]
        z = self.proj[0](feats[0])
        state = self.vis(z.mean((2,3)))
        for i,block in enumerate(self.blocks):
            z = block(self.proj[i+1](feats[i+1])+F.interpolate(z,scale_factor=2,mode='nearest'))
        m = self.maps(z)
        return self.x(m.mean(2)),self.y(m.mean(3)),state[:,:21],state[:,21:]


def run(name,bs,sets):
    full = name=='full'
    size = 320 if full else 192
    model = (AmodalSimCCPose(MED,pretrained=False) if name=='base' else ProbeFPN(full)).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    scaler = torch.amp.GradScaler('cuda')
    loss_fn = AmodalSimCCLoss(size*2).cuda()
    result = dict(name=name,batch=bs,params=sum(p.numel() for p in model.parameters()))
    torch.cuda.reset_peak_memory_stats()
    for train,(items,bg) in zip((True,False),sets):
        stage = 'train' if train else 'val'
        model.train(train)
        data = list(items)
        if full:
            data = [(p,np.array([0,0,1,1],dtype='f'),k) for p,_,k in data+bg]
        ds = AmodalHandCropDataset(data,img_size=size,augment=train,align=not full,
                                   p_closeup=0 if full else .2,p_edge=0 if full else .35)
        loader = DataLoader(ds,batch_size=bs,num_workers=8,pin_memory=True,shuffle=True)
        steps = 80 if train else 30
        start = time.perf_counter()
        laps = []
        with torch.set_grad_enabled(train):
            for i,(x,xy,flags) in enumerate(loader):
                x,xy,flags = (v.cuda(non_blocking=True) for v in (x,xy,flags))
                if train:
                    opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda',enabled=train):
                    out = model(x)
                    loss = loss_fn(*out[:3],xy,flags)[0]
                    if full:
                        loss = loss + F.binary_cross_entropy_with_logits(out[3][:,0],(flags>0).any(1).float())
                if train:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    pred = decode_simcc(*out[:3])[0]
                    ((pred-xy).norm(dim=-1)<.08).sum().item()
                if not np.isfinite(loss.item()):
                    raise ValueError('nonfinite loss')
                if i==9 or (i>=10 and (i+1)%10==0):
                    torch.cuda.synchronize()
                    laps.append(time.perf_counter())
                if i==steps+9:
                    break
        sec = (laps[-1]-laps[0])/steps
        result[stage] = dict(n=len(ds),ms=round(sec*1000,2),imgs=round(bs/sec),
                            epoch=round(len(loader)*sec,2),warm=round(laps[0]-start,2),
                            blocks_ms=(np.diff(laps)*100).round(2).tolist(),
                            peak_gib=round(torch.cuda.max_memory_allocated()/2**30,2),
                            reserved_gib=round(torch.cuda.max_memory_reserved()/2**30,2))
        print(name,stage,result[stage],flush=True)
    print('RESULT',json.dumps(result),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    print(torch.cuda.get_device_name(),flush=True)
    root = Path('runs/simcc_pose/bend_1215/data')
    sets = []
    for split in ['train','val']:
        bg = [(p,None,np.zeros((21,3),'f')) for p in (root/'images'/split).glob('bg_*.jpg')]
        sets.append((_load_pose_index(root,split),bg))
    for name in ['base','crop','full']:
        for bs in [128,64,32]:
            gc.collect()
            torch.cuda.empty_cache()
            try:
                run(name,bs,sets)
                break
            except torch.cuda.OutOfMemoryError:
                print(name,bs,'OOM',flush=True)
