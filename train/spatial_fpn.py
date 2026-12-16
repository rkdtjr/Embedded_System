from typing import Any

import timm
from torch import nn
from torch.nn import functional as F

MED = 'mobilenetv4_conv_medium.e500_r256_in1k'


def refine():
    return nn.Sequential(nn.Conv2d(64,64,3,padding=1,groups=64,bias=False),
                         nn.BatchNorm2d(64),nn.SiLU(),nn.Conv2d(64,64,1,bias=False),
                         nn.BatchNorm2d(64),nn.SiLU())


class SpatialFPN(nn.Module):
    def __init__(self, full, pretrained=True):
        super().__init__()
        self.body = timm.create_model('mobilenetv4_conv_small.e2400_r224_in1k' if full else MED,
                                      pretrained=pretrained,features_only=True,out_indices=(-4,-3,-2,-1))
        info: Any = self.body.feature_info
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

    def features(self,x):
        feats = self.body(x)[::-1]
        z = self.proj[0](feats[0])
        pooled = z.mean((2,3))
        for i,block in enumerate(self.blocks):
            z = block(self.proj[i+1](feats[i+1])+F.interpolate(z,scale_factor=2,mode='nearest'))
        return self.maps(z), pooled

    def forward(self, x) -> tuple[Any, ...]:
        m, pooled = self.features(x)
        state = self.vis(pooled)
        pose = self.x(m.mean(2)), self.y(m.mean(3)), state[:, :21]
        return (*pose, state[:, 21:]) if self.full else pose


