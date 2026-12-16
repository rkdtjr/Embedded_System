"""Aligned SimCC with 21 joint tokens, metric XYZ and image-plane depth."""
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from training.pose_data import AmodalHandCropDataset
from training.spatial_fpn import SpatialFPN

OUTPUTS = ["simcc_x", "simcc_y", "vis_logits", "world_xyz_m", "relative_z"]


class JointPose(SpatialFPN):
    """The 3D outputs are wrist-relative, in crop axes. Z increases away from the camera."""
    def __init__(self, pretrained=True):
        super().__init__(False, pretrained)
        self.embedding = nn.Sequential(nn.LayerNorm(48*48), nn.Linear(48*48, 128))
        self.joint_id = nn.Parameter(torch.randn(1, 21, 128) * .02)
        self.qkv = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 3*128))
        self.mix = nn.Linear(128, 128)
        self.ff = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 512),
                                nn.GELU(), nn.Linear(512, 128))
        self.norm = nn.LayerNorm(128)
        self.x = nn.Linear(128, 384)
        self.y = nn.Linear(128, 384)
        self.vis = nn.Linear(128, 1)
        self.spatial = nn.Linear(128, 4)

    def forward(self, x):
        maps, _ = self.features(x)
        token = self.embedding(maps.flatten(2)) + self.joint_id
        q, k, v = self.qkv(token).reshape(-1, 21, 3, 4, 32).permute(2, 0, 3, 1, 4).unbind(0)
        mixed = F.scaled_dot_product_attention(q, k, v)
        token = token + self.mix(mixed.transpose(1, 2).reshape(-1, 21, 128))
        token = self.norm(token + self.ff(token))
        pos = self.spatial(token).float()
        pos = pos - pos[:, :1]
        return (self.x(token), self.y(token), self.vis(token).squeeze(-1),
                pos[:, :, :3]*.1, pos[:, :, 3]*.5)


class PoseRows(Sequence[tuple[Path, np.ndarray, np.ndarray]]):
    def __init__(self, filename):
        self.data = np.load(filename, mmap_mode='r', allow_pickle=False)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: Any) -> Any:
        r = self.data[i]
        return Path(r['path'].decode()), r['box'], r['points']


class JointDataset(AmodalHandCropDataset):
    def __init__(self, index, train, fast):
        self.rows = PoseRows(index)
        super().__init__(self.rows, align=True, augment=train, uint8_hwc=fast)

    def with_crop_targets(self, sample, idx, rotation, flipped, side):
        target = self.rows.data[idx]['spatial'].copy()
        target[:, :2] = target[:, :2] @ rotation.T
        if flipped:
            target[:, 0] *= -1
        target[:, 3] /= side
        return (*sample, torch.from_numpy(target))


def objective(out, xy, flags, target, simcc):
    loss2 = simcc(*out[:3], xy, flags)[0]
    # Exclude joint 0 (identically zero wrist) and match native scales across channels.
    valid = torch.isfinite(target[:, 1:]).all(-1)
    delta = torch.cat(((out[3][:, 1:] - target[:, 1:, :3]) / .1,
                       (out[4][:, 1:].unsqueeze(-1) - target[:, 1:, 3:]) / .5), dim=-1)
    # Mask before abs so unlabeled rows have no gradient.
    delta = torch.where(valid.unsqueeze(-1), delta, 0.)
    loss3 = delta.abs().sum() / (4 * valid.sum().clamp_min(1))
    return loss2 + loss3
