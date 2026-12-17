"""3D hand pose model: single-scale MobileNetV4 backbone + 3-layer Transformer decoder."""
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
from torch import nn
from torch.nn import functional as F

from train.pose_data import AmodalHandCropDataset

BACKBONE = "mobilenetv4_conv_medium.e500_r256_in1k"
OUTPUTS = ["simcc_x", "simcc_y", "vis_logits", "world_xyz_m", "relative_z"]


def _sincos_2d(h: int, w: int, dim: int) -> torch.Tensor:
    quarter = dim // 4
    omega = 1.0 / (10000.0 ** (torch.arange(quarter, dtype=torch.float32) / quarter))
    ys = torch.linspace(-1.0, 1.0, h)
    xs = torch.linspace(-1.0, 1.0, w)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ang_x = gx.reshape(-1, 1) * (np.pi * omega.view(1, -1))
    ang_y = gy.reshape(-1, 1) * (np.pi * omega.view(1, -1))
    return torch.cat((ang_x.sin(), ang_x.cos(), ang_y.sin(), ang_y.cos()), dim=-1).unsqueeze(0)


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim: int = 128, heads: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.qkv = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 3 * dim))
        self.mix = nn.Linear(dim, dim)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        )

    def forward(self, token: torch.Tensor) -> torch.Tensor:
        q, k, v = (
            self.qkv(token)
            .reshape(-1, 21, 3, self.heads, self.dim // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        mixed = F.scaled_dot_product_attention(q, k, v)
        token = token + self.mix(mixed.transpose(1, 2).reshape(-1, 21, self.dim))
        return token + self.ff(token)


class TransformerDecoderBlock(nn.Module):
    def __init__(self, dim: int = 128, heads: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim)
        self.to_kv = nn.Linear(dim, 2 * dim)
        self.cross_out = nn.Linear(dim, dim)
        self.self_block = SelfAttentionBlock(dim, heads)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        b = q.shape[0]
        qh = self.to_q(self.norm_q(q)).reshape(b, 21, self.heads, self.head_dim).transpose(1, 2)
        k, v = (
            self.to_kv(self.norm_kv(kv))
            .reshape(b, -1, 2, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        cross = F.scaled_dot_product_attention(qh, k, v).transpose(1, 2).reshape(b, 21, self.dim)
        q = q + self.cross_out(cross)
        return self.self_block(q)


class HandPose3D(nn.Module):
    """Single-scale MobileNetV4 (stride 16) + 3-layer Transformer decoder for 21-joint 2D/3D pose.

    3D outputs are wrist-relative in aligned crop axes (meters); Z increases away from the camera.
    """

    pos_2d: torch.Tensor

    def __init__(self, pretrained: bool = True, layers: int = 3, dim: int = 128, heads: int = 4) -> None:
        super().__init__()
        self.body = timm.create_model(BACKBONE, pretrained=pretrained, features_only=True, out_indices=(-2,))
        info: Any = self.body.feature_info
        in_ch = int(info.channels()[-1])
        assert int(info.reduction()[-1]) == 16
        self.kv_proj = nn.Conv2d(in_ch, dim, 1)
        self.kv_norm = nn.LayerNorm(dim)
        self.register_buffer("pos_2d", _sincos_2d(12, 12, dim))
        self.joint_q = nn.Parameter(torch.randn(1, 21, dim) * 0.02)
        self.dec_blocks = nn.ModuleList(TransformerDecoderBlock(dim, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.x = nn.Linear(dim, 384)
        self.y = nn.Linear(dim, 384)
        self.vis = nn.Linear(dim, 1)
        self.spatial = nn.Linear(dim, 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        feat = self.body(x)[0]
        kv = self.kv_norm(self.kv_proj(feat).flatten(2).transpose(1, 2)) + self.pos_2d
        q = self.joint_q.expand(x.shape[0], -1, -1)
        for block in self.dec_blocks:
            q = block(q, kv)
        token = self.norm(q)
        pos = self.spatial(token).float()
        pos = pos - pos[:, :1]
        return (
            self.x(token),
            self.y(token),
            self.vis(token).squeeze(-1),
            pos[:, :, :3] * 0.1,
            pos[:, :, 3] * 0.5,
        )


class PoseRows(Sequence[tuple[Path, np.ndarray, np.ndarray]]):
    def __init__(self, filename: Path | str) -> None:
        self.data = np.load(filename, mmap_mode="r", allow_pickle=False)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: Any) -> Any:
        r = self.data[i]
        return Path(r["path"].decode()), r["box"], r["points"]


class HandPoseDataset(AmodalHandCropDataset):
    def __init__(self, index: Path | str, train: bool, fast: bool) -> None:
        self.rows = PoseRows(index)
        super().__init__(self.rows, align=True, augment=train, uint8_hwc=fast)

    def with_crop_targets(self, sample: tuple, idx: int, rotation: np.ndarray, flipped: bool, side: float) -> tuple:
        target = self.rows.data[idx]["spatial"].copy()
        target[:, :2] = target[:, :2] @ rotation.T
        if flipped:
            target[:, 0] *= -1
        target[:, 3] /= side
        return (*sample, torch.from_numpy(target))


def objective(out, xy, flags, target, simcc):
    loss2 = simcc(*out[:3], xy, flags)[0]
    # Exclude joint 0 (identically zero wrist) and match native scales across channels.
    valid = torch.isfinite(target[:, 1:]).all(-1)
    delta = torch.cat(
        (
            (out[3][:, 1:] - target[:, 1:, :3]) / 0.1,
            (out[4][:, 1:].unsqueeze(-1) - target[:, 1:, 3:]) / 0.5,
        ),
        dim=-1,
    )
    # Mask before abs so unlabeled rows have no gradient.
    delta = torch.where(valid.unsqueeze(-1), delta, 0.0)
    loss3 = delta.abs().sum() / (4 * valid.sum().clamp_min(1))
    return loss2 + loss3
