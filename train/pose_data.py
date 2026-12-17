"""Shared amodal hand crop dataset, SimCC loss, decoding, and worker seeding."""
from collections.abc import Sequence
from pathlib import Path
import random
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from shadowless_ai.models.amodal_range import AMODAL_MAX, AMODAL_MIN

NUM_KEYPOINTS = 21
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_worker(_worker_id: int) -> None:
    """Seed NumPy and Python RNGs per DataLoader worker so forked workers diverge."""
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def decode_simcc(
    simcc_x: torch.Tensor,
    simcc_y: torch.Tensor,
    vis_logits: torch.Tensor,
    *,
    temperature: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sub-pixel expectation decoding from 1D SimCC logits to [-0.5, 1.5] crop coords."""
    num_bins = simcc_x.shape[-1]
    bins = torch.linspace(AMODAL_MIN, AMODAL_MAX, num_bins, device=simcc_x.device, dtype=simcc_x.dtype)
    px = F.softmax(simcc_x / temperature, dim=-1)
    py = F.softmax(simcc_y / temperature, dim=-1)
    coords = torch.stack([(px * bins).sum(dim=-1), (py * bins).sum(dim=-1)], dim=-1)
    return coords, torch.sigmoid(vis_logits)


def camera_edge(img, box, points, edge, fraction):
    """Crop before alignment, preserving all known joints in camera coordinates."""
    h, w = img.shape[:2]
    frame = np.array([0, 0, w, h])
    axis = edge % 2
    delta = fraction * (box[axis + 2] - box[axis])
    frame[edge] = round(box[edge] + (delta if edge < 2 else -delta))
    lo = np.maximum(frame[:2], 0)
    hi = np.minimum(frame[2:], [w, h])
    clipped = np.concatenate((np.maximum(box[:2], lo), np.minimum(box[2:], hi)))
    inside = ((points[:, :2] >= lo) & (points[:, :2] < hi)).all(axis=1)
    if np.min(clipped[2:] - clipped[:2]) < 6 or (inside & (points[:, 2] >= 1.5)).sum() < 3:
        return img, box, points
    shifted = points.copy()
    shifted[:, :2] -= lo
    shifted[~inside & (points[:, 2] > 0.5), 2] = 1
    return img[lo[1]:hi[1], lo[0]:hi[0]], clipped - np.tile(lo, 2), shifted


class AmodalHandCropDataset(Dataset):
    """Online 2D crop dataset generating full, edge-clipped, and close-up amodal hand crops."""

    def __init__(
        self,
        items: Sequence[tuple[Path, np.ndarray, np.ndarray]],
        *,
        img_size: int = 192,
        augment: bool = True,
        align: bool = False,
        p_edge: float = 1.0 / 3.0,
        p_closeup: float = 1.0 / 3.0,
        uint8_hwc: bool = False,
    ) -> None:
        self.items = items
        self.img_size = img_size
        self.augment = augment
        self.align = align
        self.p_edge = p_edge
        self.p_closeup = p_closeup
        self.uint8_hwc = uint8_hwc
        axis = np.linspace(0.0, 1.0, img_size, dtype=np.float32)
        self._grid_x, self._grid_y = np.meshgrid(axis, axis)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Any:
        img_path, bbox_n, kpts_n = self.items[idx]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise ValueError(f"Unreadable image: {img_path}")
        img = bgr if self.uint8_hwc else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        bbox = bbox_n.copy()
        bbox[[0, 2]] *= w
        bbox[[1, 3]] *= h
        kpts = kpts_n.copy()
        kpts[:, 0] *= w
        kpts[:, 1] *= h

        u = float(np.random.rand()) if self.augment else 1.0
        if self.augment and self.p_closeup <= u < self.p_closeup + self.p_edge:
            img, bbox, kpts = camera_edge(img, bbox, kpts, np.random.randint(4), np.random.uniform(0.2, 0.7))

        bx1, by1, bx2, by2 = [float(v) for v in bbox]
        bw, bh = max(bx2 - bx1, 8.0), max(by2 - by1, 8.0)
        cx, cy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
        base_side = max(bw, bh)

        angle_deg = 0.0
        if self.augment:
            if u < self.p_closeup:
                scale_mult = float(np.random.uniform(0.60, 1.15))
                cx += float(np.random.uniform(-0.25, 0.25)) * bw
                cy += float(np.random.uniform(-0.25, 0.25)) * bh
            else:
                scale_mult = float(np.random.uniform(1.30, 1.90))
                cx += float(np.random.uniform(-0.12, 0.12)) * bw
                cy += float(np.random.uniform(-0.12, 0.12)) * bh
            angle_deg = float(np.random.uniform(-45.0, 45.0))
        else:
            scale_mult = 1.50

        if self.align and min(kpts[0, 2], kpts[9, 2]) > 0:
            dx, dy = kpts[9, :2] - kpts[0, :2]
            if dx or dy:
                angle_deg += float(np.degrees(np.arctan2(dy, dx))) + 90.0

        side = max(base_side * scale_mult, 24.0)
        scale = self.img_size / side
        M = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)
        M[0, 2] += self.img_size * 0.5 - cx
        M[1, 2] += self.img_size * 0.5 - cy

        crop = cv2.warpAffine(
            img,
            M,
            (self.img_size, self.img_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        if self.uint8_hwc:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        ones = np.ones((NUM_KEYPOINTS, 1), dtype=np.float32)
        pts_crop = (np.hstack([kpts[:, :2], ones]) @ M.T).astype(np.float32) / float(self.img_size)
        known = kpts[:, 2] > 0.5
        vis_mask = (
            (kpts[:, 2] >= 1.5)
            & (pts_crop[:, 0] >= 0.0)
            & (pts_crop[:, 0] <= 1.0)
            & (pts_crop[:, 1] >= 0.0)
            & (pts_crop[:, 1] <= 1.0)
        )

        # Left<->right mirror preserves 0..20 anatomical joint indices.
        flipped = self.augment and np.random.rand() < 0.5
        if flipped:
            crop = np.ascontiguousarray(crop[:, ::-1])
            pts_crop[:, 0] = 1.0 - pts_crop[:, 0]

        if self.augment:
            do_bc = np.random.rand() < 0.6
            do_wb = np.random.rand() < 0.5
            do_spot = np.random.rand() < 0.35
            if do_bc or do_wb or do_spot:
                crop_f = crop.astype(np.float32)
                if do_bc:
                    alpha = float(np.random.uniform(0.75, 1.25))
                    beta = float(np.random.uniform(-20.0, 20.0))
                    crop_f = crop_f * alpha + beta
                if do_wb:
                    gain = np.random.uniform(0.85, 1.15, size=(1, 1, 3)).astype(np.float32)
                    crop_f = crop_f * gain
                if do_spot:
                    sx = float(np.random.uniform(0.0, 1.0))
                    sy = float(np.random.uniform(0.0, 1.0))
                    sigma = float(np.random.uniform(0.22, 0.55))
                    amp = (
                        float(np.random.uniform(0.20, 0.50))
                        if np.random.rand() < 0.7
                        else float(np.random.uniform(-0.35, -0.15))
                    )
                    d2 = (self._grid_x - sx) ** 2 + (self._grid_y - sy) ** 2
                    spot = np.exp(-0.5 * d2 / (sigma * sigma))[..., None]
                    crop_f = crop_f * (1.0 + amp * spot)
                crop = np.clip(crop_f, 0.0, 255.0).astype(np.uint8)

            if np.random.rand() < 0.25:
                in_pts = pts_crop[vis_mask]
                if len(in_pts) > 0:
                    anchor = in_pts[int(np.random.randint(len(in_pts)))]
                    ax = float(anchor[0] + np.random.uniform(-0.10, 0.10)) * self.img_size
                    ay = float(anchor[1] + np.random.uniform(-0.10, 0.10)) * self.img_size
                else:
                    ax = float(np.random.uniform(0.25, 0.75)) * self.img_size
                    ay = float(np.random.uniform(0.25, 0.75)) * self.img_size
                half_len = float(np.random.uniform(0.225, 0.55)) * self.img_size
                theta = float(np.random.uniform(0.0, np.pi))
                dx, dy = np.cos(theta) * half_len, np.sin(theta) * half_len
                p1 = (int(round(ax - dx)), int(round(ay - dy)))
                p2 = (int(round(ax + dx)), int(round(ay + dy)))
                thickness = int(np.random.randint(8, 23))
                color = tuple(int(c) for c in np.random.randint(0, 256, size=3))
                cv2.line(crop, p1, p2, color, thickness=thickness, lineType=cv2.LINE_AA)

            if np.random.rand() < 0.15:
                n_patches = int(np.random.randint(1, 3))
                area_total = float(self.img_size * self.img_size)
                for _ in range(n_patches):
                    area = float(np.random.uniform(0.03, 0.10)) * area_total
                    aspect = float(np.random.uniform(0.5, 2.0))
                    pw = max(6, min(self.img_size // 2, int(round(np.sqrt(area * aspect)))))
                    ph = max(6, min(self.img_size // 2, int(round(np.sqrt(area / aspect)))))
                    x0 = int(np.random.randint(0, self.img_size - pw + 1))
                    y0 = int(np.random.randint(0, self.img_size - ph + 1))
                    crop[y0 : y0 + ph, x0 : x0 + pw] = np.random.randint(0, 256, size=3, dtype=np.uint8)

        if self.uint8_hwc:
            x_tensor = torch.from_numpy(crop)
        else:
            x = (crop.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            x_tensor = torch.from_numpy(x.transpose(2, 0, 1))
        coords_tensor = torch.from_numpy(pts_crop.astype(np.float32))
        flags = np.where(~known, 0.0, np.where(vis_mask, 2.0, 1.0)).astype(np.float32)
        sample = x_tensor, coords_tensor, torch.from_numpy(flags)
        return self.with_crop_targets(sample, idx, M[:, :2] / scale, flipped, side)

    def with_crop_targets(self, sample, idx, rotation, flipped, side):
        return sample


class AmodalSimCCLoss(nn.Module):
    """1D Gaussian KL-divergence SimCC loss with exponential distance decay for amodal joints."""

    def __init__(self, num_bins: int = 384, sigma: float = 2.5, tau: float = 0.35, vis_weight: float = 0.5) -> None:
        super().__init__()
        self.num_bins = num_bins
        self.sigma = sigma
        self.tau = tau
        self.vis_weight = vis_weight
        self.register_buffer("bin_idx", torch.arange(num_bins, dtype=torch.float32))

    def _gaussian_1d(self, coords_1d: torch.Tensor) -> torch.Tensor:
        scaled = (coords_1d - AMODAL_MIN) / (AMODAL_MAX - AMODAL_MIN) * (self.num_bins - 1)
        bin_idx: torch.Tensor = self.bin_idx  # type: ignore[assignment]
        diff = bin_idx.view(1, 1, -1) - scaled.unsqueeze(-1)
        g = torch.exp(-0.5 * (diff / self.sigma).pow(2))
        return g / (g.sum(dim=-1, keepdim=True) + 1e-8)

    def forward(
        self,
        simcc_x: torch.Tensor,
        simcc_y: torch.Tensor,
        vis_logits: torch.Tensor,
        gt_coords: torch.Tensor,
        gt_flags: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        in_amodal_range = (
            (gt_flags > 0.5)
            & (gt_coords[..., 0] >= AMODAL_MIN)
            & (gt_coords[..., 0] <= AMODAL_MAX)
            & (gt_coords[..., 1] >= AMODAL_MIN)
            & (gt_coords[..., 1] <= AMODAL_MAX)
        )
        dx_out = torch.clamp(-gt_coords[..., 0], min=0.0) + torch.clamp(gt_coords[..., 0] - 1.0, min=0.0)
        dy_out = torch.clamp(-gt_coords[..., 1], min=0.0) + torch.clamp(gt_coords[..., 1] - 1.0, min=0.0)
        d_out = torch.hypot(dx_out, dy_out)
        weights = in_amodal_range.float() * torch.exp(-d_out / self.tau)

        tx = self._gaussian_1d(gt_coords[..., 0].clamp(AMODAL_MIN, AMODAL_MAX))
        ty = self._gaussian_1d(gt_coords[..., 1].clamp(AMODAL_MIN, AMODAL_MAX))

        kl_x = F.kl_div(F.log_softmax(simcc_x, dim=-1), tx, reduction="none").sum(dim=-1)
        kl_y = F.kl_div(F.log_softmax(simcc_y, dim=-1), ty, reduction="none").sum(dim=-1)
        coord_loss = ((kl_x + kl_y) * weights).sum() / (weights.sum() + 1e-6)

        in_frame = (gt_flags >= 1.5).float()
        known = (gt_flags > 0.5).float()
        vis_bce = F.binary_cross_entropy_with_logits(vis_logits, in_frame, reduction="none")
        vis_loss = (vis_bce * known).sum() / (known.sum() + 1e-6)

        total = coord_loss + self.vis_weight * vis_loss
        return total, coord_loss, vis_loss
