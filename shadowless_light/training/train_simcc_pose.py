import argparse
import json

from shadowless_ai.models.direct_pose import DirectPose, DirectLoss
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from shadowless_ai.models.simcc_pose import (
    AMODAL_MAX,
    AMODAL_MIN,
    NUM_KEYPOINTS,
    AmodalSimCCPose,
    decode_simcc,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _load_pose_index(dataset_dir: Path, split: str) -> list[tuple[Path, np.ndarray, np.ndarray]]:
    """Return list of (image_path, bbox_xyxy_norm, kpts_norm_21x3)."""
    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    items: list[tuple[Path, np.ndarray, np.ndarray]] = []
    for lbl_path in sorted(lbl_dir.glob("*.txt")):
        text = lbl_path.read_text().strip()
        if not text:
            continue
        img_path = img_dir / f"{lbl_path.stem}.jpg"
        if not img_path.exists():
            img_path = img_dir / f"{lbl_path.stem}.png"
            if not img_path.exists():
                continue
        for line in text.splitlines():
            parts = line.split()
            if len(parts) < 5 + NUM_KEYPOINTS * 3:
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            bbox = np.array([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], dtype=np.float32)
            kpts = np.array([float(v) for v in parts[5 : 5 + NUM_KEYPOINTS * 3]], dtype=np.float32).reshape(
                NUM_KEYPOINTS, 3
            )
            if (kpts[:, 2] > 0).sum() >= 6:
                items.append((img_path, bbox, kpts))
    return items


def composite_items(items, rgb_dir, seed):
    """Choose one non-green version per original pose, keeping the split and labels."""
    rng = np.random.default_rng(seed)
    rows = []
    counts = [0, 0, 0]
    for path, box, pts in items:
        if path.stem.startswith("freihand_"):
            idx = int(path.stem.rsplit("_", 1)[1]) % 32560
            version = int(rng.integers(1, 4))
            counts[version - 1] += 1
            path = rgb_dir / f"{idx + version * 32560:08d}.jpg"
        rows.append((path, box, pts))
    print(f"FreiHAND sets 1/2/3: {counts}", flush=True)
    return rows


def mix_training_sources(base, extra, seed):
    """Replace one fifth per extra source, keeping the original step count."""
    if len(extra) > 2:
        raise ValueError('Expected one or two external training sets')
    rng = np.random.default_rng(seed)
    items = list(base)
    count = len(base)//5
    indices = rng.permutation(len(base))
    for group, source in enumerate(extra):
        if not source:
            raise ValueError('No training samples in external source')
        chosen = rng.choice(len(source), count, replace=len(source)<count)
        for i,j in zip(indices[group*count:(group+1)*count],chosen):
            items[i] = source[j]
    return items


def camera_edge(img, box, points, edge, fraction):
    """Crop before alignment, preserving all known joints in camera coordinates."""
    h, w = img.shape[:2]
    frame = np.array([0, 0, w, h])
    axis = edge % 2
    delta = fraction * (box[axis+2] - box[axis])
    frame[edge] = round(box[edge] + (delta if edge < 2 else -delta))
    lo = np.maximum(frame[:2], 0)
    hi = np.minimum(frame[2:], [w, h])
    clipped = np.concatenate((np.maximum(box[:2], lo), np.minimum(box[2:], hi)))
    inside = ((points[:, :2] >= lo) & (points[:, :2] < hi)).all(axis=1)
    if np.min(clipped[2:] - clipped[:2]) < 6 or (inside & (points[:, 2] >= 1.5)).sum() < 3:
        return img, box, points
    shifted = points.copy()
    shifted[:, :2] -= lo
    shifted[~inside & (points[:, 2] > .5), 2] = 1
    return img[lo[1]:hi[1], lo[0]:hi[0]], clipped - np.tile(lo, 2), shifted


class AmodalHandCropDataset(Dataset):
    """Online 2D crop dataset generating full, edge-clipped, and close-up Amodal hand crops."""

    def __init__(
        self,
        items: list[tuple[Path, np.ndarray, np.ndarray]],
        *,
        img_size: int = 192,
        augment: bool = True,
        align: bool = False,
        depth_px=None,
        extra_depth=None,
        full_frame: bool = False,
        p_edge: float = 0.35,
        p_closeup: float = 0.20,
        roi_angles=None,
    ) -> None:
        self.items = items
        self.roi_angles = roi_angles
        self.align = align
        self.depth_px = depth_px
        self.extra_depth = extra_depth or {}
        self.img_size = img_size
        self.augment = augment
        self.full_frame = full_frame
        self.p_edge = p_edge
        self.p_closeup = p_closeup

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_path, bbox_n, kpts_n = self.items[idx]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise ValueError(f"Unreadable image: {img_path}")
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        bbox = bbox_n.copy()
        bbox[[0, 2]] *= w
        bbox[[1, 3]] *= h
        kpts = kpts_n.copy()
        kpts[:, 0] *= w
        kpts[:, 1] *= h

        u = float(np.random.rand()) if self.augment else 1.
        if self.augment and not self.full_frame and self.p_closeup <= u < self.p_closeup + self.p_edge:
            img, bbox, kpts = camera_edge(img, bbox, kpts, np.random.randint(4),
                                           np.random.uniform(.2, .7))

        bx1, by1, bx2, by2 = [float(v) for v in bbox]
        bw, bh = max(bx2 - bx1, 8.0), max(by2 - by1, 8.0)
        cx, cy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
        base_side = max(bw, bh)

        angle_deg = 0.0

        if self.roi_angles is not None:
            scale_mult = 1.5
            angle_deg = self.roi_angles[idx]
            if self.augment:
                scale_mult += np.random.uniform(-.1, .1)
                cx += np.random.uniform(-.03, .03)*bw
                cy += np.random.uniform(-.03, .03)*bh
                angle_deg += np.random.uniform(-5, 5)
        elif self.augment:
            if u < self.p_closeup:
                # Close-up partial hand crop centered near fingertips/palm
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

        if self.full_frame:
            # Camera framing is independent of the ground truth box.
            cx, cy, base_side = w / 2, h / 2, max(w, h)
            scale_mult = 1.0
            if self.augment:
                scale_mult = float(np.random.uniform(.70, 1.20))
                cx += np.random.uniform(-.1, .1) * w
                cy += np.random.uniform(-.1, .1) * h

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

        # Transform keypoints into normalized [0, 1] crop space (amodal values can be outside [0, 1])
        ones = np.ones((NUM_KEYPOINTS, 1), dtype=np.float32)
        pts_crop = (np.hstack([kpts[:, :2], ones]) @ M.T).astype(np.float32) / float(self.img_size)
        known = kpts[:, 2] > 0.5

        # Combine camera visibility with the aligned crop bounds
        vis_mask = (
            (kpts[:, 2] >= 1.5)
            & (pts_crop[:, 0] >= 0.0)
            & (pts_crop[:, 0] <= 1.0)
            & (pts_crop[:, 1] >= 0.0)
            & (pts_crop[:, 1] <= 1.0)
        )
        # Horizontal flip (valid for hands because left<->right mirror preserves 0..20 indices)
        if self.augment and np.random.rand() < 0.5:
            crop = np.ascontiguousarray(crop[:, ::-1])
            pts_crop[:, 0] = 1.0 - pts_crop[:, 0]

        if self.augment:
            if np.random.rand() < 0.6:
                alpha = float(np.random.uniform(0.75, 1.25))
                beta = float(np.random.uniform(-20.0, 20.0))
                crop = np.clip(crop.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            if np.random.rand() < 0.15:
                crop = cv2.GaussianBlur(crop, (3, 3), 0)

        x = (crop.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x_tensor = torch.from_numpy(x.transpose(2, 0, 1))
        if self.depth_px is not None:
            z = np.full(21, np.nan, dtype=np.float32)
            if img_path.parent == self.depth_px[0]:
                z = self.depth_px[1][int(img_path.stem) % 32560] / side
            elif img_path.stem in self.extra_depth:
                z = np.asarray(self.extra_depth[img_path.stem], dtype=np.float32) / side
            pts_crop = np.column_stack((pts_crop, z))
        coords_tensor = torch.from_numpy(pts_crop.astype(np.float32))
        # flags: 0 = unknown, 1 = amodal out-of-frame/occluded, 2 = visible in-frame
        flags = np.where(~known, 0.0, np.where(vis_mask, 2.0, 1.0)).astype(np.float32)
        return x_tensor, coords_tensor, torch.from_numpy(flags)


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
        diff = self.bin_idx.view(1, 1, -1) - scaled.unsqueeze(-1)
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


@torch.no_grad()
def evaluate(
    model: AmodalSimCCPose,
    loader: DataLoader,
    criterion: AmodalSimCCLoss,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    pck_hits = 0
    pck_total = 0

    for x, coords, flags in loader:
        x = x.to(device, non_blocking=True)
        coords = coords.to(device, non_blocking=True)
        flags = flags.to(device, non_blocking=True)

        outputs = model(x)
        loss, _, _ = criterion(*outputs, coords, flags)
        loss_sum += float(loss.item()) * x.shape[0]

        pred_coords = decode_simcc(*outputs)[0] if len(outputs) == 3 else outputs[0][..., :2]
        coords = coords[..., :2]
        vis = flags >= 1.5
        if vis.any():
            err = torch.linalg.norm(pred_coords - coords, dim=-1)
            pck_hits += int(((err <= 0.08) & vis).sum().item())
            pck_total += int(vis.sum().item())

    mean_loss = loss_sum / max(1, len(loader.dataset))
    pck = pck_hits / max(1, pck_total)
    return mean_loss, pck


def export_onnx(model: AmodalSimCCPose, out_path: Path, img_size: int) -> None:
    model_cpu = model.eval().cpu()
    dummy = torch.randn(1, 3, img_size, img_size)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(out_path),
        input_names=["image"],
        output_names=["coords", "vis_logits"] if isinstance(model, DirectPose) else ["simcc_x", "simcc_y", "vis_logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Exported ONNX: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage-2 Amodal SimCC Hand Pose Estimator")
    parser.add_argument("--data-dir", type=Path, default=Path("data/datasets_amodal"))
    parser.add_argument("--backbone", type=str, default="mobilenetv3_large_100")
    parser.add_argument("--img-size", type=int, default=192)
    parser.add_argument("--num-bins", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/simcc_pose/mobilenetv3_192"))
    parser.add_argument("--max-samples", type=int, default=0, help="Limit dataset size for smoke tests")
    parser.add_argument("--init", type=Path, help="Fine-tune a SimCC checkpoint, inheriting its architecture")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--composite-rgb", type=Path, help="Flat FreiHAND RGB directory for sets 1/2/3")
    parser.add_argument("--freeze-bn", action="store_true", help="Keep pretrained batch statistics for small datasets")
    parser.add_argument("--replay-dir", type=Path, help="Add one random base train example per target example")
    parser.add_argument("--extra-dir", type=Path, action="append", default=[])
    parser.add_argument("--align", action="store_true")
    parser.add_argument("--head", choices=["simcc", "xy", "xyz"], default="simcc")
    parser.add_argument("--frei-dir", type=Path, default=Path("data/freihand"))
    args = parser.parse_args()
    depth_px = None
    if args.head == "xyz":
        if not args.composite_rgb:
            parser.error("XYZ requires --composite-rgb to match FreiHAND indices")
        xyz = np.asarray(json.loads((args.frei_dir/"training_xyz.json").read_text()), dtype=np.float32)
        K = np.asarray(json.loads((args.frei_dir/"training_K.json").read_text()), dtype=np.float32)
        assert xyz.shape == (32560,21,3) and K.shape == (32560,3,3) and (xyz[:,:,2]>0).all()
        # Weak perspective at wrist distance. Convert to crop-side units in __getitem__.
        z = (xyz[:,:,2]-xyz[:, :1,2])*K[:,0,0,None]/xyz[:, :1,2]
        depth_px = (args.composite_rgb, z)
    extra = []
    extra_depth = {}
    for folder in args.extra_dir:
        samples = _load_pose_index(folder, "train")
        print(f"{folder}: {len(samples)} extra training samples")
        extra.append(samples)
        if depth_px is not None:
            depths = json.loads((folder/"depth.json").read_text())
            if not all(p.stem in depths for p, _, _ in samples):
                parser.error("Missing external depth label")
            extra_depth.update(depths)
    dataset_opts = dict(align=args.align, depth_px=depth_px, extra_depth=extra_depth)
    if args.freeze_bn and args.init is None:
        parser.error("--freeze-bn needs --init")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    checkpoint = None
    if args.init:
        checkpoint = torch.load(args.init, map_location="cpu", weights_only=True)
        if checkpoint.get("head", "simcc") != args.head or checkpoint.get("align", False) != args.align:
            parser.error("Checkpoint and requested head/alignment differ")
        args.backbone = checkpoint["backbone"]
        args.img_size = checkpoint["img_size"]
        args.num_bins = checkpoint["num_bins"]
        if (args.out_dir / "best.pt").resolve() == args.init.resolve():
            parser.error("Use a separate output directory for fine-tuning")

    train_items = _load_pose_index(args.data_dir, "train")
    val_items = _load_pose_index(args.data_dir, "val")
    if args.composite_rgb:
        if args.replay_dir:
            parser.error("Use the original mixed dataset without extra replay")
        val_items = composite_items(val_items, args.composite_rgb, args.seed)
    if args.max_samples > 0:
        train_items = train_items[: args.max_samples]
        val_items = val_items[: max(32, args.max_samples // 4)]
    print(f"Loaded {len(train_items)} train / {len(val_items)} val hand instances.")
    if not val_items or not train_items or args.batch_size < 2 or args.epochs < 1:
        parser.error("Need train and val labels, batch size >= 2 and at least one epoch")
    if args.replay_dir:
        replay = _load_pose_index(args.replay_dir, "train")
        if len(replay) < len(train_items):
            parser.error("Replay dataset must contain at least as many train hands as target")
        ids = np.random.default_rng(args.seed).choice(len(replay), len(train_items), replace=False)
        train_items.extend(replay[i] for i in ids)
        print(f"Added {len(ids)} base training examples")
    if len(train_items) < 2:
        parser.error("Need at least two training examples")
    args.batch_size = min(len(train_items), args.batch_size)

    train_ds = AmodalHandCropDataset(train_items, img_size=args.img_size, **dataset_opts, augment=True)
    val_ds = AmodalHandCropDataset(val_items, img_size=args.img_size, **dataset_opts, augment=False)

    device = torch.device(args.device)
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=pin,
        drop_last=len(train_items) % args.batch_size == 1,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin
    )
    group_loaders = {}
    if args.composite_rgb:
        for name, is_frei in [("base", False), ("composite", True)]:
            subset = [item for item in val_items if (item[0].parent == args.composite_rgb) == is_frei]
            if not subset:
                parser.error(f"Empty validation split: {name}")
            group_loaders[name] = DataLoader(
                AmodalHandCropDataset(subset, img_size=args.img_size, **dataset_opts, augment=False),
                batch_size=args.batch_size, num_workers=args.workers, pin_memory=pin)

    if args.head != "simcc":
        model = DirectPose(args.backbone, len(args.head), pretrained=checkpoint is None).to(device)
    else:
        model = AmodalSimCCPose(
            backbone_name=args.backbone,
            pretrained=checkpoint is None,
            img_size=args.img_size,
            num_bins=args.num_bins,
        ).to(device)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["state_dict"])
    criterion = DirectLoss() if args.head != "simcc" else AmodalSimCCLoss(num_bins=args.num_bins).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_pck = -1.0
    best_pt = args.out_dir / "best.pt"
    if checkpoint is not None:
        _, initial_pck = evaluate(model, val_loader, criterion, device)
        print(f"Initial val_PCK@0.08 = {initial_pck * 100:.2f}%")

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        if args.composite_rgb:
            train_ds.items = composite_items(train_items, args.composite_rgb, args.seed + epoch)
        if extra:
            base = train_ds.items if args.composite_rgb else train_items
            train_ds.items = mix_training_sources(base, extra, args.seed + 1000 + epoch)
        model.train()
        if args.freeze_bn:
            for module in model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        tr_loss = 0.0
        seen = 0
        for x, coords, flags in tqdm(train_loader, desc=f"Ep {epoch}/{args.epochs}", leave=False):
            x = x.to(device, non_blocking=True)
            coords = coords.to(device, non_blocking=True)
            flags = flags.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss, _, _ = criterion(*model(x), coords, flags)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item()) * x.shape[0]
            seen += x.shape[0]

        scheduler.step()
        tr_loss /= seen
        if group_loaders:
            scores = {name: evaluate(model, loader, criterion, device) for name, loader in group_loaders.items()}
            print(" ".join(f"{name}_PCK={pck:.4f}" for name, (_, pck) in scores.items()))
            val_loss, val_pck = map(float, np.mean(list(scores.values()), axis=0))
        else:
            val_loss, val_pck = evaluate(model, val_loader, criterion, device)
        dt = time.perf_counter() - t0
        lr_now = scheduler.get_last_lr()[0]
        print(
            f"Ep {epoch:3d}/{args.epochs} | tr_loss={tr_loss:.4f} | val_loss={val_loss:.4f} "
            f"| val_PCK@0.08={val_pck * 100:5.2f}% | lr={lr_now:.5f} | {dt:.1f}s"
        )

        if val_pck > best_pck:
            best_pck = val_pck
            torch.save(
                {
                    "head": args.head, "align": args.align,
                    "backbone": args.backbone,
                    "img_size": args.img_size,
                    "num_bins": args.num_bins,
                    "state_dict": model.state_dict(),
                    "val_pck": val_pck,
                    "epoch": epoch,
                },
                best_pt,
            )

    if checkpoint is not None and best_pck <= initial_pck:
        print("Warning: candidate did not improve validation PCK over initialization.")
    ckpt = torch.load(best_pt, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    export_onnx(model, args.out_dir / f"best_{args.head}_{args.img_size}.onnx", args.img_size)
    print(f"Done! Best val_PCK@0.08 = {best_pck * 100:.2f}% -> {best_pt}")


if __name__ == "__main__":
    main()
