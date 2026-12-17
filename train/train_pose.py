"""Train Stage-2 3D hand pose estimator (HandPose3D) and export ONNX weights."""
import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from train.hand_pose import HandPose3D, HandPoseDataset, OUTPUTS, objective
from train.pose_data import IMAGENET_MEAN, IMAGENET_STD, AmodalSimCCLoss, decode_simcc, seed_worker


def export(model: torch.nn.Module, path: Path) -> None:
    model.cpu().eval()
    torch.onnx.export(
        model,
        (torch.zeros(1, 3, 192, 192),),
        str(path),
        input_names=["image"],
        output_names=OUTPUTS,
        opset_version=17,
        dynamo=False,
    )


def loader(args: argparse.Namespace, train: bool, fast: bool) -> DataLoader:
    split = "train" if train else "val"
    ds = HandPoseDataset(args.index / (split + ".npy"), train, fast)
    workers = args.workers if (train or args.prefetch is None) else 0
    kwargs: dict = dict(
        batch_size=args.batch,
        shuffle=train,
        num_workers=workers,
        pin_memory=True,
        generator=torch.Generator().manual_seed(args.seed),
        worker_init_fn=seed_worker,
        persistent_workers=fast and workers > 0,
    )
    if workers > 0 and args.prefetch is not None:
        kwargs["prefetch_factor"] = args.prefetch
    return DataLoader(ds, **kwargs)


class Batches:
    def __init__(self, mode: str) -> None:
        self.fast = mode != "baseline"
        self.dtype = torch.bfloat16 if mode == "bf16" else torch.float16
        self.mean = torch.as_tensor(IMAGENET_MEAN, device="cuda")
        self.std = torch.as_tensor(IMAGENET_STD, device="cuda")

    def __call__(self, batch):
        x, xy, flags, spatial = (v.cuda(non_blocking=True) for v in batch)
        if self.fast:
            x = ((x.float() / 255 - self.mean) / self.std).permute(0, 3, 1, 2)
        return x, xy, flags, spatial


@torch.no_grad()
def evaluate(model: torch.nn.Module, val: DataLoader, prepare: Batches) -> dict[str, float]:
    model.eval()
    tally = torch.zeros(7, device="cuda", dtype=torch.float64)
    for batch in val:
        x, xy, flags, spatial = prepare(batch)
        with torch.amp.autocast("cuda", dtype=prepare.dtype, enabled=prepare.fast):
            out = model(x)
        out = tuple(t.float() for t in out)
        hits = (decode_simcc(*out[:3])[0] - xy).norm(dim=-1) <= 0.05
        visible = flags >= 1.5
        ok = hits & visible
        valid = torch.isfinite(spatial[:, 1:]).all(-1)
        error = (out[3][:, 1:] - spatial[:, 1:, :3]).norm(dim=-1) * 1000
        dz = (out[4][:, 1:] - spatial[:, 1:, 3]).abs() * 192
        tally += torch.stack(
            (
                ok.sum(),
                visible.sum(),
                ok[:, 4::4].sum(),
                visible[:, 4::4].sum(),
                error.masked_fill(~valid, 0).sum(),
                dz.masked_fill(~valid, 0).sum(),
                valid.sum(),
            )
        )
    p, n, t, k, mm, z, m = tally.tolist()
    metrics = dict(pck=p / n, tips=t / k, mpjpe_mm=mm / m, relative_z_crop_px=z / m)
    if not all(map(math.isfinite, metrics.values())):
        raise ValueError(metrics)
    return metrics


def now() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def run(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    prepare = Batches(args.mode)
    if prepare.fast:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    train_dl = loader(args, True, prepare.fast)
    val_dl = loader(args, False, prepare.fast)
    model = HandPose3D().cuda()
    if prepare.fast:
        model.to(memory_format=torch.channels_last)
    criterion = AmodalSimCCLoss().cuda()
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-4,
        fused=True if prepare.fast else None,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=prepare.dtype == torch.float16, init_scale=1024.0)
    print(
        "start HandPose3D",
        args.mode,
        "params",
        sum(p.numel() for p in model.parameters()),
        "data",
        len(train_dl.dataset),  # type: ignore[arg-type]
        len(val_dl.dataset),  # type: ignore[arg-type]
        "steps",
        len(train_dl),
        flush=True,
    )
    best = -1.0
    best_mm = math.inf
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = torch.zeros((), device="cuda")
        begin = now()
        steps_run = 0
        for i, batch in enumerate(train_dl, 1):
            steps_run = i
            x, xy, flags, spatial = prepare(batch)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=prepare.dtype):
                outputs = model(x)
                loss = objective(outputs, xy, flags, spatial, criterion)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            total += loss.detach()
            if i == 1 or i % 250 == 0:
                print(epoch, i, "loss", total.item() / i, "s", now() - begin, flush=True)
        elapsed_train = now() - begin
        mean_loss = total.item() / max(1, steps_run)
        if not math.isfinite(mean_loss):
            raise ValueError("nonfinite loss")
        tick = now()
        metrics = evaluate(model, val_dl, prepare)
        val_sec = now() - tick
        sched.step()
        print(json.dumps(dict(epoch=epoch, loss=mean_loss, train_s=elapsed_train, val_s=val_sec, **metrics)))
        checkpoint = dict(epoch=epoch, state_dict=model.state_dict(), **metrics)
        if metrics["pck"] > best:
            best = metrics["pck"]
            torch.save(checkpoint, args.out / "best.pt")
        if metrics["mpjpe_mm"] < best_mm:
            best_mm = metrics["mpjpe_mm"]
            torch.save(checkpoint, args.out / "best_3d.pt")
    for stem in ("best", "best_3d"):
        ckpt = torch.load(args.out / (stem + ".pt"), map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        export(model, args.out / (stem + ".onnx"))


def main() -> None:
    p = argparse.ArgumentParser(description="Train Stage-2 3D hand pose model (HandPose3D)")
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["baseline", "fast", "bf16"], default="fast")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--prefetch", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=128)
    args = p.parse_args()
    if min(args.epochs, args.batch) < 1:
        p.error("counts must be positive")
    args.out.mkdir(exist_ok=False, parents=True)
    cv2.setNumThreads(1)
    run(args)


if __name__ == "__main__":
    main()
