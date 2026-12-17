import argparse
import os
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.augment import Compose, RandomPerspective
from ultralytics.data.build import InfiniteDataLoader, seed_worker
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.pose import PoseTrainer
from ultralytics.nn.modules.head import Pose26
from ultralytics.nn.tasks import PoseModel
from ultralytics.utils.instance import Instances
from ultralytics.utils.loss import E2ELoss, PoseLoss26, v8PoseLoss
from ultralytics.utils.ops import clip_boxes, xyxy2xywh

FINGERTIP_INDICES = (4, 8, 12, 16, 20)


def _amodal_instances_clip(self: Instances, w: int, h: int, preserve_obb: bool = False) -> None:
    """Clip bboxes/segments to image bounds while preserving unclipped out-of-frame keypoints as v=1."""
    ori_format = self._bboxes.format
    self.convert_bbox(format="xyxy")
    clip_boxes(self.bboxes, (h, w))
    if len(self.segments):
        self.segments[..., 0] = self.segments[..., 0].clip(0, w)
        self.segments[..., 1] = self.segments[..., 1].clip(0, h)
    if ori_format != "xyxy":
        self.convert_bbox(format=ori_format)
    if self.keypoints is not None:
        out = (
            (self.keypoints[..., 0] < 0)
            | (self.keypoints[..., 0] > w)
            | (self.keypoints[..., 1] < 0)
            | (self.keypoints[..., 1] > h)
        )
        known = self.keypoints[..., 2] > 0
        self.keypoints[..., 2][out & known] = 1.0


def _amodal_apply_keypoints(
    self: RandomPerspective, keypoints: np.ndarray, M: np.ndarray, size: tuple[int, int]
) -> np.ndarray:
    """Transform keypoints without discarding out-of-frame coordinates (mark out-of-frame as v=1)."""
    n, nkpt = keypoints.shape[:2]
    if n == 0:
        return keypoints
    xy = np.ones((n * nkpt, 3), dtype=keypoints.dtype)
    visible = keypoints[..., 2].reshape(n * nkpt, 1).copy()
    xy[:, :2] = keypoints[..., :2].reshape(n * nkpt, 2)
    xy = xy @ M.T
    xy = xy[:, :2] / xy[:, 2:3]
    out_mask = (xy[:, 0] < 0) | (xy[:, 1] < 0) | (xy[:, 0] > size[0]) | (xy[:, 1] > size[1])
    known = visible[:, 0] > 0
    visible[out_mask & known] = 1.0
    return np.concatenate([xy, visible], axis=-1).reshape(n, nkpt, 3)


def enable_amodal_patches() -> None:
    Instances.clip = _amodal_instances_clip
    RandomPerspective.apply_keypoints = _amodal_apply_keypoints


class AmodalHandCrop:
    """Resize camera crops to the original long side, retaining off-frame joint coordinates."""

    def __init__(self, p_closeup: float = 0.40, p_edge: float = 0.40) -> None:
        self.p_closeup = p_closeup
        self.p_edge = p_edge

    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        instances: Instances = labels["instances"]
        if len(instances) != 1 or instances.keypoints is None:
            return labels

        u = np.random.random()
        if u >= self.p_closeup + self.p_edge:
            return labels

        img: np.ndarray = labels["img"]
        h, w = img.shape[:2]

        was_norm = instances.normalized
        ori_fmt = instances._bboxes.format
        if was_norm:
            instances.denormalize(w, h)
        instances.convert_bbox(format="xyxy")

        bbox = instances.bboxes[0].copy()
        kpts = instances.keypoints[0].copy()  # (21, 3) in pixels
        bx1, by1, bx2, by2 = [float(v) for v in bbox]
        bw, bh = bx2 - bx1, by2 - by1
        if bw < 8.0 or bh < 8.0:
            instances.convert_bbox(format=ori_fmt)
            if was_norm:
                instances.normalize(w, h)
            return labels

        if u < self.p_closeup:
            crop_box = self._sample_closeup_box(w, h, bbox, kpts)
        else:
            crop_box = self._sample_edge_box(w, h, bbox)

        cx1, cy1, cx2, cy2 = crop_box
        cw, ch = cx2 - cx1, cy2 - cy1
        if cw < 32 or ch < 32:
            instances.convert_bbox(format=ori_fmt)
            if was_norm:
                instances.normalize(w, h)
            return labels

        # Shift into crop coordinates without clipping keypoints
        new_kpts = kpts.copy()
        new_kpts[:, 0] -= cx1
        new_kpts[:, 1] -= cy1
        in_crop = (
            (new_kpts[:, 0] >= 0.0)
            & (new_kpts[:, 0] <= cw)
            & (new_kpts[:, 1] >= 0.0)
            & (new_kpts[:, 1] <= ch)
        )
        known = new_kpts[:, 2] > 0
        if int((in_crop & known).sum()) < 3:
            instances.convert_bbox(format=ori_fmt)
            if was_norm:
                instances.normalize(w, h)
            return labels

        new_kpts[:, 2] = np.where(~known, 0.0, np.where(in_crop, 2.0, 1.0))

        # Tight visible bbox inside the crop
        nx1 = max(0.0, bx1 - cx1)
        ny1 = max(0.0, by1 - cy1)
        nx2 = min(float(cw), bx2 - cx1)
        ny2 = min(float(ch), by2 - cy1)
        if (nx2 - nx1) < 6.0 or (ny2 - ny1) < 6.0:
            instances.convert_bbox(format=ori_fmt)
            if was_norm:
                instances.normalize(w, h)
            return labels

        labels["img"] = np.ascontiguousarray(img[cy1:cy2, cx1:cx2])
        # RandomPerspective places the image at its incoming scale on a fixed canvas.
        factor = max(w, h) / max(cw, ch)
        rw, rh = round(cw * factor), round(ch * factor)
        labels["img"] = cv2.resize(labels["img"], (rw, rh), interpolation=cv2.INTER_LINEAR)
        labels["resized_shape"] = (rh, rw)
        instances.bboxes[0] = np.array([nx1, ny1, nx2, ny2], dtype=np.float32)
        instances.keypoints[0] = new_kpts
        instances.scale(rw / cw, rh / ch)
        instances.convert_bbox(format=ori_fmt)
        if was_norm:
            instances.normalize(rw, rh)
        return labels

    @staticmethod
    def _sample_closeup_box(
        w: int, h: int, bbox: np.ndarray, kpts: np.ndarray
    ) -> tuple[int, int, int, int]:
        ratio = float(np.random.uniform(0.25, 0.72))
        bx1, by1, bx2, by2 = [float(v) for v in bbox]
        bw, bh = bx2 - bx1, by2 - by1

        vis_tips = [i for i in FINGERTIP_INDICES if kpts[i, 2] > 0]
        if vis_tips:
            anchor = kpts[vis_tips, :2].mean(axis=0)
            ax, ay = float(anchor[0]), float(anchor[1])
        else:
            ax, ay = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5

        ax += float(np.random.uniform(-0.15, 0.15)) * bw
        ay += float(np.random.uniform(-0.15, 0.15)) * bh

        cw = max(32, int(round(w * ratio)))
        ch = max(32, int(round(h * ratio)))
        cx1 = int(np.clip(round(ax - cw * 0.5), 0, max(0, w - cw)))
        cy1 = int(np.clip(round(ay - ch * 0.5), 0, max(0, h - ch)))
        return cx1, cy1, cx1 + cw, cy1 + ch

    @staticmethod
    def _sample_edge_box(w: int, h: int, bbox: np.ndarray) -> tuple[int, int, int, int]:
        clip_frac = float(np.random.uniform(0.20, 0.70))
        bx1, by1, bx2, by2 = [float(v) for v in bbox]
        bw, bh = bx2 - bx1, by2 - by1
        edge = int(np.random.randint(0, 4))

        cx1, cy1, cx2, cy2 = 0, 0, w, h
        if edge == 0:
            cx1 = int(np.clip(round(bx1 + bw * clip_frac), 0, w - 32))
        elif edge == 1:
            cx2 = int(np.clip(round(bx2 - bw * clip_frac), 32, w))
        elif edge == 2:
            cy1 = int(np.clip(round(by1 + bh * clip_frac), 0, h - 32))
        else:
            cy2 = int(np.clip(round(by2 - bh * clip_frac), 32, h))
        return cx1, cy1, cx2, cy2


def normalized_smooth_l1(pred, target, boxes, known):
    """Per-hand mean. Units are tenths of the visible box long side."""
    side = (boxes[:, 2:] - boxes[:, :2]).amax(1).float().clamp_min(1e-4)
    residual = (pred.float() - target.float()) / (.1 * side[:, None, None])
    error = torch.nn.functional.smooth_l1_loss(
        residual, torch.zeros_like(residual), beta=.5, reduction="none"
    ).mean(-1)
    return ((error * known).sum(1) / known.sum(1).clamp_min(1)).mean()


class AmodalPoseLoss(v8PoseLoss):
    """v8PoseLoss with exponential distance-decayed amodal OKS loss for out-of-frame (v=1) keypoints."""

    def __init__(self, model: torch.nn.Module, tau: float = 0.35, *args: Any, **kwargs: Any) -> None:
        super().__init__(model, *args, **kwargs)
        self.tau = tau
        self.smooth = getattr(model, "_smooth", False)
        self._last_imgsz: torch.Tensor | None = None

    def loss(
        self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        self._last_imgsz = (
            torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=preds["kpts"].dtype)
            * self.stride[0]  # type: ignore[index]
        )
        return super().loss(preds, batch)

    def calculate_keypoints_loss(
        self,
        masks: torch.Tensor,
        target_gt_idx: torch.Tensor,
        keypoints: torch.Tensor,
        stride_tensor: torch.Tensor,
        target_bboxes: torch.Tensor,
        pred_kpts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kpts_loss = pred_kpts.new_tensor(0.0)
        kpts_obj_loss = pred_kpts.new_tensor(0.0)

        if masks.any():
            target_bboxes = target_bboxes / stride_tensor
            gt_kpt_px = keypoints[masks.nonzero(as_tuple=True)[0], target_gt_idx[masks]].clone()

            if self.smooth:
                stride = stride_tensor.reshape(1, -1).expand_as(masks)[masks]
                pred = pred_kpts[masks]
                known = gt_kpt_px[..., 2] > .5
                location = normalized_smooth_l1(
                    pred[..., :2], gt_kpt_px[..., :2] / stride[:, None, None],
                    target_bboxes[masks], known)
                if pred.shape[-1] == 3:
                    kpts_obj_loss = self.bce_pose(pred[..., 2], (gt_kpt_px[..., 2] >= 1.5).float())
                return location, kpts_obj_loss

            assert self._last_imgsz is not None
            img_h, img_w = float(self._last_imgsz[0]), float(self._last_imgsz[1])
            nx = gt_kpt_px[..., 0] / img_w
            ny = gt_kpt_px[..., 1] / img_h
            dx_out = torch.clamp(-nx, min=0.0) + torch.clamp(nx - 1.0, min=0.0)
            dy_out = torch.clamp(-ny, min=0.0) + torch.clamp(ny - 1.0, min=0.0)
            d_out = torch.hypot(dx_out, dy_out)

            known = (gt_kpt_px[..., 2] > 0.5).float()
            in_frame = (gt_kpt_px[..., 2] >= 1.5).float()
            coord_weight = known * torch.exp(-d_out / self.tau)

            gt_kpt = gt_kpt_px
            gt_kpt[..., :2].div_(
                stride_tensor.view(1, -1).expand(masks.shape[0], -1)[masks][:, None, None]
            )
            area = xyxy2xywh(target_bboxes[masks])[:, 2:].prod(1, keepdim=True)
            pred_kpt = pred_kpts[masks]

            # Weighted OKS loss (same formula as KeypointLoss, with continuous coord_weight)
            d = (pred_kpt[..., 0] - gt_kpt[..., 0]).pow(2) + (pred_kpt[..., 1] - gt_kpt[..., 1]).pow(2)
            sigmas = self.keypoint_loss.sigmas
            e = d / ((2.0 * sigmas).pow(2) * (area + 1e-9) * 2.0)
            norm_factor = coord_weight.shape[1] / (coord_weight.sum(dim=1, keepdim=True) + 1e-9)
            kpts_loss = (norm_factor * ((1.0 - torch.exp(-e)) * coord_weight)).mean()

            if pred_kpt.shape[-1] == 3:
                # kobj supervises strict in-frame visibility (v==2 -> 1.0, v==1/0 -> 0.0)
                kpts_obj_loss = self.bce_pose(pred_kpt[..., 2], in_frame)

        return kpts_loss, kpts_obj_loss


class AmodalPoseLoss26(PoseLoss26):
    """PoseLoss26 with amodal smooth-L1/OKS supervision, strict in-frame kobj, and RLE loss."""

    def __init__(self, model: torch.nn.Module, *args: Any, **kwargs: Any) -> None:
        super().__init__(model, *args, **kwargs)
        self.tau = float(getattr(model, "_amodal_tau", 0.35))
        self.smooth = bool(getattr(model, "_smooth", False))
        self._last_imgsz: torch.Tensor | None = None

    def loss(
        self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        self._last_imgsz = (
            torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=preds["kpts"].dtype)
            * self.stride[0]  # type: ignore[index]
        )
        return super().loss(preds, batch)

    def calculate_keypoints_loss(
        self,
        masks: torch.Tensor,
        target_gt_idx: torch.Tensor,
        keypoints: torch.Tensor,
        stride_tensor: torch.Tensor,
        target_bboxes: torch.Tensor,
        pred_kpts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kpts_loss = pred_kpts.new_tensor(0.0)
        kpts_obj_loss = pred_kpts.new_tensor(0.0)
        rle_loss = pred_kpts.new_tensor(0.0)

        if masks.any():
            target_bboxes = target_bboxes / stride_tensor
            gt_kpt_px = keypoints[masks.nonzero(as_tuple=True)[0], target_gt_idx[masks]].clone()
            stride = stride_tensor.reshape(1, -1).expand_as(masks)[masks]
            pred_kpt = pred_kpts[masks]
            known = gt_kpt_px[..., 2] > 0.5
            in_frame = (gt_kpt_px[..., 2] >= 1.5).float()

            gt_kpt = gt_kpt_px.clone()
            gt_kpt[..., :2].div_(stride[:, None, None])

            if self.smooth:
                kpts_loss = normalized_smooth_l1(
                    pred_kpt[..., :2], gt_kpt[..., :2], target_bboxes[masks], known
                )
            else:
                assert self._last_imgsz is not None
                img_h, img_w = float(self._last_imgsz[0]), float(self._last_imgsz[1])
                nx = gt_kpt_px[..., 0] / img_w
                ny = gt_kpt_px[..., 1] / img_h
                dx_out = torch.clamp(-nx, min=0.0) + torch.clamp(nx - 1.0, min=0.0)
                dy_out = torch.clamp(-ny, min=0.0) + torch.clamp(ny - 1.0, min=0.0)
                coord_weight = known.float() * torch.exp(-torch.hypot(dx_out, dy_out) / self.tau)
                area = xyxy2xywh(target_bboxes[masks])[:, 2:].prod(1, keepdim=True)
                d = (pred_kpt[..., 0] - gt_kpt[..., 0]).pow(2) + (pred_kpt[..., 1] - gt_kpt[..., 1]).pow(2)
                sigmas = self.keypoint_loss.sigmas
                e = d / ((2.0 * sigmas).pow(2) * (area + 1e-9) * 2.0)
                norm_factor = coord_weight.shape[1] / (coord_weight.sum(dim=1, keepdim=True) + 1e-9)
                kpts_loss = (norm_factor * ((1.0 - torch.exp(-e)) * coord_weight)).mean()

            if self.rle_loss is not None and pred_kpt.shape[-1] in (4, 5):
                rle_loss = self.calculate_rle_loss(pred_kpt, gt_kpt, known).clamp(min=0)
            if pred_kpt.shape[-1] in (3, 5):
                kpts_obj_loss = self.bce_pose(pred_kpt[..., 2], in_frame)

        return kpts_loss, kpts_obj_loss, rle_loss


class AmodalPoseModel(PoseModel):
    def __init__(self, *args: Any, tau: float = 0.35, **kwargs: Any) -> None:
        self._amodal_tau = tau
        super().__init__(*args, **kwargs)

    def init_criterion(self) -> Any:
        head = self.model[-1]  # type: ignore[index]
        if isinstance(head, Pose26):
            return E2ELoss(self, AmodalPoseLoss26) if getattr(head, "one2one_cv2", None) is not None else AmodalPoseLoss26(self)
        return AmodalPoseLoss(self, tau=self._amodal_tau)


class AmodalYOLODataset(YOLODataset):
    def __init__(self, *args: Any, p_closeup: float = 0.40, p_edge: float = 0.40, **kwargs: Any) -> None:
        self._p_closeup = p_closeup
        self._p_edge = p_edge
        super().__init__(*args, **kwargs)

    def build_transforms(self, hyp: Any) -> Compose:
        transforms = super().build_transforms(hyp)
        if self.augment:
            # Insert AmodalHandCrop right before RandomPerspective inside pre_transform
            pre = transforms.transforms[0]
            if isinstance(pre, Compose) and len(pre.transforms) >= 2:
                pre.insert(1, AmodalHandCrop(p_closeup=self._p_closeup, p_edge=self._p_edge))
            else:
                transforms.insert(0, AmodalHandCrop(p_closeup=self._p_closeup, p_edge=self._p_edge))
        return transforms


class AmodalPoseTrainer(PoseTrainer):
    smooth: bool = False
    amodal_tau: float = 0.35
    p_closeup: float = 0.40
    p_edge: float = 0.40

    def get_model(self, cfg=None, weights=None, verbose: bool = True) -> AmodalPoseModel:
        model = AmodalPoseModel(
            cfg,
            nc=self.data["nc"],
            ch=self.data["channels"],
            data_kpt_shape=self.data["kpt_shape"],
            verbose=verbose,
            tau=self.amodal_tau,
        )
        model._smooth = self.smooth  # type: ignore[assignment]
        if weights:
            model.load(weights)
        return model

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0, mode: str = "train") -> Any:
        if os.path.exists("/dev/shm"):
            st = os.statvfs("/dev/shm")
            if st.f_bavail * st.f_frsize < 512 * 1024 * 1024:
                dataset = self.build_dataset(dataset_path, mode, batch_size)
                shuffle = mode == "train"
                nw = min(self.args.workers, 2) if shuffle else 0
                return InfiniteDataLoader(
                    dataset=dataset,
                    batch_size=min(batch_size, len(dataset)),
                    shuffle=shuffle,
                    num_workers=nw,
                    prefetch_factor=1 if nw > 0 else None,
                    pin_memory=True,
                    collate_fn=getattr(dataset, "collate_fn", None),
                    worker_init_fn=seed_worker,
                )
        return super().get_dataloader(dataset_path, batch_size=batch_size, rank=rank, mode=mode)

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None) -> Any:
        m: Any = self.model
        gs = max(int(m.stride.max() if m else 0), 32)
        if mode == "train":
            return AmodalYOLODataset(
                img_path=img_path,
                imgsz=self.args.imgsz,
                batch_size=batch,
                augment=True,
                hyp=self.args,
                rect=self.args.rect,
                cache=self.args.cache or None,
                single_cls=self.args.single_cls or False,
                stride=int(gs),
                pad=0.0,
                prefix="train: ",
                task=self.args.task,
                classes=self.args.classes,
                data=self.data,
                fraction=self.args.fraction,
                p_closeup=self.p_closeup,
                p_edge=self.p_edge,
            )
        return super().build_dataset(img_path, mode=mode, batch=batch)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Amodal YOLO11n-pose on hand-keypoints + FreiHAND")
    parser.add_argument("--data", type=Path, default=Path("data/datasets_amodal/data.yaml"))
    parser.add_argument("--model", type=str, default="yolo11n-pose.pt")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tau", type=float, default=0.35, help="Exponential decay constant for out-of-frame kpts")
    parser.add_argument("--p-closeup", type=float, default=0.40)
    parser.add_argument("--p-edge", type=float, default=0.40)
    parser.add_argument("--project", type=str, default="runs/hand_pose")
    parser.add_argument("--name", type=str, default="yolo11n_amodal_freihand_320")
    parser.add_argument("--no-export", action="store_true")
    parser.add_argument("--smooth-l1", action="store_true")
    args = parser.parse_args()
    AmodalPoseTrainer.smooth = args.smooth_l1

    enable_amodal_patches()
    AmodalPoseTrainer.amodal_tau = args.tau
    AmodalPoseTrainer.p_closeup = args.p_closeup
    AmodalPoseTrainer.p_edge = args.p_edge

    overrides = dict(
        model=args.model,
        data=str(args.data.resolve()),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
        patience=20,
        kobj=2.0,
        scale=0.5,
        translate=0.25,
        degrees=35.0,
        fliplr=0.5,
        mosaic=0.25,
        close_mosaic=15,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
    )
    trainer = AmodalPoseTrainer(overrides=overrides)
    trainer.train()

    best_pt = Path(trainer.best)
    print(f"\nBest Amodal weights: {best_pt}")

    if not args.no_export and best_pt.exists():
        best_model = YOLO(str(best_pt))
        for export_sz in sorted({args.imgsz, 256}, reverse=True):
            onnx_path = Path(best_model.export(format="onnx", imgsz=export_sz, simplify=True))
            dst_onnx = best_pt.parent / f"best_{export_sz}.onnx"
            shutil.move(str(onnx_path), str(dst_onnx))
            print(f"Exported ONNX ({export_sz}px): {dst_onnx}")
            try:
                ncnn_path = Path(best_model.export(format="ncnn", imgsz=export_sz))
                dst_ncnn = best_pt.parent / f"best_{export_sz}_ncnn_model"
                if dst_ncnn.exists():
                    shutil.rmtree(dst_ncnn)
                shutil.move(str(ncnn_path), str(dst_ncnn))
                print(f"Exported NCNN ({export_sz}px): {dst_ncnn}")
            except Exception as exc:
                print(f"NCNN export ({export_sz}px) skipped: {exc}")


if __name__ == "__main__":
    main()
