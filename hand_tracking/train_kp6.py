"""6점 모델 학습 (GPU).

    python train_kp6.py --epochs 30            # data/hagrid 사용, 결과 models/kp6.*
모델: MobileNetV3-Large(ImageNet 사전학습) + 작은 머리. 입력 192x192 (추적기가 잘라 준 손 영역).
출력: 6점 좌표(영역 기준 0~1, 밖이면 범위 넘음) 12개 + 손 있음 점수 1개.
"""
import argparse
import json
import math
import pathlib
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

import kp6_data as D

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class KP6Net(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        w = torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        self.backbone = torchvision.models.mobilenet_v3_large(weights=w).features     # 192 -> 6x6x960
        self.reduce = nn.Sequential(nn.Conv2d(960, 64, 1), nn.BatchNorm2d(64), nn.Hardswish(),
                                    nn.AdaptiveAvgPool2d((6, 6)))          # 입력 크기와 상관없이 6x6
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 6 * 6, 256), nn.Hardswish(), nn.Dropout(0.1),
                                  nn.Linear(256, 13))

    def forward(self, x):
        """x: N x 3 x 192 x 192, RGB 0~1 -> (kp N x 6 x 2, presence logit N)"""
        x = (x - MEAN.to(x.device)) / STD.to(x.device)
        y = self.head(self.reduce(self.backbone(x)))
        return y[:, :12].view(-1, 6, 2) + 0.5, y[:, 12]


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, items, repeats, seed, roi_kw):
        self.items, self.repeats, self.seed = items, repeats, seed
        self.roi_kw = roi_kw          # 작업자 프로세스로 넘어가도록 객체에 둠 (Windows는 모듈 전역값이 안 넘어감)
        self.epoch = 0

    def __len__(self):
        return len(self.items) * self.repeats

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        it = self.items[i % len(self.items)]
        img = cv2.cvtColor(cv2.imread(it["path"]), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        crop, kp, pres, info = D.make_sample(img, D.lm_px(it, w, h), rng, boxes=D.boxes_px(it, w, h), **self.roi_kw)
        x = torch.from_numpy(crop).permute(2, 0, 1).float() / 255.0
        return x, torch.from_numpy(kp), torch.tensor(pres), torch.tensor(info["palm"], dtype=torch.float32)


def make_val(items, per_item, roi_kw, seed=123):
    """평가 세트 고정: 손바닥 크기 구간별로 고르게."""
    xs, kps, pres, palms, fracs = [], [], [], [], []
    rng = np.random.default_rng(seed)
    for it in items:
        img = cv2.cvtColor(cv2.imread(it["path"]), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        for _ in range(per_item):
            crop, kp, p, info = D.make_sample(img, D.lm_px(it, w, h), rng, boxes=D.boxes_px(it, w, h), **roi_kw)
            xs.append(crop); kps.append(kp); pres.append(p); palms.append(info["palm"]); fracs.append(info["frac"])
    x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float() / 255.0
    return x, torch.from_numpy(np.stack(kps)), torch.tensor(pres), torch.tensor(palms), np.array(fracs)


def evaluate(model, val, dev, bins=((0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.4))):
    x, kp, pres, palm, frac = val
    model.eval()
    outs, logits = [], []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            k, l = model(x[i:i + 256].to(dev))
            outs.append(k.cpu()); logits.append(l.cpu())
    k = torch.cat(outs); l = torch.cat(logits)
    pos = pres > 0.5
    err = (k - kp).norm(dim=-1) / palm[:, None]                       # 손바닥 길이 대비
    # 작업 지점: (엄지 끝 + 검지 끝)/2 + 0.15 x 손바닥 x 검지 방향
    def wp(p):
        palm_len = (p[:, 4] - p[:, 0]).norm(dim=-1, keepdim=True)
        d = p[:, 3] - p[:, 2]
        d = d / (d.norm(dim=-1, keepdim=True) + 1e-9)
        return (p[:, 1] + p[:, 3]) / 2 + 0.15 * palm_len * d
    wpe = (wp(k) - wp(kp)).norm(dim=-1) / palm
    size_ratio = (k[:, 4] - k[:, 0]).norm(dim=-1) / (kp[:, 4] - kp[:, 0]).norm(dim=-1)
    known = pres >= 0
    acc = ((torch.sigmoid(l[known]) > 0.5).float() == pres[known]).float().mean().item()
    rep = {"presence_acc": acc, "bins": {}}
    for a, b in bins:
        m = pos & torch.from_numpy((frac >= a) & (frac < b))
        if m.sum() == 0:
            continue
        rep["bins"][f"{a:.1f}-{b:.1f}"] = dict(
            n=int(m.sum()),
            kp_err=[round(float(e), 3) for e in err[m].median(0).values],
            work_err=round(float(wpe[m].median()), 3),
            work_ok=round(float((wpe[m] < 0.35).float().mean()), 3),
            size_ratio=round(float(size_ratio[m].median()), 3),
            pres_recall=round(float((torch.sigmoid(l[m]) > 0.5).float().mean()), 3))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/hagrid")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="models/kp6")
    ap.add_argument("--roi-scale", type=float, default=2.6, help="영역 = 손바닥 크기 x 이 값")
    ap.add_argument("--roi-ahead", type=float, default=0.25, help="영역 중심을 손가락 쪽으로 손바닥 x 이 값만큼")
    ap.add_argument("--crop", type=int, default=192, help="모델 입력 크기")
    ap.add_argument("--rot-sd", type=float, default=20.0, help="손 방향 흔들기 표준편차(도)")
    ap.add_argument("--rot-wide", type=float, default=0.0, help="이 비율은 손 방향을 -120~120도에서 고르게")
    ap.add_argument("--far-neg", type=float, default=0.0, help="이 비율은 원본 사진의 손 아닌 곳(얼굴/몸/옷)을 '손 없음'으로")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    items = D.load_items(a.data)
    tr, va = D.split_by_user(items)
    print(f"images {len(items)}  train {len(tr)}  val {len(va)} (users split)  device {dev}", flush=True)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmpl = D.mean_template(tr)
    roi_kw = dict(roi_scale=a.roi_scale, roi_ahead=a.roi_ahead, crop=a.crop)
    val = make_val(va, per_item=3, roi_kw=dict(roi_kw, rot_sd=a.rot_sd, rot_wide=a.rot_wide, far_prob=a.far_neg))
    roi_kw = dict(roi_kw, rot_sd=a.rot_sd, rot_wide=a.rot_wide, far_prob=a.far_neg)

    model = KP6Net().to(dev)
    ds = TrainSet(tr, a.repeats, seed=0, roi_kw=roi_kw)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * math.ceil(len(ds) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    w_kp = torch.tensor([1.5, 1.0, 1.0, 1.0, 1.5, 1.0], device=dev)   # 손목, 중지 뿌리(손 크기) 조금 더
    best = None
    for ep in range(a.epochs):
        ds.epoch = ep
        dl = torch.utils.data.DataLoader(ds, a.batch, shuffle=True, num_workers=a.workers,
                                         persistent_workers=False, drop_last=True)
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, kp, pres, palm in dl:
            x, kp, pres, palm = x.to(dev), kp.to(dev), pres.to(dev), palm.to(dev)
            k, l = model(x)
            pos = pres > 0.5
            l_kp = ((k - kp).abs().sum(-1) * w_kp / palm[:, None].clamp(min=0.05))[pos].mean() if pos.any() else 0.0
            known = pres >= 0                                   # -1: 애매해서 손 있음 학습에서 뺌
            l_p = nn.functional.binary_cross_entropy_with_logits(l[known], pres[known]) if known.any() else 0.0
            loss = l_kp + 0.5 * l_p
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += float(loss); n += 1
        rep = evaluate(model, val, dev)
        score = np.mean([b["work_ok"] for b in rep["bins"].values()])
        line = "  ".join(f"{k}:{v['work_ok']:.2f}/{v['size_ratio']:.2f}" for k, v in rep["bins"].items())
        print(f"ep {ep + 1:2d} loss {tot / max(n, 1):.3f}  val work_ok/size {line}  pres {rep['presence_acc']:.3f}  "
              f"{time.time() - t0:.0f}s", flush=True)
        if best is None or score > best[0]:
            best = (score, ep + 1, rep)
            torch.save(model.state_dict(), f"{a.out}.pt")

    model.load_state_dict(torch.load(f"{a.out}.pt", map_location=dev))
    model.eval().cpu()
    torch.onnx.export(model, torch.zeros(1, 3, a.crop, a.crop), f"{a.out}.onnx", input_names=["image"],
                      output_names=["kp", "presence"], opset_version=17, dynamo=False)
    meta = dict(kp=D.KP6, crop=a.crop, roi=D.ROI_MODE, roi_scale=a.roi_scale, roi_ahead=a.roi_ahead, template21=tmpl.tolist(), best_epoch=best[1], val=best[2],
                train_images=len(tr), val_images=len(va))
    pathlib.Path(f"{a.out}.json").write_text(json.dumps(meta, indent=1))
    print("best epoch", best[1], json.dumps(best[2], indent=1))


if __name__ == "__main__":
    main()
