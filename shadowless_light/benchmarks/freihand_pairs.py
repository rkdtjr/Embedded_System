"""Compare two SimCC checkpoints on matching original and composited FreiHAND validation crops."""
import argparse
import json
import zipfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from training.train_simcc_pose import _load_pose_index, AmodalHandCropDataset
from shadowless_ai.models.simcc_pose import AmodalSimCCPose, decode_simcc


@torch.no_grad()
def compare(args):
    models = []
    for path in args.models:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = AmodalSimCCPose(ckpt['backbone'], pretrained=False, img_size=ckpt['img_size'],
                                num_bins=ckpt['num_bins'])
        model.load_state_dict(ckpt['state_dict'])
        models.append(model.cuda().eval())
    items = [it for it in _load_pose_index(args.root, "val") if it[0].stem.startswith("freihand_")]
    if not items:
        raise ValueError("Missing validation images")
    dest = args.root / "val_composite"
    dest.mkdir(exist_ok=True)
    pairs = []
    with zipfile.ZipFile(args.archive) as z:
        for path, box, pts in items:
            i = int(path.stem.split('_')[-1])
            if not 31000 <= i < 32560:
                raise ValueError(path)
            new = dest / path.name
            new.write_bytes(z.read(f"training/rgb/{i + 32560 * (1 + i % 3):08d}.jpg"))
            pairs.append((new, box, pts))
    results = {"weights": [str(p) for p in args.models], "pairs": len(pairs)}
    for name, data in [('green', items), ('composite', pairs)]:
        totals = torch.zeros((len(models), 4), device='cuda', dtype=torch.long)
        for x, coords, flags in DataLoader(AmodalHandCropDataset(data, augment=False), batch_size=96, num_workers=4):
            x, coords, flags = x.cuda(), coords.cuda(), flags.cuda()
            for k, model in enumerate(models):
                pred, _ = decode_simcc(*model(x))
                hit = torch.linalg.norm(pred - coords, dim=-1) <= .05 / 1.5
                mask = flags == 2
                totals[k] += torch.stack([(hit & mask).sum(), mask.sum(), (hit & mask)[:, 4::4].sum(),
                                          mask[:, 4::4].sum()])
        results[name] = [dict(pck=h/n, tip_pck=t/m, joints=n, tips=m) for h,n,t,m in totals.tolist()]
    print(json.dumps(results, indent=2))
    (args.root.parent / "pairs.json").write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("models", type=Path, nargs=2)
    p.add_argument("--archive", type=Path, default=Path("data/freihand/FreiHAND_pub_v2.zip"))
    compare(p.parse_args())
