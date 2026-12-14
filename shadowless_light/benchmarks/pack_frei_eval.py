"""Pack matching FreiHAND validation images and labels from the existing training server."""
import argparse
from pathlib import Path
from zipfile import ZipFile


def pack(archive, labels, output):
    output.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(archive) as src, ZipFile(output, 'x') as dest:
        for idx in range(31000, 32560):
            for version in range(4):
                name = f"{idx + 32560 * version:08d}.jpg"
                dest.writestr(name, src.read("training/rgb/" + name))
            dest.write(labels / f"freihand_{idx:08d}.txt", f"{idx:08d}.txt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, default=Path('data/freihand/FreiHAND_pub_v2.zip'))
    p.add_argument('--labels', type=Path, default=Path('runs/pose_audit_1212/data/all_labels/val'))
    p.add_argument('--out', type=Path, default=Path('data/frei_eval/val_rgb.zip'))
    args = p.parse_args()
    pack(args.archive, args.labels, args.out)
