"""Isolated YOLO data view, one composite per pose, no changes to source files."""
from pathlib import Path
import numpy as np
import yaml

root = Path('runs/simcc_pose/aligned_1212/detector_data').resolve()
base = Path('data/datasets_amodal').resolve()
rgb = Path('runs/simcc_pose/mnv4_sets123_60/rgb').resolve()
config = yaml.safe_load((base/'data.yaml').read_text())
for split in ['train','val']:
    for kind in ['images','labels']:
        (root/kind/split).mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(43 if split=='train' else 42)
    count = 0
    for path in sorted((base/'labels'/split).glob('*.txt')):
        if path.stem.startswith('freihand_'):
            idx = int(path.stem.split('_')[-1]) % 32560
            assert (idx<31000)==(split=='train')
            img = rgb/f'{idx+32560*int(rng.integers(1,4)):08d}.jpg'
            count += 1
        else:
            img = base/'images'/split/path.with_suffix('.jpg').name
            if not img.exists(): img=img.with_suffix('.png')
        for kind,src in [('images',img),('labels',path)]:
            dest = root/kind/split/(path.stem+src.suffix)
            if not dest.exists(): dest.symlink_to(src.resolve(strict=True))
            assert dest.samefile(src)
    print(split,count)
    assert count==(31000 if split=='train' else 1560)
config['path']=str(root)
(root/'data.yaml').write_text(yaml.safe_dump(config))
