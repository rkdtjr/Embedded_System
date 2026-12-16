"""Isolated dataset with candidate negative strips beyond all labeled hands."""
from pathlib import Path
import cv2
import numpy as np
import yaml

src = Path('runs/simcc_pose/aligned_1212/detector_data').resolve()
dst = Path('runs/simcc_pose/background_1215/data').resolve()
cfg = yaml.safe_load((src/'data.yaml').read_text())
cfg['path'] = str(dst)
for split, limit in [('train', 7000), ('val', 1000)]:
    images = dst/'images'/split
    labels = dst/'labels'/split
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    paths = sorted((src/'images'/split).glob('*'))
    np.random.default_rng(42).shuffle(paths)
    count = 0
    for path in paths:
        label = src/'labels'/split/(path.stem+'.txt')
        for link, target in [(images/path.name,path),(labels/label.name,label)]:
            if not link.exists():
                link.symlink_to(target)
        if count >= limit:
            continue
        rows = np.loadtxt(label,ndmin=2)
        if rows.shape[1] != 68:
            continue
        xy, wh = rows[:,1:3], rows[:,3:5]
        pts = rows[:,5:].reshape(-1,3)
        pts = pts[pts[:,2]>0,:2]
        if not len(pts):
            continue
        img = cv2.imread(str(path))
        h,w = img.shape[:2]
        size = np.array([w,h])
        pad = .20 * (wh*size).max()
        lo = np.minimum((xy-wh/2).min(0),pts.min(0))
        hi = np.maximum((xy+wh/2).max(0),pts.max(0))
        x,y = np.maximum(0,np.floor(lo*size-pad)).astype(int)
        r,b = np.ceil(hi*size+pad).astype(int)
        strip = max([img[:y],img[b:],img[:,:x],img[:,r:]],key=lambda s:s.size)
        if min(strip.shape[:2]) < 64:
            continue
        a,c = strip.shape[:2]
        strip = strip[:2*c,:2*a]
        name = 'bg_'+path.stem
        assert cv2.imwrite(str(images/(name+'.jpg')),strip)
        (labels/(name+'.txt')).write_text('')
        count += 1
    print(split,len(paths),count,flush=True)
    assert count > 0
(dst/'data.yaml').write_text(yaml.safe_dump(cfg))
