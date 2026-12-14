"""Count projection patterns, independent of predictions. One FreiHAND version per index."""
import json
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image


def samples():
    with tarfile.open('results/freihand_labels.tar.gz', 'r|gz') as tar:
        for member in tar:
            p = Path(member.name)
            if member.isfile() and int(p.stem.split('_')[-1]) < 32560:
                yield 'frei/'+p.parent.name, tar.extractfile(member).read().decode(), (224,224)
    root = Path('data/datasets')
    for split in ('train','val'):
        for p in sorted((root/'labels'/split).glob('*.txt')):
            image = root/'images'/split/p.with_suffix('.jpg').name
            with Image.open(image if image.exists() else image.with_suffix('.png')) as im:
                for row in p.read_text().splitlines():
                    if row.strip():
                        yield 'base/'+split, row, im.size


def audit(rows):
    p = np.stack(rows)
    idx = [4,8,12,16,20]
    valid = (p[:,idx,2] == 2).all(1)
    xy = p[valid,:,:2]
    tips = xy[:,idx]
    side = np.ptp(xy,axis=1).max(1)
    x = tips[:,:,0]
    order = x.argsort(1)
    target = np.array([0,4,1,3,2])
    match = (order == target).all(1) | (order == target[::-1]).all(1)
    gap = np.diff(np.sort(x,axis=1),axis=1).min(1)
    # Screen-space proxy for a low little fingertip and raised central fingers.
    y = tips[:,:,1]
    low_pinky = (y[:,4] - y[:,1:4].max(1) > .10*side) & (xy[:,0,1]-y[:,4] > .25*side)
    clear = gap > .02*side
    i,j = np.triu_indices(5,1)
    near = np.linalg.norm(tips[:,i]-tips[:,j],axis=2).min(1)
    # Strict interior intersections between different projected MCP-to-tip chains.
    def cross(a,b,c):
        u,v = b-a,c-a
        return u[:,0]*v[:,1]-u[:,1]*v[:,0]
    intersects = np.zeros(len(xy),bool)
    for f,g in zip(i,j):
        for k in range(4*f+1,4*f+4):
            for l in range(4*g+1,4*g+4):
                a,b,c,d = xy[:,[k,k+1,l,l+1]].transpose(1,0,2)
                intersects |= (cross(a,b,c)*cross(a,b,d)<0)&(cross(c,d,a)*cross(c,d,b)<0)
    return dict(total=len(p),five_tips=len(x),target_or_mirror=int(match.sum()),
                target_gap_2pct=int((match & clear).sum()),
                target_low_pinky=int((match & clear & low_pinky).sum()),
                close_8pct=int((near<.08*side).sum()),cross=int(intersects.sum()),
                cross_and_close=int((intersects & (near<.08*side)).sum()))


if __name__ == '__main__':
    groups = {}
    for name,row,size in samples():
        pts = np.asarray(row.split()[5:],float).reshape(21,3)
        if (pts[:,2] > 0).all():
            groups.setdefault(name,[]).append(pts*[*size,1])
    result = {name:audit(rows) for name,rows in groups.items()}
    print(json.dumps(result,indent=2))
