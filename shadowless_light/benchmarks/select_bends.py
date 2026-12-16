from benchmarks.articulation import angles, distribution
import numpy as np
from pathlib import Path

if __name__ == '__main__':
    selected = []
    for source in ['interhand','anyhand']:
        path = Path(f'results/{source}_xyz.npz')
        if source == 'anyhand' and not path.exists():
            from benchmarks.extra_pose_data import anyhand
            items = {n.replace('/','_'):d['keypoints_3d'] for n,d in anyhand()}
            np.savez_compressed(path,ids=list(items),xyz=list(items.values()))
        with np.load(path) as records:
            a, _ = angles(records['xyz'])
            pip, dip = a[...,0], a[...,1]
            mixed = (pip.max(1)>=60) & (pip.min(1)<=25)
            strong = dip.max(1)>=60
            names = [source+'_'+str(i) for i in records['ids'][mixed | strong]]
            print(source,distribution(records['xyz']),len(names))
            assert all((Path('data/extra')/source/'labels/train'/f'{n}.txt').exists() for n in names)
            selected.extend(names)
    Path('results/selected.txt').write_text('\n'.join(selected)+'\n')
