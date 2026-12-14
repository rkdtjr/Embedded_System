"""Project single hands from the public training splits. No data is used for evaluation."""
from pathlib import Path
import json
import tarfile
import pickle

import numpy as np
from benchmarks.finger_order import audit


class ArrayReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'numpy' and name in ('dtype','ndarray'):
            return getattr(np,name)
        if module in ('numpy.core.multiarray','numpy._core.multiarray') and name in ('_reconstruct','scalar'):
            return getattr(np._core.multiarray,name)
        raise pickle.UnpicklingError(f'Unexpected object {module}.{name}')


def anyhand():
    for p in sorted(Path('data/anyhand').glob('*.tar')):
        with tarfile.open(p) as tar:
            for m in tar:
                if m.name.endswith('.data.pyd'):
                    data = ArrayReader(tar.extractfile(m)).load()
                    yield p.stem+'/'+m.name.split('.')[0],data[0]


if __name__=='__main__':
    rows = []
    for name,data in anyhand():
        xy = np.asarray(data['keypoints_2d']).reshape(21,3)
        if (xy[:,2]>0).all():
            rows.append(np.column_stack((xy[:,:2],np.full(21,2))))
    print(json.dumps(audit(rows),indent=2))
