"""Stream the official five fps InterHand annotations without expanding all JSON in RAM."""
import json
import mmap
from pathlib import Path
import re

import numpy as np
from benchmarks.finger_order import audit

ROOT = Path('data/interhand')
ORDER = [20,3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12,19,18,17,16]


def records(human_only=False, allowed=None):
    human = set(map(int,(ROOT/"human_ids").read_text().split())) if human_only else None
    camera = json.loads((ROOT/'camera.json').read_text())
    joints = json.loads((ROOT/'joint.json').read_text())
    with (ROOT/'data.json').open('rb') as source, mmap.mmap(source.fileno(),0,access=mmap.ACCESS_READ) as data:
        split = data.find(b'"annotations"')
        assert split>0 and data[-2:]==b']}'
        pattern = re.compile(rb'\{[^{}]+\}')
        images = pattern.finditer(data,0,split)
        labels = pattern.finditer(data,split)
        for im,ann in zip(images,labels,strict=True):
            label = json.loads(ann[0])
            if human_only and label['id'] not in human:
                continue
            if label['hand_type'] not in ('right','left') or not label['hand_type_valid']:
                continue
            item = json.loads(im[0])
            assert item['id']==label['image_id']
            if allowed is not None and item['file_name'] not in allowed:
                continue
            idx = np.array(ORDER)+(21 if label['hand_type']=='left' else 0)
            if not np.asarray(label['joint_valid'])[idx].all():
                continue
            cap,cam = str(item['capture']),item['camera']
            c = camera[cap]
            xyz = np.asarray(joints[cap][str(item['frame_idx'])]['world_coord'])[idx]
            view = (xyz-c['campos'][cam])@np.asarray(c['camrot'][cam]).T
            xy = view[:,:2]/view[:,2:]*c['focal'][cam]+c['princpt'][cam]
            if ((xy>=0)&(xy<[item['width'],item['height']])).all():
                item["xyz"] = view
                item['depth_px'] = (view[:,2]-view[0,2])*c['focal'][cam][0]/view[0,2]
                yield item, np.column_stack((xy,np.full(21,2)))


if __name__=='__main__':
    counts = {}
    rows = []
    def flush():
        if rows:
            for k,v in audit(rows).items():
                counts[k] = counts.get(k,0)+v
            rows.clear()
    for item,pts in records():
        rows.append(pts)
        if len(rows)==10000:
            flush()
    flush()
    print(json.dumps(counts,indent=2))
