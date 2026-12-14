"""Convert verified single-hand training samples into RGB, boxes, 21 points and depth."""
import argparse
from hashlib import md5
import json
import mmap
from pathlib import Path
import tarfile

import cv2
import numpy as np

from benchmarks.extra_pose_data import anyhand
from benchmarks.interhand_order import ROOT, records
from training.prepare_freihand_amodal import format_freihand_label


def index_parts():
    files = {}
    for line in (ROOT/'checksums').read_text().splitlines():
        digest, filename = line.split()
        path = ROOT/filename
        if not path.exists():
            continue
        with path.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
            assert md5(m).hexdigest()==digest
            # A part may begin and end in the middle of a JPEG. Locate full TAR entries only.
            offset = 0
            while True:
                idx = m.find(b'ustar',offset)
                if idx<0: break
                offset = idx+5
                start = idx-257
                try:
                    h = tarfile.TarInfo.frombuf(m[start:start+512],'utf8','strict')
                except (tarfile.HeaderError, UnicodeError):
                    continue
                if not h.isfile() or start+512+h.size>len(m):
                    continue
                if '/images/train/' in h.name and h.name.endswith('.jpg'):
                    files[h.name.split('/images/train/')[1]]=(path,start+512,h.size)
    return files


def interhand_rows():
    files = index_parts()
    print('Indexed',len(files),'train JPEGs',flush=True)
    human_ids = set(map(int,(ROOT/'human_ids').read_text().split()))
    human, machine = [], []
    for item,pts in records(allowed=files):
        (human if item['id'] in human_ids else machine).append((item,pts))
    np.random.default_rng(42).shuffle(machine)
    print('human',len(human),'machine candidates',len(machine),flush=True)
    for item,pts in human+machine[:max(0,10240-len(human))]:
        path,offset,size = files[item['file_name']]
        with path.open('rb') as f:
            f.seek(offset)
            yield str(item['id']), f.read(size), pts[:,:2], item['depth_px']


def anyhand_rows():
    current = None
    archive = None
    for name,d in anyhand():
        shard,key = name.split('/')
        if current != shard:
            if archive: archive.close()
            archive = tarfile.open(f'data/anyhand/{shard}.tar')
            current = shard
        xyz = d['keypoints_3d']
        z = (xyz[:,2]-xyz[0,2])*d['focal_length']/xyz[0,2]
        yield name.replace('/','_'),archive.extractfile(key+'.jpg').read(),d['keypoints_2d'][:,:2],z
    if archive: archive.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',choices=['interhand','anyhand'])
    args = parser.parse_args()
    root = Path('data/extra')/args.source
    for kind in ['images','labels']:
        (root/kind/'train').mkdir(parents=True,exist_ok=True)
    depths = {}
    rows = interhand_rows if args.source=='interhand' else anyhand_rows
    for index,rgb,xy,z in rows():
        h,w = cv2.imdecode(np.frombuffer(rgb,np.uint8),cv2.IMREAD_COLOR).shape[:2]
        if not ((xy>=0)&(xy<[w,h])).all(): continue
        label = format_freihand_label(xy,w,h)
        if not label or not np.isfinite(z).all(): continue
        stem = args.source+'_'+index
        depths[stem]=z.tolist()
        (root/'images/train'/f'{stem}.jpg').write_bytes(rgb)
        (root/'labels/train'/f'{stem}.txt').write_text(label)
    if not depths: raise ValueError("No complete hands")
    (root/'depth.json').write_text(json.dumps(depths))
    print(args.source,len(depths))


if __name__=='__main__':
    main()
