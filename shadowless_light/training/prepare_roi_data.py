"""Run from the isolated job directory. Keep one verified archive per worker."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import urllib.request
import time
import json
import random
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np

from benchmarks.extra_pose_data import ArrayReader
from benchmarks.interhand_order import records
from training.prepare_extra import index_parts
from training.prepare_freihand_amodal import format_freihand_label

AWS = 'https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/InterHand2.6M/InterHand2.6M.images.5.fps.v1.0/'
HF = 'https://huggingface.co/datasets/chen-si-02/AnyHand-Dataset/resolve/main/'
TARGET = 125000
rng = random.Random(42)


def ranged_download(url, tmp):
    with urllib.request.urlopen(urllib.request.Request(url,method='HEAD'), timeout=40) as r:
        size = int(r.headers['Content-Length'])
    block = 8*1024**2
    with tmp.open('wb') as target:
        def fetch(start):
            end = min(size, start+block)
            req = urllib.request.Request(url, headers={'Range':f'bytes={start}-{end-1}'})
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(req, timeout=90) as r:
                        if r.status != 206 or r.headers['Content-Range'] != f'bytes {start}-{end-1}/{size}':
                            raise OSError('Unexpected S3 range')
                        data = r.read(end-start)
                    if len(data)!=end-start or os.pwrite(target.fileno(),data,start)!=len(data):
                        raise OSError('Incomplete block')
                    return
                except OSError:
                    if attempt==3:
                        raise
                    time.sleep(2**attempt)
        with ThreadPoolExecutor(max_workers=10) as pool:
            for i,_ in enumerate(pool.map(fetch,range(0,size,block)),1):
                if i%32==0:
                    print('downloaded',i*8,'MiB')


def download(url, path, digest, method):
    if shutil.disk_usage('.').free < 8*1024**3:
        raise RuntimeError('Low disk space')
    for attempt in range(3):
        if not path.exists():
            tmp = path.with_suffix('.download')
            if url.startswith(AWS) and attempt<2:
                try:
                    ranged_download(url,tmp)
                except Exception as err:
                    print('range download failed',err)
                    continue
            else:
                result = subprocess.run(['curl','-fsSL','--retry','3','--connect-timeout','30',
                                         '--speed-limit','1024','--speed-time','90','-o',str(tmp),url])
                if result.returncode:
                    continue
            tmp.replace(path)
        with path.open('rb') as f:
            if hashlib.file_digest(f,method).hexdigest() == digest:
                return True
        path.unlink()
    print('failed',path)
    return False


def any_rows(root):
    shards = [json.loads(x) for x in (root/'shards.jsonl').read_text().splitlines()]
    rng.shuffle(shards)
    for s in shards:
        if not s['path'].startswith('data/train/single/'):
            continue
        path = root/Path(s['path']).name
        if int(path.stem)<10:
            continue
        print('downloading',path)
        if not download(HF+s['path'],path,s['sha256'],'sha256'):
            continue
        with tarfile.open(path) as archive:
            for m in archive:
                if not m.isfile() or not m.name.endswith('.data.pyd'):
                    continue
                d = ArrayReader(archive.extractfile(m)).load()[0]
                key = m.name.split('.')[0]
                assert key.isdecimal()
                xyz = d['keypoints_3d']
                z = (xyz[:,2]-xyz[0,2])*d['focal_length']/xyz[0,2]
                xy = d['keypoints_2d']
                if (xy[:,2]>0).all():
                    yield path.stem+'_'+key,archive.extractfile(key+'.jpg').read(),xy[:,:2],xyz,z
        path.unlink()


def inter_rows(root):
    parts = [x.split()[0] for x in (root/'map.txt').read_text().splitlines() if '/train/' in x]
    rng.shuffle(parts)
    checks = {name.split('.')[-1]:(name,digest) for digest,name in
              (x.split() for x in (root/'checksums').read_text().splitlines())}
    print('indexing valid train single hands')
    lookup = {item['file_name']:(item['id'],pts[:,:2],item['xyz'],item['depth_px'])
              for item,pts in records()}
    print('indexed',len(lookup))
    for part in parts:
        name,digest = checks[part]
        path = root/name
        print('downloading',name)
        if not download(AWS+name,path,digest,'md5'):
            continue
        files = index_parts()
        keys = sorted(lookup.keys() & files.keys())
        rng.shuffle(keys)
        print('candidates',len(keys))
        with path.open('rb') as f:
            for key in keys:
                source,offset,size = files[key]
                if source != path:
                    continue
                f.seek(offset)
                idx,xy,xyz,z = lookup[key]
                yield str(idx),f.read(size),xy,xyz,z
        path.unlink()


def main(source):
    root = Path('data')/source
    for kind in ('images','labels'):
        (root/kind/'train').mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    rows = {'anyhand':any_rows,'interhand':inter_rows}[source]
    meta = root/'xyz.jsonl'
    seen = set()
    if meta.exists():
        with meta.open() as f:
            seen = {json.loads(x)['id'] for x in f}
    with meta.open('a') as out:
        for key,rgb,xy,xyz,z in rows(root):
            stem = source+'_'+key
            if stem in seen:
                continue
            img = cv2.imdecode(np.frombuffer(rgb,np.uint8),cv2.IMREAD_COLOR)
            if img is None:
                continue
            h,w = img.shape[:2]
            if not ((xy>=0)&(xy<[w,h])).all() or not np.isfinite(xyz).all() or not np.isfinite(z).all():
                continue
            label = format_freihand_label(xy,w,h)
            if not label:
                continue
            (root/'images/train'/f'{stem}.jpg').write_bytes(rgb)
            (root/'labels/train'/f'{stem}.txt').write_text(label)
            print(json.dumps(dict(id=stem,xyz=xyz.tolist(),depth_px=z.tolist())),file=out)
            seen.add(stem)
            if len(seen)%1000==0:
                out.flush()
                print('saved',len(seen))
            if len(seen)>=TARGET:
                break
    if len(seen)<TARGET:
        raise RuntimeError(f'Only {len(seen)} samples')
    (root/'done').touch()


if __name__=='__main__':
    main(sys.argv[1])
