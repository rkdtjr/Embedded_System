"""labels.json에 사진 속 모든 손 상자(boxes, 0~1 [x, y, w, h])를 추가. 원격 zip에서 라벨 json만 읽음."""
import json
import pathlib
from concurrent.futures import ThreadPoolExecutor

from fetch_hagrid import load_ann

p = pathlib.Path("data/hagrid/labels.json")
lab = json.loads(p.read_text())
classes = sorted({e["cls"] for e in lab.values()})


def one(cls):
    ann = load_ann(cls)
    n = 0
    for iid, e in lab.items():
        if e["cls"] == cls and iid in ann:
            e["boxes"] = ann[iid].get("bboxes", [])
            n += 1
    print(cls, n, flush=True)


with ThreadPoolExecutor(4) as ex:
    list(ex.map(one, classes))
missing = sum("boxes" not in e for e in lab.values())
p.write_text(json.dumps(lab))
print("done, missing", missing)
