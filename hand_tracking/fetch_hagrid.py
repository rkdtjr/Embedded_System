"""HaGRID v2에서 손 사진 일부만 받기 (zip 전체를 받지 않고 HTTP 부분 요청으로 필요한 파일만 꺼냄).

    python fetch_hagrid.py --classes point thumb_index ok grip grabbing palm --per-class 400

고르는 기준
  - 그 동작을 하는 손에 21점 라벨이 있음 (HaGRID가 MediaPipe로 자동 생성한 라벨)
  - 21점이 모두 사진 안 (손 전체가 보여야 잘라서 만든 학습 데이터의 정답이 정확함)
  - 손 박스 높이가 사진 높이의 min_h 이상 (가까이 확대해도 선명하도록)
결과
  data/hagrid/images/<동작>/<id>.jpg
  data/hagrid/labels.json   {id: {cls, user_id, w, h, bbox_px, lm_px(21x2)}}
라이선스: HaGRID는 CC BY-SA 4.0 계열. 데이터나 그 파생물을 공개 배포할 때는 출처 표기와 같은 조건 공유가 필요.
"""
import argparse
import json
import pathlib
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from remotezip import RemoteZip

B = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/"
ANN = B + "annotations_with_landmarks/annotations.zip"
V1 = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid/hagrid_dataset_new_554800/hagrid_dataset/"
V2_NEW = {"grabbing", "grip", "hand_heart", "hand_heart2", "holy", "little_finger", "middle_finger", "one", "point",
          "rock", "take_picture", "three3", "three_gun", "thumb_index", "thumb_index2", "timeout", "xsign", "no_gesture"}


def image_zip(cls):
    """v2에서 새로 생긴 동작은 hagrid_v2_zip, 원래 동작은 v1 경로 (README 표 기준)"""
    return B + f"hagrid_v2_zip/{cls}.zip" if cls in V2_NEW else V1 + f"{cls}.zip"


def load_ann(cls, splits=("test", "train")):
    ann = {}
    with RemoteZip(ANN) as z:
        for sp in splits:
            ann.update(json.loads(z.read(f"annotations/{sp}/{cls}.json")))
    return ann


def flat_enough(lm, min_flat, aspect=(1440, 1920)):
    """손이 카메라를 향해 누운 사진 제외. 사진 크기를 모르므로 세로 1440x1920으로 가정 (받은 뒤 다시 거름)."""
    import numpy as np
    p = np.array(lm) * aspect
    return np.linalg.norm(p[9] - p[0]) / max(1.4 * np.linalg.norm(p[17] - p[5]), 1e-9) >= min_flat


def pick(ann, cls, n, min_h, rng, have=(), min_flat=0.9):
    cands = []
    for iid, a in ann.items():
        labels = a.get("labels", [])
        lms = a.get("hand_landmarks", [])
        boxes = a.get("bboxes", [])
        for k, lab in enumerate(labels):
            if lab != cls or k >= len(lms) or k >= len(boxes):
                continue
            lm = lms[k]
            if not lm or len(lm) != 21:
                continue
            if any(not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) for x, y in lm):
                continue
            if boxes[k][3] < min_h:
                continue
            if not flat_enough(lm, min_flat):
                continue
            cands.append((iid, k))
            break
    rng.shuffle(cands)
    cands.sort(key=lambda c: c[0] not in have)      # 이미 받은 사진 먼저
    return cands[:n], len(cands)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="+",
                    default=["ok:450", "thumb_index:400", "thumb_index2:300", "one:400", "palm:300",
                             "grabbing:250", "three:150", "peace:150"], help="동작:장수")
    ap.add_argument("--per-class", type=int, default=400, help="장수를 안 적은 동작")
    ap.add_argument("--min-h", type=float, default=0.2)
    ap.add_argument("--out", default="data/hagrid")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-gb", type=float, default=6.0)
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    lab_path = out / "labels.json"
    labels = json.loads(lab_path.read_text()) if lab_path.exists() else {}
    rng = random.Random(0)
    total = sum(p.stat().st_size for p in (out / "images").rglob("*.jpg"))
    lock = threading.Lock()

    for spec in a.classes:
        cls, _, n = spec.partition(":")
        n = int(n) if n else a.per_class
        ann = load_ann(cls)
        have = {q.stem for q in (out / "images" / cls).glob("*.jpg")} if (out / "images" / cls).exists() else set()
        chosen, ncand = pick(ann, cls, n, a.min_h, rng, have)
        print(f"{cls}: annotated {len(ann)}, usable {ncand}, take {len(chosen)}", flush=True)
        d = out / "images" / cls
        d.mkdir(exist_ok=True)
        todo = [(iid, k) for iid, k in chosen if not (d / f"{iid}.jpg").exists()]
        local = threading.local()

        def get(item):
            nonlocal total
            iid, k = item
            if total > a.max_gb * 1e9:
                return 0
            if not hasattr(local, "z"):
                local.z = RemoteZip(image_zip(cls))
            for attempt in range(3):
                try:
                    data = local.z.read(f"{iid}.jpg" if cls in V2_NEW else f"{cls}/{iid}.jpg")   # v1 zip은 동작 폴더 안
                    break
                except Exception:
                    if attempt == 2:
                        return 0
                    time.sleep(2)
            (d / f"{iid}.jpg").write_bytes(data)
            with lock:
                total += len(data)
            return len(data)

        t0 = time.time()
        with ThreadPoolExecutor(a.threads) as ex:
            for i, n in enumerate(ex.map(get, todo), 1):
                if i % 50 == 0:
                    print(f"  {cls} {i}/{len(todo)}  total {total / 1e9:.2f} GB  {time.time() - t0:.0f}s", flush=True)
        for iid, k in chosen:
            if not (d / f"{iid}.jpg").exists():
                continue
            e = ann[iid]
            labels[iid] = dict(cls=cls, user_id=e.get("user_id", ""), bbox=e["bboxes"][k],
                               lm=e["hand_landmarks"][k])        # 둘 다 0~1 정규화 좌표
        lab_path.write_text(json.dumps(labels))
        if total > a.max_gb * 1e9:
            print("size limit reached", flush=True)
            break
    print(f"done: {len(labels)} images, {total / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
