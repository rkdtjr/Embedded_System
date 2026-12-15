"""저장된 화면(snaps)으로 추적기 비교. 사진마다 따로(이전 프레임 없이) 처음 찾기를 시험한다.
표시가 그려진 사진이면 주황 선/초록 점/글자를 지우고(inpaint) 돌린다. *_raw.jpg가 있으면 그것을 씀.

    python test_snaps.py --snaps snaps --kp6 models/kp6v2.onnx models/kp6v4.onnx
"""
import argparse
import pathlib

import cv2
import numpy as np

from hand_tracker import make_tracker
from run_camera import draw


def clean(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(bgr, (0, 170, 220), (60, 230, 255))
    green = cv2.inRange(bgr, (0, 220, 0), (80, 255, 80))
    mask = cv2.dilate(orange | green, np.ones((5, 5), np.uint8))
    mask[:32] = 255                      # 위 글자
    mask[-24:] = 255                     # 아래 글자
    return cv2.inpaint(bgr, mask, 5, cv2.INPAINT_TELEA)


def load(snaps):
    out = []
    for f in sorted(pathlib.Path(snaps).glob("*.jpg")):
        if f.stem.endswith("_raw"):
            continue
        raw = f.with_name(f.stem + "_raw.jpg")
        bgr = cv2.imread(str(raw)) if raw.exists() else clean(cv2.imread(str(f)))
        out.append((f.stem, bgr))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snaps", default="snaps")
    ap.add_argument("--kp6", nargs="*", default=["models/kp6v2.onnx"])
    ap.add_argument("--presence", type=float, nargs="*", default=[0.1])
    ap.add_argument("--out", default="snaps_eval")
    a = ap.parse_args()
    imgs = load(a.snaps)
    specs = [("mediapipe", {}), ("roi", dict(presence_min=0.3))]
    for k in a.kp6:
        for pr in a.presence:
            specs.append((f"{pathlib.Path(k).stem} p{pr}", dict(presence_min=pr, landmark="kp6:" + k, search_every=1, confirm=0)))
    outdir = pathlib.Path(a.out); outdir.mkdir(exist_ok=True)
    table = {}
    for name, kw in specs:
        kind = "mediapipe" if name == "mediapipe" else "roi"
        tiles, found = [], []
        for stem, bgr in imgs:
            tr = make_tracker(kind, **kw)          # 사진마다 새로 (처음 찾기)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            hands = tr.process(rgb, 0)
            src = getattr(tr, "source", "")
            found.append(bool(hands))
            t = draw(bgr.copy(), hands, f"{name} {'HAND ' + src if hands else '-'}")
            cv2.putText(t, stem, (520, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            tiles.append(cv2.resize(t, (320, 240)))
            if hasattr(tr, "close"):
                tr.close()
        while len(tiles) % 7:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 7]) for i in range(0, len(tiles), 7)])
        safe = name.replace(" ", "_").replace(".", "")
        cv2.imwrite(str(outdir / f"{safe}.jpg"), sheet)
        table[name] = found
        print(f"{name:22s} found {sum(found)}/{len(found)}")
    stems = [s for s, _ in imgs]
    with open(outdir / "found.csv", "w") as f:
        f.write("snap," + ",".join(table) + "\n")
        for i, s in enumerate(stems):
            f.write(s + "," + ",".join(str(int(v[i])) for v in table.values()) + "\n")


if __name__ == "__main__":
    main()
