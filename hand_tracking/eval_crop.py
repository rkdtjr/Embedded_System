"""잘린 손 평가: 손이 다 보이는 사진으로 '다가가면서 손목이 화면 아래로 잘리는' 영상을 합성해 추적기 비교.

    python eval_crop.py --images samples/*.jpg --trackers mediapipe roi roi:presence_min=0.3

기준 21점(정답 대신)
  - 손 전체가 보이는 원본 사진에서 MediaPipe(IMAGE 모드)로 구한다. 손이 다 보일 때는 정확하다는 가정.
  - 합성 영상의 정답은 이 점들을 같은 변환으로 옮긴 것이라 화면 밖 점도 정답이 있다.

합성 카메라 (우리 스탠드 흉내)
  - 손가락이 영상 위쪽, 손목이 아래쪽이 되게 돌린다 (영상 아래쪽 = 바깥쪽 = 사용자 쪽).
  - 작업 지점(엄지·검지 끝 가운데에서 조금 앞)을 화면 중앙 근처에 둔다.
  - 손바닥 길이(손목-중지 뿌리)가 화면 높이의 25%에서 130%까지 커졌다가 다시 작아진다.
  - 작은 좌우 흔들림과 이미지 노이즈를 넣는다.
"""
import argparse
import glob
import json
import math
import pathlib
import time

import cv2
import numpy as np

from hand_tracker import _mp_landmarker, make_tracker

W, H = 640, 480
BINS = [(0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.35)]


def reference_landmarks(rgb, det):
    import mediapipe as mp
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.hand_landmarks:
        return None
    h, w = rgb.shape[:2]
    # 가장 큰 손
    best = max(res.hand_landmarks, key=lambda l: np.ptp([p.x * w for p in l]) + np.ptp([p.y * h for p in l]))
    return np.array([(p.x * w, p.y * h) for p in best], np.float64)


def work_point(p, ahead=0.15):
    palm = np.linalg.norm(p[9] - p[0])
    d = p[8] - p[5]
    d = d / (np.linalg.norm(d) + 1e-9)
    return (p[4] + p[8]) / 2 + ahead * palm * d


def make_sequence(src, ref, n=150, rng=None, palm_from=0.25, palm_to=1.3, exit=False, others=None):
    """others: 다른 손 상자 (x0, y0, x1, y1) px. 프레임마다 변환해 seq.others[i]에 둠"""
    """src 이미지, ref 21점 -> 프레임 목록 [(rgb, gt 21x2, palm_frac)]"""
    rng = rng or np.random.default_rng(0)
    up = ref[9] - ref[0]
    ang = math.degrees(math.atan2(up[1], up[0])) + 90.0      # 손가락이 위로 오게 돌릴 각도
    palm_src = max(np.linalg.norm(ref[9] - ref[0]), np.linalg.norm(ref[5] - ref[0]), 1.4 * np.linalg.norm(ref[17] - ref[5]))
    wp = work_point(ref)
    out = []
    other_boxes = []
    for i in range(n):
        ph = i / (n - 1)
        tri = 1 - abs(2 * ph - 1)                               # 0 -> 1 -> 0
        frac = palm_from + (palm_to - palm_from) * tri
        scale = frac * H / palm_src
        jitter = 25 * math.sin(2 * math.pi * 2 * ph)            # 좌우 흔들림 (px)
        target = np.array([W / 2 + jitter, H / 2 + 0.08 * H * tri])   # 가까울수록 조금 아래로 (조준 지연 흉내)
        if exit:
            # 가운데쯤에서 손이 화면 오른쪽 밖으로 완전히 나갔다가 돌아옴
            slide = np.interp(ph, [0.35, 0.45, 0.6, 0.7], [0, 1, 1, 0])
            target[0] += slide * (W * 0.5 + frac * H * 3.0)
        M = cv2.getRotationMatrix2D((float(wp[0]), float(wp[1])), ang, scale)
        M[:, 2] += target - wp
        img = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        noise = rng.normal(0, 3.0, img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        gt = ref @ M[:, :2].T + M[:, 2]
        out.append((img, gt, frac))
        ob = []
        for x0, y0, x1, y1 in ([] if others is None else others):
            c = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) @ M[:, :2].T + M[:, 2]
            ob.append((*c.min(0), *c.max(0)))
        other_boxes.append(ob)
    seq = SeqList(out)
    seq.others = other_boxes
    return seq


class SeqList(list):
    others = None


def evaluate(trackers, seqs, save_dir=None):
    res = {}
    for spec in trackers:
        kind, _, opt = spec.partition(":")
        kw = {}
        for kv in filter(None, opt.split(",")):
            k, v = kv.split("=")
            kw[k] = type_of(v)
        rows = []
        t_run = 0.0
        for si, seq in enumerate(seqs):
            tr = make_tracker(kind, **kw)
            for fi, (img, gt, frac) in enumerate(seq):
                t0 = time.perf_counter()
                hands = tr.process(img, fi * 33)
                t_run += time.perf_counter() - t0
                palm = max(np.linalg.norm(gt[9] - gt[0]), np.linalg.norm(gt[5] - gt[0]), 1.4 * np.linalg.norm(gt[17] - gt[5]))
                if hands:
                    p = np.array([q[:2] for q in hands[0]["points"]])
                    tip = float(np.mean(np.linalg.norm(p[[4, 8]] - gt[[4, 8]], axis=1)) / palm)
                    wpe = float(np.linalg.norm(work_point(p) - work_point(gt)) / palm)
                    wrist = float(np.linalg.norm(p[0] - gt[0]) / palm)
                    psize = float(max(np.linalg.norm(p[9] - p[0]), np.linalg.norm(p[5] - p[0]), 1.4 * np.linalg.norm(p[17] - p[5])) / palm)
                else:
                    tip = wpe = wrist = psize = float("nan")
                gt_any = bool(np.any((gt[:, 0] >= 0) & (gt[:, 0] < W) & (gt[:, 1] >= 0) & (gt[:, 1] < H)))
                other = False
                if hands and getattr(seq, "others", None):
                    c = np.mean(p[[0, 5, 9, 17]], axis=0)
                    for x0, y0, x1, y1 in seq.others[fi]:
                        mx, my = (x1 - x0) * 0.2, (y1 - y0) * 0.2
                        if x0 - mx <= c[0] <= x1 + mx and y0 - my <= c[1] <= y1 + my:
                            other = True
                in_view = int(np.sum((gt[[0, 5, 9, 13, 17], 0] >= 0) & (gt[[0, 5, 9, 13, 17], 0] < W) &
                                     (gt[[0, 5, 9, 13, 17], 1] >= 0) & (gt[[0, 5, 9, 13, 17], 1] < H)))
                rows.append(dict(seq=si, frame=fi, frac=frac, found=bool(hands), gt_any=gt_any, other=other, tip=tip, work=wpe,
                                 wrist=wrist, size_ratio=psize, in_view=in_view,
                                 source=getattr(tr, "source", "")))
        res[spec] = dict(rows=rows, ms_per_frame=1000 * t_run / max(1, len(rows)))
    return res


def type_of(v):
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


def summarize(res):
    lines = []
    head = "| 추적기 | " + " | ".join(f"손바닥 {a:.0%}~{b:.0%}" for a, b in BINS) + " | 전체 | 작업 지점 오차 | 손 크기 비 | ms/프레임 |"
    lines.append(head)
    lines.append("|" + "---|" * (len(BINS) + 6))
    for spec, r in res.items():
        rows = r["rows"]
        cells = []
        for a, b in BINS:
            sub = [x for x in rows if a <= x["frac"] < b]
            good = [x for x in sub if x["found"] and x["work"] < 0.35]
            cells.append(f"{len(good) / max(1, len(sub)):.0%}" if sub else "-")
        good_all = [x for x in rows if x["found"] and x["work"] < 0.35]
        found = [x for x in rows if x["found"]]
        we = np.nanmedian([x["work"] for x in found]) if found else float("nan")
        sr = np.nanmedian([x["size_ratio"] for x in found]) if found else float("nan")
        lines.append(f"| {spec} | " + " | ".join(cells) +
                     f" | {len(good_all) / max(1, len(rows)):.0%} | {we:.3f} | {sr:.2f} | {r['ms_per_frame']:.1f} |")
    if any(not x.get("gt_any", True) for r in res.values() for x in r["rows"]):
        lines.append("")
        lines.append("| 추적기 | 손이 화면에 없는데 '있음' (오검출, 사진 속 다른 손은 제외) | 손이 보이는 프레임에서 찾음 |")
        lines.append("|---|---|---|")
        for spec, r in res.items():
            absent = [x for x in r["rows"] if not x["gt_any"]]
            present = [x for x in r["rows"] if x["gt_any"]]
            fp = sum(x["found"] and not x.get("other", False) for x in absent) / max(1, len(absent))
            tp = sum(x["found"] and x["work"] < 0.35 for x in present) / max(1, len(present))
            lines.append(f"| {spec} | {fp:.0%} ({len(absent)}프레임 중) | {tp:.0%} |")
    lines.append("")
    lines.append("칸 값 = 손을 찾고 작업 지점 오차가 손바닥 길이의 35% 미만인 프레임 비율.")
    lines.append("작업 지점 오차, 손 크기 비(추정/정답)는 찾은 프레임의 중앙값.")
    return "\n".join(lines)


def save_video(seq, res, spec, path):
    rows = [x for x in res[spec]["rows"] if x["seq"] == 0]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, H))
    for (img, gt, frac), r in zip(seq, rows):
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.putText(bgr, f"{spec} palm {frac:.0%} {'OK' if r['found'] else 'LOST'} {r['source']}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if r["found"] else (0, 0, 255), 2)
        vw.write(bgr)
    vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", default=[])
    ap.add_argument("--hagrid", default="", help="data/hagrid: 검증용 사람(학습에 안 쓴 사람) 사진과 라벨 사용")
    ap.add_argument("--n", type=int, default=40, help="--hagrid에서 쓸 사진 수")
    ap.add_argument("--trackers", nargs="+", default=["mediapipe", "roi"])
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--out", default="out")
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--exit", action="store_true", help="중간에 손이 화면 밖으로 완전히 나갔다 돌아오는 장면")
    a = ap.parse_args()

    seqs, used = [], []
    rng = np.random.default_rng(0)
    if a.hagrid:
        import kp6_data as D
        _, va = D.split_by_user(D.load_items(a.hagrid))
        va = sorted(va, key=lambda it: it["id"])[: a.n]
        for it in va:
            rgb = cv2.cvtColor(cv2.imread(it["path"]), cv2.COLOR_BGR2RGB)
            ref = D.lm_px(it, rgb.shape[1], rgb.shape[0])
            b = D.boxes_px(it, rgb.shape[1], rgb.shape[0])
            main = np.array([*ref.min(0), *ref.max(0)])
            # 라벨 손과 겹치는 상자(같은 손)는 빼고 나머지를 다른 손으로
            others = [bb for bb in b if not (bb[0] < main[2] and bb[2] > main[0] and bb[1] < main[3] and bb[3] > main[1])]
            seqs.append(make_sequence(rgb, ref, a.frames, rng, exit=a.exit, others=others))
            used.append(it["path"])
    files = sorted({f for pat in a.images for f in glob.glob(pat)})
    if a.max_images:
        files = files[:a.max_images]
    det = _mp_landmarker("models/hand_landmarker.task", False, 2, 0.3, 0.3, 0.3) if files else None
    for f in files:
        bgr = cv2.imread(f)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ref = reference_landmarks(rgb, det)
        if ref is None:
            continue
        seqs.append(make_sequence(rgb, ref, a.frames, rng))
        used.append(f)
    print(f"images {len(files)}, with reference hand {len(used)}, frames {len(seqs) * a.frames}")
    if not seqs:
        return
    res = evaluate(a.trackers, seqs)
    table = summarize(res)
    print(table)
    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    (out / "summary.md").write_text(f"images: {len(used)}\n\n" + table + "\n", encoding="utf-8")
    json.dump({k: v["rows"] for k, v in res.items()}, open(out / "rows.json", "w"))
    for spec in a.trackers:
        save_video(seqs[0], res, spec, out / f"seq0_{spec.replace(':', '_').replace('=', '').replace(',', '_')}.mp4")


if __name__ == "__main__":
    main()
