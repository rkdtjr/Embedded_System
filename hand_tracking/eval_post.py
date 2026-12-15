"""출력 다듬기(postproc) 설정 비교. 추적은 한 번만 돌리고 다듬기만 바꿔 본다.

    .venv\\Scripts\\python.exe eval_post.py clips\\approach_up_01.mp4 --rotate 180 --fallback models/kp6v4.onnx
"""
import argparse
import itertools

import cv2
import numpy as np

from hand_tracker import make_tracker
from postproc import PostProcessor
from test_clip import read_clip


def track(frames, kw):
    tr = make_tracker("roi", **kw)
    out = []
    for i, bgr in enumerate(frames):
        out.append(tr.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), i * 33))
    return out


def metrics(seq, raw):
    n = len(seq)
    found = [bool(h) for h in seq]
    breaks = sum(1 for i in range(1, n) if found[i - 1] and not found[i])
    tip = [np.array(h[0]["points"][8][:2]) if h else None for h in seq]
    jit = [np.linalg.norm(tip[i] - 2 * tip[i - 1] + tip[i - 2]) for i in range(2, n)
           if all(t is not None for t in tip[i - 2:i + 1])]
    # 늦음: 실제(필터 전)와의 거리, 손이 움직일 때(직전 대비 5px 넘게)만
    lag = []
    for i in range(1, n):
        if seq[i] and raw[i] and raw[i - 1] and not seq[i][0].get("hold"):
            r1, r0 = np.array(raw[i][0]["points"][8][:2]), np.array(raw[i - 1][0]["points"][8][:2])
            if np.linalg.norm(r1 - r0) > 5:
                lag.append(np.linalg.norm(np.array(seq[i][0]["points"][8][:2]) - r1))
    return np.mean(found), breaks, np.median(jit) if jit else np.nan, np.median(lag) if lag else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--rotate", type=int, default=0)
    ap.add_argument("--fallback", default="")
    a = ap.parse_args()
    kw = dict(presence_min=0.3)
    if a.fallback:
        kw.update(fallback="kp6:" + a.fallback, fallback_presence=0.3)
    for clip in a.clips:
        frames = read_clip(clip, a.rotate)
        raw = track(frames, kw)
        print(f"{clip}: {len(frames)} frames")
        f, b, j, l = metrics(raw, raw)
        print(f"  {'필터 없음':28s} found {f:5.1%}  끊김 {b:3d}  떨림 {j:5.1f}px  늦음 {l:5.1f}px")
        for mc, beta, hold in itertools.product((0.5, 1.0, 1.5, 3.0), (0.005, 0.02, 0.06), (0, 5)):
            pp = PostProcessor(min_cutoff=mc, beta=beta, hold_frames=hold, gate=0.45)
            seq = [pp(h, i / 30) for i, h in enumerate(raw)]
            f, b, j, l = metrics(seq, raw)
            print(f"  cut {mc:3.1f} beta {beta:5.3f} hold {hold}      found {f:5.1%}  끊김 {b:3d}  떨림 {j:5.1f}px  늦음 {l:5.1f}px  거름 {pp.stats['gated']}")


if __name__ == "__main__":
    main()
