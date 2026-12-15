"""녹화한 영상으로 추적기 비교 (실제처럼 프레임을 이어서 추적).

    .venv\\Scripts\\python.exe test_clip.py clips\\approach_up_01.mp4 --kp6 models/kp6v2.onnx models/kp6v3a.onnx

출력 (clips_eval\\<영상 이름>\\):
  timeline.png : 추적기마다 프레임별 찾음(초록)/놓침(빨강)/다시 찾는 중(노랑)
  sheet.jpg    : 고른 프레임들을 추적기별로 나란히
  summary.txt  : 찾은 비율, 끊긴 횟수, 점 떨림
"""
import argparse
import pathlib

import cv2
import numpy as np

from hand_tracker import make_tracker
from run_camera import draw


def read_clip(path, rotate=0):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if rotate == 180:
            bgr = cv2.rotate(bgr, cv2.ROTATE_180)
        frames.append(bgr)
    cap.release()
    return frames


def run(kind, kw, frames):
    tr = make_tracker(kind, **kw)
    out = []
    for i, bgr in enumerate(frames):
        hands = tr.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), i * 33)
        pts = np.array([q[:2] for q in hands[0]["points"]]) if hands else None
        out.append((pts, getattr(tr, "source", "")))
    if hasattr(tr, "close"):
        tr.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--kp6", nargs="*", default=["models/kp6v2.onnx"])
    ap.add_argument("--presence", type=float, default=0.3)
    ap.add_argument("--fallback", default="", help="kp6 onnx: roi + 이 모델이 놓친 프레임만 넘겨받는 추적기도 비교")
    ap.add_argument("--rows", type=int, default=12)
    ap.add_argument("--out", default="clips_eval")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 180],
                    help="180: 영상을 뒤집어 스탠드 카메라 방향(손목이 영상 아래)으로 맞춤")
    a = ap.parse_args()
    specs = [("mediapipe", "mediapipe", {}), ("roi_old", "roi", dict(presence_min=0.3, local=False)),
             ("roi", "roi", dict(presence_min=0.3))]
    for k in a.kp6:
        specs.append((pathlib.Path(k).stem, "roi", dict(presence_min=a.presence, landmark="kp6:" + k)))
    if a.fallback:
        specs.append(("roi+" + pathlib.Path(a.fallback).stem, "roi",
                      dict(presence_min=0.3, fallback="kp6:" + a.fallback, fallback_presence=0.3)))
    for clip in a.clips:
        clip = pathlib.Path(clip)
        frames = read_clip(clip, a.rotate)
        od = pathlib.Path(a.out) / (clip.stem + ("_rot180" if a.rotate else ""))
        od.mkdir(parents=True, exist_ok=True)
        res = {name: run(kind, kw, frames) for name, kind, kw in specs}
        n = len(frames)
        lines = [f"{clip.name}{' (180도 회전)' if a.rotate else ''}: {n} frames"]
        # 타임라인
        bar_h, lab_w = 22, 110
        tl = np.full((bar_h * len(specs) + 4, lab_w + n, 3), 255, np.uint8)
        for r, (name, _, _) in enumerate(specs):
            found = [p is not None for p, _ in res[name]]
            breaks = sum(1 for i in range(1, n) if found[i - 1] and not found[i])
            # 떨림: 찾은 연속 프레임에서 검지 끝 2차 차분 크기 (px)
            jit = []
            for i in range(2, n):
                ps = [res[name][j][0] for j in (i - 2, i - 1, i)]
                if all(p is not None for p in ps):
                    jit.append(np.linalg.norm(ps[2][8] - 2 * ps[1][8] + ps[0][8]))
            lines.append(f"  {name:12s} found {np.mean(found):5.1%}  끊김 {breaks:3d}회  검지끝 떨림 {np.median(jit) if jit else float('nan'):5.1f}px")
            cv2.putText(tl, name, (4, r * bar_h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
            for i, (p, src) in enumerate(res[name]):
                col = ((40, 200, 230) if src == "fallback" else (60, 180, 60)) if p is not None else (60, 60, 220)
                tl[r * bar_h + 2: r * bar_h + bar_h - 2, lab_w + i] = col
        cv2.imwrite(str(od / "timeline.png"), tl)
        # 정확도 대신: MediaPipe가 손 전체를 화면 안에서 찾은 프레임을 기준으로 작업 지점 차이 (손바닥 크기 대비)
        h, w = frames[0].shape[:2]
        ref = [p if p is not None and np.all((p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)) else None
               for p, _ in res["mediapipe"]]
        def wp(q):
            return (q[4] + q[8]) / 2
        def palm(q):
            return max(np.linalg.norm(q[9] - q[0]), np.linalg.norm(q[5] - q[0]), 1.4 * np.linalg.norm(q[17] - q[5]))
        lines.append(f"  MediaPipe가 손 전체를 찾은 {sum(r is not None for r in ref)}프레임 기준 작업 지점 차이 (손바닥 대비, 중앙값 / 0.35 넘는 비율):")
        for name, _, _ in specs[1:]:
            e = [np.linalg.norm(wp(res[name][i][0]) - wp(r)) / palm(r) for i, r in enumerate(ref)
                 if r is not None and res[name][i][0] is not None]
            if e:
                lines.append(f"    {name:12s} {np.median(e):.3f} / {np.mean(np.array(e) > 0.35):.0%}  (같이 찾은 {len(e)}프레임)")
        # 프레임 표
        idx = np.linspace(0, n - 1, a.rows).astype(int)
        rows = []
        for i in idx:
            tiles = []
            for name, _, _ in specs:
                p, src = res[name][i]
                hands = [dict(points=[(x, y, 0) for x, y in p])] if p is not None else []
                t = draw(frames[i].copy(), hands, f"{name} {'HAND' if p is not None else '-'}")
                cv2.putText(t, f"#{i}", (560, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                tiles.append(cv2.resize(t, (256, 192)))
            rows.append(np.hstack(tiles))
        cv2.imwrite(str(od / "sheet.jpg"), np.vstack(rows))
        (od / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
