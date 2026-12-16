"""테스트 영상 8개를 안내 화면을 보며 차례로 녹화.

    .venv\\Scripts\\python.exe record_set.py --source 0

화면 위 안내를 따라 하면 됨. 각 영상 전에 3초 준비.
  스페이스: 이번 영상 건너뛰기    r: 이번 영상 다시 찍기    q: 그만
영상은 clips\\<이름>.mp4 (+ 프레임 시각 .csv). 화면은 거울처럼 보이지만 저장은 원본 그대로.
"""
import argparse
import csv
import pathlib
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from run_camera import open_source

SHOTS = [
    ("approach_up_01", "손가락이 화면 위쪽을 향하게. 멀리서 카메라 바로 앞까지 천천히 왔다가 돌아가기 (2~3번)"),
    ("approach_side_01", "손가락이 옆을 향하게. 멀리서 카메라 바로 앞까지 천천히 왔다가 돌아가기 (2~3번)"),
    ("approach_pinch_01", "엄지-검지로 집는 동작을 하면서 가까이 왔다가 돌아가기 (2~3번)"),
    ("exit_01", "손을 화면 밖으로 완전히 뺐다가 다시 넣기 (왼쪽, 오른쪽, 아래로 번갈아)"),
    ("exit_02", "손을 가까이 댄 채로 화면 밖으로 뺐다가 다시 넣기"),
    ("work_01", "평소처럼: 쓰는 척, 가리키기, 집기 (손이 거의 다 보이는 거리)"),
    ("work_02", "평소처럼 + 손 방향을 이리저리 바꾸기"),
    ("empty_01", "손 없이: 책상, 물건, 소매나 팔만 보이게"),
]

FONT = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 20) if pathlib.Path("C:/Windows/Fonts/malgunbd.ttf").exists() else None


def overlay(bgr, lines, color=(255, 255, 0)):
    if FONT is None:
        for i, t in enumerate(lines):
            cv2.putText(bgr, t.encode("ascii", "ignore").decode(), (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color[::-1], 2)
        return bgr
    im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    y = 8
    for t in lines:
        # 긴 줄은 나눠서
        while t:
            cut = len(t)
            while d.textlength(t[:cut], font=FONT) > bgr.shape[1] - 20 and cut > 1:
                cut -= 1
            seg, t = t[:cut], t[cut:]
            d.text((10, y), seg, font=FONT, fill=color, stroke_width=2, stroke_fill=(0, 0, 0))
            y += 28
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--size", default=None, help="기본: Pi 카메라 640x360(전체 화각), 그 외 640x480")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--out", default="clips")
    a = ap.parse_args()
    w, h = map(int, (a.size or ("640x360" if a.source == "picam" else "640x480")).split("x"))
    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    read, close = open_source(a.source, w, h)
    win = "record"
    i = 0
    try:
        while i < len(SHOTS):
            name, how = SHOTS[i]
            # 준비 3초
            t_end = time.monotonic() + 3.0
            skip = redo = quit_ = False
            while time.monotonic() < t_end:
                _, rgb = read()
                if rgb is None:
                    return
                show = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)[:, ::-1].copy()
                left = t_end - time.monotonic()
                show = overlay(show, [f"[{i + 1}/{len(SHOTS)}] {name}", how, f"준비 {left:.0f}초 ... (스페이스 건너뛰기, q 그만)"])
                cv2.imshow(win, show)
                k = cv2.waitKey(1) & 0xFF
                if k == ord(" "):
                    skip = True
                    break
                if k == ord("q"):
                    quit_ = True
                    break
            if quit_:
                break
            if skip:
                i += 1
                continue
            path = out / f"{name}.mp4"
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
            n = 0
            with open(path.with_suffix(".csv"), "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["frame", "t_cap"])
                t_end = time.monotonic() + a.seconds
                while time.monotonic() < t_end:
                    t, rgb = read()
                    if rgb is None:
                        break
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    vw.write(bgr)
                    wr.writerow([n, f"{t:.4f}"])
                    n += 1
                    show = bgr[:, ::-1].copy()
                    cv2.circle(show, (w - 20, 20), 8, (0, 0, 255), -1)
                    show = overlay(show, [f"● 녹화 중 [{i + 1}/{len(SHOTS)}] {name}  {t_end - time.monotonic():.0f}초", how,
                                          "r 다시 찍기, q 그만"], color=(255, 80, 80))
                    cv2.imshow(win, show)
                    k = cv2.waitKey(1) & 0xFF
                    if k == ord("r"):
                        redo = True
                        break
                    if k == ord("q"):
                        quit_ = True
                        break
            vw.release()
            print(f"saved {path} ({n} frames)", flush=True)
            if quit_:
                break
            if not redo:
                i += 1
        # 끝 화면
        t_end = time.monotonic() + 2.5
        while time.monotonic() < t_end:
            _, rgb = read()
            if rgb is None:
                break
            show = overlay(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)[:, ::-1].copy(), ["끝! 수고하셨습니다."])
            cv2.imshow(win, show)
            cv2.waitKey(1)
    finally:
        close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
