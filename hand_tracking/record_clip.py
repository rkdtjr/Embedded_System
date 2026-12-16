"""스탠드 카메라 영상 녹화 (평가/학습용 실제 데이터). Raspberry Pi에서:

    python record_clip.py --seconds 120 --out clips/desk_01.mp4
    python record_clip.py --source 0 --seconds 60          # PC 웹캠

찍을 것: 평소 작업처럼 손을 움직이면서 가끔 카메라에 가까이(손목이 화면 밖으로 잘리게),
손을 화면 밖으로 뺐다가 다시 넣기, 핀치, 가리키기. 조명과 배경을 바꿔 여러 개.
매 프레임 촬영 시각을 같은 이름의 .csv로 남긴다.
"""
import argparse
import csv
import pathlib
import time

import cv2

from run_camera import open_source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="picam")
    ap.add_argument("--size", default=None, help="기본: Pi 카메라 640x360(전체 화각), 그 외 640x480")
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    w, h = map(int, (a.size or ("640x360" if a.source == "picam" else "640x480")).split("x"))
    out = pathlib.Path(a.out or time.strftime("clips/clip_%Y%m%d_%H%M%S.mp4"))
    out.parent.mkdir(parents=True, exist_ok=True)
    read, close = open_source(a.source, w, h)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
    t_end = time.monotonic() + a.seconds
    n = 0
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "t_cap"])
        try:
            while time.monotonic() < t_end:
                t, rgb = read()
                if rgb is None:
                    break
                vw.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                wr.writerow([n, f"{t:.4f}"])
                n += 1
        finally:
            vw.release()
            close()
    print(f"saved {out} ({n} frames)")


if __name__ == "__main__":
    main()
