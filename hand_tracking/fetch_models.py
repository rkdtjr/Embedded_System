"""팀 릴리즈(webcam-hand-tracking-v1.0)의 손 모델을 받아 models/release/ 아래에 푼다.

    python fetch_models.py

받는 것: webcam-hand-tracking.zip (약 38MB)
  runs/simcc_pose/cropfix_1215/best_256_ncnn_model/   YOLO11n-pose 256 검출기 (NCNN)
  runs/simcc_pose/fpn_1216/crop/best.onnx              FPN SimCC 192 관절 모델 (ONNX)
SHA256SUMS로 확인한 뒤에만 푼다.
"""
import hashlib
import pathlib
import urllib.request
import zipfile

BASE = "https://github.com/rkdtjr/Embedded_System/releases/download/webcam-hand-tracking-v1.0/"
OUT = pathlib.Path(__file__).resolve().parent / "models" / "release"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sums = urllib.request.urlopen(BASE + "SHA256SUMS", timeout=60).read().decode()
    want = {line.split()[1].lstrip("*"): line.split()[0] for line in sums.splitlines() if line.strip()}
    zpath = OUT / "webcam-hand-tracking.zip"
    if not zpath.exists() or hashlib.sha256(zpath.read_bytes()).hexdigest() != want["webcam-hand-tracking.zip"]:
        print("받는 중:", BASE + "webcam-hand-tracking.zip")
        urllib.request.urlretrieve(BASE + "webcam-hand-tracking.zip", zpath)
    got = hashlib.sha256(zpath.read_bytes()).hexdigest()
    if got != want["webcam-hand-tracking.zip"]:
        zpath.unlink()
        raise SystemExit(f"체크섬이 다름: {got}")
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if name.startswith("/") or ".." in pathlib.PurePosixPath(name).parts:
                raise SystemExit(f"이상한 경로: {name}")
        z.extractall(OUT)
    zpath.unlink()
    print("완료:", OUT)


if __name__ == "__main__":
    main()
