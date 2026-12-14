"""Single-hand capture, manual review and export for the desk and webcam cameras."""
import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from shadowless_ai.camera import OpenCVCameraSource, PiCamera2Source

PROMPTS = {
    "mixed": "검지부터 새끼까지 서로 다르게 굽히고 좌우 조합 바꾸기",
    "cross": "두 손가락을 교차하고 손을 돌려 겹침 바꾸기",
    "opposition": "엄지를 각 손가락 끝과 중간에 번갈아 대기",
    "curl": "손가락을 차례대로 말고 펴면서 반쯤 굽힌 상태 만들기",
    "tilt": "손가락을 구부린 채 손날과 손등, 손바닥 방향으로 돌리기",
    "tool": "펜을 잡고 쓰거나 작은 물건을 집고 돌리고 놓기",
    "edge": "복잡한 자세를 유지하며 카메라 가까이와 화면 가장자리로 이동",
    "control": "편 손, 주먹 등 기본 자세를 번갈아 보이기",
}
SPLITS = ("train", "val", "test")
CAMERAS = ("picam", "webcam")
FINGERS = ("thumb", "index", "middle", "ring", "little")
EDGES = [(i - 1 if (i - 1) % 4 else 0, i) for i in range(1, 21)]


def file_hash(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def check_name(name):
    if not re.fullmatch(r"[a-zA-Z0-9-]+", name):
        raise ValueError("Use letters, numbers and hyphens for session IDs")


def capture(args):
    check_name(args.session)
    dest = args.root / args.session
    if dest.exists():
        raise FileExistsError(dest)
    if args.video:
        if not args.pose:
            raise ValueError("Video requires --pose for a single activity")
        source = OpenCVCameraSource(args.video, loop_video=False)
    elif args.camera == "picam":
        source = PiCamera2Source(width=args.width, height=args.height, swap_rb=args.swap_rb)
    else:
        source = OpenCVCameraSource(args.index, width=args.width, height=args.height)
    try:
        dest.mkdir(parents=True)
        meta = {"camera": args.camera, "split": args.split,
                "video_hash": file_hash(args.video) if args.video else None}
        (dest / "session.json").write_text(json.dumps(meta))
        saved = 0
        for pose in ([args.pose] if args.pose else PROMPTS):
            print(f"[{pose}] {PROMPTS[pose]}", flush=True)
            next_at = time.monotonic() + args.delay
            last_ok = time.monotonic()
            frame = count = 0
            while count < args.count:
                ok, rgb = source.read()
                now = time.monotonic()
                if not ok:
                    if args.video:
                        break
                    if now - last_ok > 5:
                        raise RuntimeError("Camera stopped delivering frames")
                    time.sleep(.02)
                    continue
                last_ok = now
                if args.preview:
                    preview = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    cv2.putText(preview, f"{pose} {count}/{args.count}   Q: stop", (10, 25),
                                0, .65, (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.imshow("Capture", preview)
                    if cv2.waitKey(1) & 255 in (27, ord("q")):
                        return
                if args.video:
                    frame += 1
                    if (frame - 1) % args.stride:
                        continue
                elif now < next_at:
                    time.sleep(.015)
                    continue
                path = dest / f"{pose}_{count:04d}.jpg"
                if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError(path)
                saved += 1
                count += 1
                next_at = now + args.interval
        if not saved:
            raise RuntimeError("No frames captured")
        print(f"{saved} frames in {dest}")
    finally:
        source.close()
        if args.preview:
            cv2.destroyAllWindows()


def label_line(points, width, height):
    """Convert reviewed pixel coordinates to YOLO. Never regress unknown coordinates."""
    p = np.array(points, dtype=float, copy=True)
    if p.shape != (21, 3) or not np.isfinite(p).all() or not np.isin(p[:, 2], [0, 1, 2]).all():
        raise ValueError("Invalid keypoints")
    known = p[:, 2] > 0
    if known.sum() < 6 or not (p[:, 2] == 2).any():
        raise ValueError("Need 6 known points and at least one visible point")
    p[~known] = 0
    xy = p[known, :2]
    size = np.array([width, height])
    if (xy < 0).any() or (xy >= size).any():
        raise ValueError("Mark off-screen points unknown")
    pad = np.maximum(4., .12 * np.ptp(xy, axis=0))
    lo = np.maximum(0, xy.min(0) - pad) / size
    hi = np.minimum(size, xy.max(0) + pad) / size
    p[:, :2] /= size
    return "0 " + " ".join(f"{v:.7f}" for v in np.r_[(hi + lo) / 2, hi - lo, p.ravel()]) + "\n"


def edit(bgr, points, title):
    h, w = bgr.shape[:2]
    scale = min(1100 / w, 680 / h)
    base = cv2.resize(bgr, (round(w * scale), round(h * scale)))
    selected = 0
    notice = ""
    window = "Real hand review"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    def mouse(event, x, y, flags, param):
        nonlocal selected
        if x >= base.shape[1] or y >= base.shape[0]:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            points[selected] = min(w-1, x/scale), min(h-1, y/scale), 2
            selected = (selected + 1) % 21
        elif event == cv2.EVENT_RBUTTONDOWN and np.any(points[:, 2]):
            dist = np.linalg.norm(points[:, :2] * scale - [x, y], axis=1)
            selected = int(np.argmin(np.where(points[:, 2], dist, np.inf)))

    cv2.setMouseCallback(window, mouse)
    while True:
        canvas = cv2.copyMakeBorder(base, 0, 95, 0, max(0, 875 - base.shape[1]), cv2.BORDER_CONSTANT)
        xy = np.round(points[:, :2] * scale).astype(int)
        for i, j in EDGES:
            if points[i, 2] and points[j, 2]:
                cv2.line(canvas, xy[i], xy[j], (80, 220, 80), 2)
        for i, (_, _, flag) in enumerate(points):
            if flag:
                color = (0, 180, 255) if flag == 1 else (255, 220, 60)
                cv2.circle(canvas, xy[i], 4, color, -1)
                cv2.putText(canvas, str(i), xy[i]+[4,-4], 0, .43, color, 1, cv2.LINE_AA)
        if points[selected, 2]:
            cv2.circle(canvas, xy[selected], 9, (50, 50, 255), 2)
        finger = FINGERS[(selected-1)//4] if selected else "wrist"
        lines = [f"{title}  |  {selected} {finger}  |  {notice}",
                 "Left: place + advance   Right: select nearest   A/D: select   X: unknown   O: toggle occlusion",
                 "Enter: accept    S: reject    R: clear    Q: quit and resume later"]
        for i, line in enumerate(lines):
            cv2.putText(canvas, line, (10, base.shape[0]+24+28*i), 0, .52, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.imshow(window, canvas)
        k = cv2.waitKey(30) & 255
        if k in (27, ord('q')) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            return None
        if k == ord('s'):
            return ""
        if k == ord('r'):
            points[:] = 0
            selected = 0
        if k == ord('x'):
            points[selected] = 0
            selected = (selected+1) % 21
        if k == ord('o') and points[selected, 2]:
            points[selected, 2] = 3 - points[selected, 2]
        if k in (ord('a'), ord('d')):
            selected = (selected + (1 if k == ord('d') else -1)) % 21
        if k in (10, 13):
            try:
                return label_line(points, w, h)
            except ValueError as e:
                notice = str(e)


def review(args):
    check_name(args.session)
    dest = args.root / args.session
    meta = json.loads((dest / "session.json").read_text())
    teacher = None
    if meta["split"] == "train" and not args.manual:
        from shadowless_ai.backends.mediapipe_backend import MediaPipeHandBackend
        teacher = MediaPipeHandBackend(args.teacher, pad_ratios=(0., .3))
    try:
        for path in sorted(dest.glob("*.jpg")):
            label = path.with_suffix(".txt")
            if label.exists():
                continue
            bgr = cv2.imread(str(path))
            points = np.zeros((21, 3))
            if teacher:
                hands = teacher.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                if hands:
                    xy = hands[0].landmarks_px
                    valid = ((xy >= 0) & (xy < bgr.shape[1::-1])).all(axis=1)
                    points[valid, :2] = xy[valid]
                    points[valid, 2] = 2
            line = edit(bgr, points, path.stem)
            if line is None:
                return
            label.write_text(line)
    finally:
        if teacher:
            teacher.close()
        cv2.destroyAllWindows()


def export(root, out):
    videos, images, rows = {}, set(), []
    for manifest in sorted(root.glob("*/session.json")):
        session = manifest.parent.name
        check_name(session)
        meta = json.loads(manifest.read_text())
        camera, split = meta["camera"], meta["split"]
        if camera not in CAMERAS or split not in SPLITS:
            raise ValueError(manifest)
        video = meta.get("video_hash")
        if video and videos.setdefault(video, split) != split:
            raise ValueError(f"Video reused across splits: {session}")
        for path in sorted(manifest.parent.glob("*.jpg")):
            label = path.with_suffix(".txt")
            if not label.exists() or not label.read_text().strip():
                continue
            digest = file_hash(path)
            if digest in images:
                raise ValueError(f"Repeated approved frame: {path}")
            images.add(digest)
            pose, index = path.stem.rsplit("_", 1)
            if pose not in PROMPTS or not index.isdigit():
                raise ValueError(path)
            rows.append((split, f"{camera}__{pose}__{session}_{index}", path, label))
    if not rows:
        raise ValueError("No reviewed frames")
    out.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        for folder in ("images", "labels"):
            (out / folder / split).mkdir(parents=True)
        print(split, sum(row[0] == split for row in rows))
    for split, name, path, label in rows:
        shutil.copyfile(path, out / "images" / split / (name + ".jpg"))
        shutil.copyfile(label, out / "labels" / split / (name + ".txt"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/real_sessions"))
    subs = p.add_subparsers(dest="command", required=True)
    c = subs.add_parser("capture")
    c.add_argument("session")
    c.add_argument("--camera", choices=CAMERAS, required=True)
    c.add_argument("--split", choices=SPLITS, required=True)
    c.add_argument("--pose", choices=PROMPTS)
    c.add_argument("--video", type=Path)
    c.add_argument("--index", type=int, default=0)
    c.add_argument("--width", type=int, default=640)
    c.add_argument("--height", type=int, default=480)
    c.add_argument("--swap-rb", action="store_true")
    c.add_argument("--preview", action="store_true")
    c.add_argument("--count", type=int, default=8, help="Samples per activity")
    c.add_argument("--interval", type=float, default=1.0)
    c.add_argument("--delay", type=float, default=3.)
    c.add_argument("--stride", type=int, default=15, help="Video frame step")
    r = subs.add_parser("review")
    r.add_argument("session")
    r.add_argument("--manual", action="store_true")
    r.add_argument("--teacher", type=Path, default=Path("data/models/hand_landmarker.task"))
    e = subs.add_parser("export")
    e.add_argument("--out", type=Path, default=Path("data/real_pose"))
    args = p.parse_args()
    if args.command == "capture":
        if min(args.width, args.height, args.stride, args.count, args.interval) <= 0 or args.delay < 0:
            p.error("Invalid capture settings")
        capture(args)
    elif args.command == "review":
        review(args)
    else:
        export(args.root, args.out)


if __name__ == "__main__":
    main()
