"""6점 모델 학습/평가 데이터: HaGRID 사진 -> 우리 카메라 프레임 -> 추적기가 잘라 줄 영역.

실제 동작과 같은 순서로 만든다.
  1. 카메라 프레임(640x480): 손가락이 위, 손목이 아래(영상 아래 = 바깥쪽 = 사용자 쪽).
     작업 지점이 화면 가운데 근처. 손바닥 길이가 화면 높이의 frac 배.
  2. 추적기 영역(roi_from_landmarks와 같은 계산 + 흔들림)으로 CROP x CROP 잘라냄.
     카메라 프레임 밖은 0(검정) -> 손목이 화면 밖이면 검게 잘린 손이 들어간다.
  3. 정답: 잘리기 전 6점(손목 0, 엄지 끝 4, 검지 뿌리 5, 검지 끝 8, 중지 뿌리 9, 새끼 뿌리 17).
     좌표는 잘라낸 영역 기준 0~1 (밖이면 범위를 넘음).
  4. 손 있음 정답: 손(21점 볼록 껍질)의 25% 이상이 카메라 프레임 안이면 1. 손 없는 곳을 자른 음성 샘플은 0.
"""
import json
import math
import pathlib

import cv2
import numpy as np

from hand_tracker import roi_from_kp6, roi_from_landmarks

ROI_MODE = "kp6"          # 학습 영역 계산: "kp6"(6점, 추적 때와 같음) 또는 "landmarks21"(MediaPipe 방식)

KP6 = [0, 4, 5, 8, 9, 17]
CAM_W, CAM_H = 640, 480
CROP = 192


def hand_size(p):
    """C 제어기와 같은 손바닥 크기: 손목-중지 뿌리, 손목-검지 뿌리, 검지-새끼 뿌리 x 1.4 중 최댓값"""
    return max(np.linalg.norm(p[9] - p[0]), np.linalg.norm(p[5] - p[0]), 1.4 * np.linalg.norm(p[17] - p[5]))


def flatness(p):
    """손이 카메라를 향해 누운 정도. 손바닥이 화면과 나란하면 약 1.2, 손가락이 카메라를 가리키면 0.5 아래."""
    return np.linalg.norm(p[9] - p[0]) / max(1.4 * np.linalg.norm(p[17] - p[5]), 1e-9)


def load_items(root="data/hagrid", min_flat=0.85):
    """min_flat: 손이 카메라 쪽으로 심하게 누운 사진 제외 (우리 카메라는 위에서 손등/손바닥을 봄)"""
    root = pathlib.Path(root)
    lab = json.loads((root / "labels.json").read_text())
    cache_p = root / "sizes.json"
    sizes = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    items = []
    for iid, e in lab.items():
        p = root / "images" / e["cls"] / f"{iid}.jpg"
        if not p.exists():
            continue
        if iid not in sizes:
            sizes[iid] = image_size(str(p))
        w, h = sizes[iid]
        lm = np.array(e["lm"], np.float64)
        if flatness(lm * [w, h]) < min_flat:
            continue
        items.append(dict(id=iid, path=str(p), lm=lm, cls=e["cls"], user=str(e.get("user_id") or iid), wh=(w, h),
                          boxes=np.array(e.get("boxes") or [e.get("bbox", [0, 0, 0, 0])], np.float64).reshape(-1, 4)))
    cache_p.write_text(json.dumps(sizes))
    return items


def split_by_user(items, val_frac=0.15, seed=0):
    users = sorted({it["user"] for it in items})
    rng = np.random.default_rng(seed)
    rng.shuffle(users)
    val_users = set(users[: max(1, int(len(users) * val_frac))])
    return [it for it in items if it["user"] not in val_users], [it for it in items if it["user"] in val_users]


def work_point(p, ahead=0.15):
    palm = np.linalg.norm(p[9] - p[0])
    d = p[8] - p[5]
    d = d / (np.linalg.norm(d) + 1e-9)
    return (p[4] + p[8]) / 2 + ahead * palm * d


def camera_frame(img, lm_px, rng, frac=None, frac_range=(0.2, 1.4), rot_sd=20.0, flip=None, rot_wide=0.0):
    """rot_wide: 이 확률로 손 방향을 -120~120도에서 고르게 뽑음 (손가락이 옆/아래를 향하는 경우)"""
    """원본 -> 카메라 프레임. 반환: frame, lm_cam(21x2), frac"""
    if flip is None:
        flip = rng.random() < 0.5
    if flip:
        img = img[:, ::-1]
        lm_px = lm_px.copy()
        lm_px[:, 0] = img.shape[1] - 1 - lm_px[:, 0]
    if frac is None:
        frac = rng.uniform(*frac_range)
    up = lm_px[9] - lm_px[0]
    d_ang = rng.uniform(-120, 120) if rng.random() < rot_wide else rng.normal(0, rot_sd)
    ang = math.degrees(math.atan2(up[1], up[0])) + 90.0 + d_ang
    palm = hand_size(lm_px)
    scale = frac * CAM_H / palm
    wp = work_point(lm_px)
    target = np.array([CAM_W / 2 + rng.normal(0, 50), CAM_H / 2 + rng.normal(0, 40)])
    M = cv2.getRotationMatrix2D((float(wp[0]), float(wp[1])), ang, scale)
    M[:, 2] += target - wp
    frame = cv2.warpAffine(np.ascontiguousarray(img), M, (CAM_W, CAM_H), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
    lm_cam = lm_px @ M[:, :2].T + M[:, 2]
    return frame, lm_cam, frac


def crop_matrix(roi, size=CROP):
    k = roi.size / size
    c, s = math.cos(roi.rot), math.sin(roi.rot)
    h = size / 2
    return np.array([[k * c, -k * s, roi.cx - k * (c * h - s * h)],
                     [k * s, k * c, roi.cy - k * (s * h + c * h)]], np.float64)   # 잘라낸 그림 -> 프레임


def crop_roi(frame, roi, size=CROP):
    M = crop_matrix(roi, size)
    crop = cv2.warpAffine(frame, M.astype(np.float32), (size, size),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return crop, M


def to_crop(pts, M):
    A = np.vstack([M, [0, 0, 1]])
    inv = np.linalg.inv(A)[:2]
    return pts @ inv[:, :2].T + inv[:, 2]


def hand_in_frame_ratio(lm_cam, rect=(0, 0, CAM_W, CAM_H)):
    """손(21점 볼록 껍질) 중 rect(x0, y0, x1, y1) 안에 든 비율"""
    hull = cv2.convexHull(lm_cam.astype(np.float32))
    area = cv2.contourArea(hull)
    x0, y0, x1, y1 = rect
    clip = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], np.float32)
    inter, _ = cv2.intersectConvexConvex(hull.reshape(-1, 2), clip)
    return inter / max(area, 1e-6)


def hand_in_roi_ratio(lm_cam, roi):
    hull = cv2.convexHull(lm_cam.astype(np.float32))
    area = cv2.contourArea(hull)
    inter, _ = cv2.intersectConvexConvex(hull.reshape(-1, 2), np.array(roi.corners(), np.float32))
    return inter / max(area, 1e-6)


def cut_frame(frame, lm_cam, rng, vis):
    """화면 경계를 한쪽에서 그어 손이 vis 비율만 보이게 함 (경계 밖은 검정). 반환: 잘린 frame, 실제 보이는 비율"""
    side = rng.integers(4)
    lo, hi = (lm_cam[:, 0].min(), lm_cam[:, 0].max()) if side < 2 else (lm_cam[:, 1].min(), lm_cam[:, 1].max())
    def rect_of(c):
        return [(0, 0, c, CAM_H), (c, 0, CAM_W, CAM_H), (0, 0, CAM_W, c), (0, c, CAM_W, CAM_H)][side]
    a, b = lo - 1, hi + 1                     # 이분법으로 보이는 비율 맞추기
    for _ in range(18):
        c = (a + b) / 2
        r = hand_in_frame_ratio(lm_cam, rect_of(c))
        keep_more = r < vis
        if side in (0, 2):
            a, b = (c, b) if keep_more else (a, c)
        else:
            a, b = (a, c) if keep_more else (c, b)
    c = (a + b) / 2
    x0, y0, x1, y1 = [int(round(v)) for v in rect_of(c)]
    out = np.zeros_like(frame)
    x0, y0 = max(x0, 0), max(y0, 0)
    out[y0:y1, x0:x1] = frame[y0:y1, x0:x1]
    return out, hand_in_frame_ratio(lm_cam, (x0, y0, x1, y1))


def jitter_roi(roi, rng, shift=0.12, scale=(0.85, 1.2), rot_deg=15.0):
    r = roi
    return type(r)(r.cx + rng.normal(0, shift) * r.size, r.cy + rng.normal(0, shift) * r.size,
                   r.size * rng.uniform(*scale), r.rot + math.radians(rng.normal(0, rot_deg)))


def photometric(crop, rng):
    x = crop.astype(np.float32)
    x = x * rng.uniform(0.6, 1.3) + rng.uniform(-25, 25)                     # 밝기, 대비
    x = x * rng.uniform(0.85, 1.15, size=3)                                  # 색 온도
    if rng.random() < 0.3:
        k = int(rng.choice([3, 5]))
        x = cv2.GaussianBlur(x, (k, k), 0)
    x = x + rng.normal(0, rng.uniform(0, 6), x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def make_sample(img, lm_px, rng, neg_prob=0.15, frac_range=(0.2, 1.4), arm_prob=0.07, cut_prob=0.2,
                roi_scale=2.6, roi_ahead=0.25, crop=CROP, rot_sd=20.0, rot_wide=0.0, boxes=None, far_prob=0.0):
    """-> crop(uint8 HxWx3), kp(6x2, 0~1 영역 좌표), presence(1 있음, 0 없음, -1 애매해서 학습 안 함), info
    종류: 보통(손 일부가 화면 밖일 수 있음) / 배경(손에서 먼 곳) / 팔(손목 아래) / 화면 경계 잘림(손이 떠나는 순간)"""
    if far_prob > 0 and rng.random() < far_prob:
        c = far_negative(img, lm_px, np.zeros((0, 4)) if boxes is None else boxes, rng, roi_scale, crop)
        if c is not None:
            return photometric(c, rng), np.zeros((6, 2), np.float32), 0.0, dict(frac=0.0, palm=1.0)
    frame, lm_cam, frac = camera_frame(img, lm_px, rng, frac_range=frac_range, rot_sd=rot_sd, rot_wide=rot_wide)
    # 프레임 밖은 0으로 보이도록 (crop_roi가 프레임 밖을 0으로 채움)
    roi = roi_from_kp6(lm_cam[KP6], roi_scale, roi_ahead) if ROI_MODE == "kp6" else roi_from_landmarks(lm_cam)
    hs = roi.size / roi_scale
    u = rng.random()
    neg = u < neg_prob
    if neg_prob <= u < neg_prob + arm_prob:
        # 팔: 손목에서 손 반대쪽으로 떨어진 곳 (손이 거의 안 들어가야 '손 없음')
        d = np.array([math.sin(roi.rot), -math.cos(roi.rot)])          # 손가락 방향
        cxy = lm_cam[0] - d * hs * rng.uniform(1.4, 2.0)
        arm = type(roi)(cxy[0], cxy[1], roi.size * rng.uniform(0.8, 1.2), roi.rot)
        if hand_in_roi_ratio(lm_cam, arm) < 0.1:
            crop_img, M = crop_roi(frame, arm, crop)
            return photometric(crop_img, rng), np.zeros((6, 2), np.float32), 0.0, dict(frac=frac, palm=1.0)
        neg = True
    if neg_prob + arm_prob <= u < neg_prob + arm_prob + cut_prob:
        # 화면 경계 잘림: 손이 vis만큼만 보임
        vis_t = rng.uniform(0.0, 0.8)
        frame, vis = cut_frame(frame, lm_cam, rng, vis_t)
        pres = 1.0 if vis >= 0.25 else (0.0 if vis <= 0.08 else -1.0)
        crop_img, M = crop_roi(frame, jitter_roi(roi, rng), crop)
        kp = to_crop(lm_cam[KP6], M) / crop
        return photometric(crop_img, rng), kp.astype(np.float32), pres, dict(frac=frac, palm=hand_size(to_crop(lm_cam, M) / crop))
    if neg:
        # 손에서 떨어진 곳
        for _ in range(10):
            cx, cy = rng.uniform(0, CAM_W), rng.uniform(0, CAM_H)
            if np.min(np.linalg.norm(lm_cam - [cx, cy], axis=1)) > roi.size * 0.6:
                break
        roi = type(roi)(cx, cy, roi.size * rng.uniform(0.6, 1.4), roi.rot)
    else:
        roi = jitter_roi(roi, rng)
    crop_img, M = crop_roi(frame, roi, crop)
    kp = to_crop(lm_cam[KP6], M) / crop
    pres = 0.0 if neg else float(hand_in_frame_ratio(lm_cam) >= 0.25)
    palm_crop = hand_size(to_crop(lm_cam, M) / crop)   # 손바닥 크기 (영역 기준)
    return photometric(crop_img, rng), kp.astype(np.float32), pres, dict(frac=frac, palm=palm_crop)


def image_size(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size          # (w, h)


def lm_px(item, w, h):
    return item["lm"] * [w, h]


def boxes_px(item, w, h):
    """사진 속 모든 손 상자 (x0, y0, x1, y1) px"""
    b = item.get("boxes", np.zeros((0, 4))) * [w, h, w, h]
    return np.concatenate([b[:, :2], b[:, :2] + b[:, 2:]], axis=1) if len(b) else b


def far_negative(img, lm_px_, boxes, rng, roi_scale, crop, tries=12):
    """원본 사진에서 어떤 손과도 겹치지 않는 영역 (얼굴, 몸, 옷, 배경) -> '손 없음' 예시"""
    h, w = img.shape[:2]
    hs = hand_size(lm_px_)
    allb = np.vstack([boxes, [[*lm_px_.min(0), *lm_px_.max(0)]]]) if len(boxes) else np.array([[*lm_px_.min(0), *lm_px_.max(0)]])
    pad = (allb[:, 2:] - allb[:, :2]) * 0.15
    allb = np.concatenate([allb[:, :2] - pad, allb[:, 2:] + pad], axis=1)
    from hand_tracker import Roi
    for _ in range(tries):
        size = hs * roi_scale * rng.uniform(0.6, 2.2)
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        r = size * 0.71                                   # 회전해도 덮는 반경
        x0, y0, x1, y1 = cx - r, cy - r, cx + r, cy + r
        hit = np.any((allb[:, 0] < x1) & (allb[:, 2] > x0) & (allb[:, 1] < y1) & (allb[:, 3] > y0))
        if not hit:
            crop_img, _ = crop_roi(img, Roi(cx, cy, size, rng.normal(0, 0.5)), crop)
            return crop_img
    return None


def mean_template(items, n=500):
    """손 21점 평균 모양 (손목 원점, 손목-중지 뿌리 길이 1, 손가락 위, 검지가 오른쪽).
    6점 -> 21점 채우기에 씀."""
    acc = []
    for it in items[:n]:
        p = lm_px(it, *it["wh"])
        p = p - p[0]
        up = p[9]
        ang = math.atan2(up[1], up[0]) + math.pi / 2
        c, s = math.cos(-ang), math.sin(-ang)
        p = p @ np.array([[c, s], [-s, c]])
        p /= hand_size(p) + 1e-9
        if p[17, 0] > p[5, 0]:          # 좌우 맞추기 (검지가 오른쪽)
            p[:, 0] *= -1
        acc.append(p)
    return np.mean(acc, 0)
