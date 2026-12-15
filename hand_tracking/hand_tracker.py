"""손 추적기 두 가지. 같은 사용법이라 옵션으로 바꿔 가며 쓸 수 있다.

    tr = make_tracker("mediapipe")   # MediaPipe HandLandmarker 그대로 (VIDEO 모드)
    tr = make_tracker("roi")         # 손바닥 검출 건너뛰기: 랜드마크 모델을 직접 돌려 이어 추적
    hands = tr.process(rgb, t_ms)    # [{"score", "side", "points": 21 x (x, y, z)}], 픽셀 좌표

roi 추적기
  - 처음 찾을 때와 놓친 뒤에만 검출기(기본: MediaPipe HandLandmarker)를 쓴다.
  - 그 뒤로는 직전 21점으로 영역(중심, 크기, 회전)을 정하고 랜드마크 모델만 돌린다.
    영역이 화면 밖으로 나가도 0으로 채워 넣으므로, 손목이 잘려도 손가락이 보이면 이어 간다.
  - 놓치는 기준(존재 점수 presence_min)을 우리가 정한다. MediaPipe 안에서는 0.5로 고정에 가깝다.
  - 검출기는 바꿔 끼울 수 있다: detector(rgb) -> 박스 목록 [(x0, y0, x1, y1, score)] 을 주면
    박스를 넓혀 랜드마크 모델에 넣고, 나온 21점으로 영역을 다시 잡아 refine_iters번 더 돌린다.
    (학습한 잘린 손 검출기를 여기에 넣으면 된다)

영역 계산은 MediaPipe 내부(HandLandmarksToRect + RectTransformation, scale 2.0, shift_y -0.1)와 같다.
"""
import math
import zipfile

import cv2
import numpy as np

LM_SIZE = 224
_PARTIAL = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]   # 영역 계산에 쓰는 점 (MediaPipe와 같음)


def _interpreter(model_bytes, threads=4):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite import Interpreter
    it = Interpreter(model_content=model_bytes, num_threads=threads)
    it.allocate_tensors()
    return it


# ---------------------------------------------------------------- 영역(ROI)
class Roi:
    """이미지 픽셀 기준 회전된 정사각형. rot은 라디안, 0이면 손가락이 영상 위쪽."""
    __slots__ = ("cx", "cy", "size", "rot")

    def __init__(self, cx, cy, size, rot):
        self.cx, self.cy, self.size, self.rot = float(cx), float(cy), float(size), float(rot)

    def shifted(self, dx, dy):
        return Roi(self.cx + dx, self.cy + dy, self.size, self.rot)

    def corners(self):
        c, s, h = math.cos(self.rot), math.sin(self.rot), self.size / 2
        return [(self.cx + c * u - s * v, self.cy + s * u + c * v) for u, v in ((-h, -h), (h, -h), (h, h), (-h, h))]


def _norm_angle(a):
    return a - 2 * math.pi * math.floor((a + math.pi) / (2 * math.pi))


def roi_from_landmarks(pts, scale=2.0, shift_y=-0.1):
    p = np.asarray(pts, np.float64)[:, :2]
    x0, y0 = p[0]
    x1, y1 = (p[5] + p[13]) / 2
    x1, y1 = (x1 + p[9][0]) / 2, (y1 + p[9][1]) / 2
    rot = _norm_angle(math.pi / 2 - math.atan2(-(y1 - y0), x1 - x0))
    q = p[_PARTIAL]
    ac = (q.min(0) + q.max(0)) / 2
    c, s = math.cos(-rot), math.sin(-rot)
    d = q - ac
    pr = np.stack([d[:, 0] * c - d[:, 1] * s, d[:, 0] * s + d[:, 1] * c], 1)
    pmin, pmax = pr.min(0), pr.max(0)
    pc = (pmin + pmax) / 2
    c, s = math.cos(rot), math.sin(rot)
    cx = pc[0] * c - pc[1] * s + ac[0]
    cy = pc[0] * s + pc[1] * c + ac[1]
    w, h = pmax - pmin
    # 손 방향 기준 위쪽(손가락 쪽)으로 shift_y만큼
    cx += -h * shift_y * s
    cy += h * shift_y * c
    return Roi(cx, cy, max(w, h) * scale, rot)


KP6 = [0, 4, 5, 8, 9, 17]


def roi_from_kp6(p6, scale=2.6, ahead=0.25):
    """6점(손목, 엄지 끝, 검지 뿌리, 검지 끝, 중지 뿌리, 새끼 뿌리)만으로 영역 계산.
    손가락을 펴든 쥐든 크기가 흔들리지 않도록 손바닥 기준: 중심 = 손바닥 중심에서 손가락 쪽으로 ahead x 손바닥,
    크기 = scale x 손바닥 크기(C 제어기와 같은 정의), 회전 = 손목 -> 손가락 뿌리 방향."""
    p = np.asarray(p6, np.float64)[:, :2]
    w, t, i5, i8, m9, l17 = p
    up = ((i5 + l17) / 2 + m9) / 2 - w
    rot = _norm_angle(math.pi / 2 - math.atan2(-up[1], up[0]))
    hs = max(np.linalg.norm(m9 - w), np.linalg.norm(i5 - w), 1.4 * np.linalg.norm(l17 - i5))
    c = (w + i5 + m9 + l17) / 4
    d = up / (np.linalg.norm(up) + 1e-9)
    c = c + ahead * hs * d
    return Roi(c[0], c[1], scale * hs, rot)


def roi_from_box(box, rot=0.0, scale=2.6):
    x0, y0, x1, y1 = box[:4]
    return Roi((x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * scale, rot)


# ---------------------------------------------------------------- 랜드마크 모델
class LandmarkModel:
    def __init__(self, task_path, threads=4):
        z = zipfile.ZipFile(task_path)
        self.it = _interpreter(z.read("hand_landmarks_detector.tflite"), threads)
        self.inp = self.it.get_input_details()[0]["index"]
        out = {d["name"]: d["index"] for d in self.it.get_output_details()}
        self.o_lm, self.o_pres, self.o_hand = out["Identity"], out["Identity_1"], out["Identity_2"]

    def run(self, rgb, roi):
        """-> (pts 21x3 이미지 픽셀, z도 픽셀 단위), presence 0~1, handed 0~1"""
        k = roi.size / LM_SIZE
        c, s = math.cos(roi.rot), math.sin(roi.rot)
        h = LM_SIZE / 2
        # 잘라낸 그림(u, v) -> 이미지(x, y)
        M = np.array([[k * c, -k * s, roi.cx - k * (c * h - s * h)],
                      [k * s, k * c, roi.cy - k * (s * h + c * h)]], np.float32)
        crop = cv2.warpAffine(rgb, M, (LM_SIZE, LM_SIZE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        self.it.set_tensor(self.inp, (crop.astype(np.float32) / 255.0)[None])
        self.it.invoke()
        uvz = self.it.get_tensor(self.o_lm).reshape(21, 3)
        pres = float(self.it.get_tensor(self.o_pres).ravel()[0])
        hand = float(self.it.get_tensor(self.o_hand).ravel()[0])
        xy = uvz[:, :2] @ M[:, :2].T + M[:, 2]
        pts = np.concatenate([xy, uvz[:, 2:3] * k], 1)
        return pts, pres, hand


# ---------------------------------------------------------------- 출력 형식
def _hand_dict(pts_px, score, handed, width, coarse=False):
    """coarse: 6점 모델이 낸 대략값 (나머지 15점은 평균 손 모양으로 채운 것)"""
    side = "R" if handed > 0.5 else "L"          # MediaPipe 관례(거울 영상 기준). 원본 영상이면 반대일 수 있음
    pts = [(float(x), float(y), float(z) / width) for x, y, z in pts_px]   # z: x 정규화와 같은 크기
    return {"score": float(score), "side": side, "points": pts, "coarse": bool(coarse)}


def _mp_landmarker(task_path, video, num_hands, det_conf, pres_conf, track_conf):
    import mediapipe as mp
    v = mp.tasks.vision
    opts = v.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(task_path)),
        running_mode=v.RunningMode.VIDEO if video else v.RunningMode.IMAGE,
        num_hands=num_hands, min_hand_detection_confidence=det_conf,
        min_hand_presence_confidence=pres_conf, min_tracking_confidence=track_conf)
    return v.HandLandmarker.create_from_options(opts)


def _mp_hands(result, w, h):
    out = []
    for lms, hd in zip(result.hand_landmarks, result.handedness):
        pts = [(p.x * w, p.y * h, p.z * w) for p in lms]
        cat = hd[0]
        out.append(_hand_dict(pts, cat.score, 1.0 if cat.category_name.startswith("R") else 0.0, w))
    return out


# ---------------------------------------------------------------- 추적기 1: MediaPipe 그대로
class MediaPipeTracker:
    name = "mediapipe"

    def __init__(self, task_path, num_hands=1, det_conf=0.5, pres_conf=0.5, track_conf=0.5):
        self.lm = _mp_landmarker(task_path, True, num_hands, det_conf, pres_conf, track_conf)
        self.last_t = -1

    def process(self, rgb, t_ms):
        import mediapipe as mp
        t = max(int(t_ms), self.last_t + 1)         # VIDEO 모드는 시각이 늘어나야 함
        self.last_t = t
        res = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), t)
        return _mp_hands(res, rgb.shape[1], rgb.shape[0])

    def reset(self):
        pass


# ---------------------------------------------------------------- 추적기 2: 손바닥 검출 건너뛰기
def _palm_center(pts):
    p = np.asarray(pts)[:, :2]
    return p[[0, 5, 9, 17]].mean(0)


class RoiTracker:
    name = "roi"

    def __init__(self, task_path, presence_min=0.5, predict=True, refine_iters=1,
                 min_overlap=0.15, max_scale_step=1.6, detector=None, det_conf=0.5, threads=4,
                 landmark="mediapipe", fallback="", fallback_presence=0.05,
                 search=True, search_presence=0.5, search_every=3, confirm=2,
                 local=True, local_presence=0.5):
        """presence_min : 이보다 낮으면 놓친 것으로 (MediaPipe 기본 0.5)
        predict       : 직전 이동량만큼 영역을 미리 옮김
        refine_iters  : 박스 검출기로 시작할 때 영역 다시 잡기 횟수
        min_overlap   : 영역이 화면과 겹치는 비율이 이보다 작으면 놓친 것으로
        max_scale_step: 한 프레임에 영역 크기가 이 배수 넘게 바뀌면 놓친 것으로 (엉뚱한 곳에 붙는 것 방지)
        detector      : None이면 MediaPipe HandLandmarker(IMAGE). 또는 rgb -> [(x0,y0,x1,y1,score)]
        landmark      : "mediapipe"(MediaPipe 랜드마크 모델) 또는 "kp6:<onnx 경로>"(6점 모델)
        fallback      : 첫 모델이 놓치면 같은 프레임에서 넘겨받을 모델 ("kp6:<onnx 경로>", 비우면 없음)
        fallback_presence: 넘겨받는 모델의 손 있음 기준
        search        : 검출기가 못 찾으면 6점 모델을 화면을 크게 덮는 영역 몇 개에 돌려 다시 찾음
                        (손이 커서 손바닥 검출기가 실패하는 경우용. 6점 모델이 있을 때만)
        search_presence: 다시 찾기로 받아들일 손 있음 기준 (오검출을 막으려고 추적 기준보다 높게)
        search_every  : 놓친 동안 몇 프레임마다 다시 찾기를 할지
        confirm       : 다시 찾기로 잡은 손은 이어지는 이 프레임 수 동안 search_presence 이상이어야 내보냄
                        (배경/얼굴을 잠깐 손으로 본 것을 걸러냄)
        local         : 추적을 놓치면 직전 영역을 키우거나 화면 가운데로 옮겨 가며 첫 모델로 다시 봄
                        (손이 커지거나 빨리 움직여 영역 밖으로 나간 경우. 손바닥 검출기보다 먼저)
        local_presence: 주변 다시 보기로 받아들일 손 있음 기준"""
        self.stages = [(self._load(landmark, task_path, threads), presence_min, "track")]
        if fallback:
            self.stages.append((self._load(fallback, task_path, threads), fallback_presence, "fallback"))
        self.lm = self.stages[0][0]
        self.presence_min = presence_min
        self.predict = predict
        self.refine_iters = refine_iters
        self.min_overlap = min_overlap
        self.max_scale_step = max_scale_step
        self.box_detector = detector
        self.mp_det = None if detector else _mp_landmarker(task_path, False, 1, det_conf, 0.5, 0.5)
        self.search_model = next((m for m, _, _ in self.stages if hasattr(m, "roi_from")), None) if search else None
        self.search_presence = search_presence
        self.search_every = search_every
        self.confirm = confirm
        self.local, self.local_presence = local, local_presence
        self.n_frame = 0
        self.reset()
        self.stats = {"track": 0, "fallback": 0, "detect": 0, "lost": 0, "search": 0}
        self.reject = ""

    @staticmethod
    def _load(spec, task_path, threads):
        if spec == "mediapipe":
            return LandmarkModel(task_path, threads)
        if spec.startswith("kp6:"):
            from kp6_model import Kp6Model
            return Kp6Model(spec[4:], threads)
        raise ValueError(f"unknown landmark model {spec!r}")

    @staticmethod
    def _roi_for(model, pts):
        """모델마다 학습 때와 같은 방식으로 영역 계산"""
        return model.roi_from(pts) if hasattr(model, "roi_from") else roi_from_landmarks(pts)

    def reset(self):
        self.last_pts = None
        self.vel = np.zeros(2)
        self.source = ""
        self.pending = 0

    # 영역이 화면과 얼마나 겹치나 (모서리 4점으로 만든 다각형 넓이 비율)
    def _overlap(self, roi, w, h):
        poly = np.array(roi.corners(), np.float32)
        clip = np.array([(0, 0), (w, 0), (w, h), (0, h)], np.float32)
        area, _ = cv2.intersectConvexConvex(poly, clip)
        return area / max(roi.size ** 2, 1e-6)

    def _accept(self, model, pts, pres, prev, pmin, w, h):
        """통과하면 True (아니면 이유를 self.reject에)"""
        if pres < pmin:
            self.reject = "presence"
            return False
        roi = self._roi_for(model, pts)
        if prev is not None:
            r = roi.size / max(prev.size, 1e-6)
            if r > self.max_scale_step or r < 1 / self.max_scale_step:
                self.reject = "scale"
                return False
        if self._overlap(roi, w, h) < self.min_overlap:
            self.reject = "overlap"
            return False
        self.reject = ""
        return True

    def _detect(self, rgb):
        h, w = rgb.shape[:2]
        if self.mp_det is not None:
            import mediapipe as mp
            res = self.mp_det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
            if not res.hand_landmarks:
                return None
            seed = np.array([(p.x * w, p.y * h, 0.0) for p in res.hand_landmarks[0]])
        else:
            boxes = self.box_detector(rgb)
            if not boxes:
                return None
            roi = roi_from_box(max(boxes, key=lambda b: b[4]))
            for _ in range(self.refine_iters + 1):
                seed, pres, _ = self.lm.run(rgb, roi)
                if pres < self.presence_min:
                    return None
                roi = self._roi_for(self.lm, seed)
        # 검출 결과도 첫 모델로 한 번 돌려 출력 형식을 맞춤
        roi = self._roi_for(self.lm, seed)
        pts, pres, hand = self.lm.run(rgb, roi)
        if not self._accept(self.lm, pts, pres, None, self.presence_min, w, h):
            return None
        return pts, pres, hand

    def _local(self, rgb):
        """직전 위치 주변 다시 보기: 영역을 키우고(손이 커짐) 화면 가운데로 당겨(손이 가장자리로 나감) 본다."""
        h, w = rgb.shape[:2]
        m = self.lm
        base = self._roi_for(m, self.last_pts).shifted(*self.vel)
        best = None
        for sc in (1.3, 1.7, 2.2):
            for f in (0.0, 0.3):
                cx = base.cx + (w / 2 - base.cx) * f
                cy = base.cy + (h / 2 - base.cy) * f
                pts, pres, hand = m.run(rgb, Roi(cx, cy, base.size * sc, base.rot))
                if best is None or pres > best[1]:
                    best = (pts, pres, hand)
                if pres > 0.9:
                    break
            if best[1] > 0.9:
                break
        if best[1] < self.local_presence:
            return None
        # 찾은 점으로 영역을 다시 잡아 한 번 더 (평소 추적과 같은 영역)
        pts, pres, hand = m.run(rgb, self._roi_for(m, best[0]))
        if not self._accept(m, pts, pres, None, self.local_presence, w, h):
            return None
        return pts, pres, hand

    def _search(self, rgb):
        """화면을 크게 덮는 영역 후보에 6점 모델을 돌려 손 있음 점수가 가장 높은 것을 고름.
        우리 카메라는 손목이 영상 아래쪽이므로 손가락이 위(회전 0) 근처만 본다."""
        h, w = rgb.shape[:2]
        m = self.search_model
        cands = []
        for size in (1.4, 2.2, 3.2):
            for cy in (0.5, 0.75):
                cands.append(Roi(w / 2, h * cy, size * h, 0.0))
        for rot in (-0.6, 0.6, -1.57, 1.57):
            cands.append(Roi(w / 2, h * 0.6, 2.2 * h, rot))
        best = None
        for roi in cands:
            pts, pres, hand = m.run(rgb, roi)
            if best is None or pres > best[1]:
                best = (pts, pres, hand)
        if best[1] < self.search_presence:
            return None
        # 찾은 점으로 영역을 다시 잡아 한 번 더 (학습 때와 같은 영역)
        pts, pres, hand = m.run(rgb, m.roi_from(best[0]))
        if not self._accept(m, pts, pres, None, self.search_presence, w, h):
            return None
        return pts, pres, hand

    def process(self, rgb, t_ms=None):
        h, w = rgb.shape[:2]
        self.n_frame += 1
        if self.last_pts is not None:
            c_prev = _palm_center(self.last_pts)
            for model, pmin, tag in self.stages:
                prev = self._roi_for(model, self.last_pts)
                roi = prev.shifted(*self.vel) if self.predict else prev
                pts, pres, hand = model.run(rgb, roi)
                need = max(pmin, self.search_presence) if self.pending else pmin
                if self._accept(model, pts, pres, prev, need, w, h):
                    self.vel = _palm_center(pts) - c_prev
                    self.last_pts = pts
                    self.last_pres = pres
                    if self.pending:                   # 다시 찾은 손 확인 중: 아직 내보내지 않음
                        self.pending -= 1
                        if self.pending:
                            return []
                    self.source = tag
                    self.stats[tag] += 1
                    return [_hand_dict(pts, pres, hand, w, coarse=hasattr(model, "roi_from"))]
                self.last_pres = pres
                if self.pending:
                    break                              # 확인 중이면 넘겨받는 모델은 쓰지 않음
            if self.local and not self.pending:
                got = self._local(rgb)
                if got is not None:
                    pts, pres, hand = got
                    self.vel = _palm_center(pts) - c_prev
                    self.last_pts, self.last_pres, self.source = pts, pres, "local"
                    self.stats["local"] = self.stats.get("local", 0) + 1
                    return [_hand_dict(pts, pres, hand, w)]
            self.stats["lost"] += 1
            self.stats["lost_" + self.reject] = self.stats.get("lost_" + self.reject, 0) + 1
            self.reset()
        found, src = self._detect(rgb), "detect"
        if found is None and self.search_model is not None and self.n_frame % self.search_every == 0:
            found, src = self._search(rgb), "search"
        if found is None:
            self.source = ""
            self.stats["detect_fail"] = self.stats.get("detect_fail", 0) + 1
            return []
        pts, pres, hand = found
        self.last_pts, self.vel, self.source = pts, np.zeros(2), src
        self.stats[src] += 1
        if src == "search" and self.confirm > 0:
            self.pending = self.confirm                # 다음 프레임들에서 확인한 뒤 내보냄
            return []
        return [_hand_dict(pts, pres, hand, w, coarse=src == "search" or hasattr(self.lm, "roi_from"))]


def make_tracker(kind, task_path="models/hand_landmarker.task", **kw):
    if kind == "mediapipe":
        return MediaPipeTracker(task_path, **kw)
    if kind == "roi":
        return RoiTracker(task_path, **kw)
    raise ValueError(f"unknown tracker {kind!r} (mediapipe | roi)")
