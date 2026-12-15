"""6점 모델 추론 (ONNX Runtime). hand_tracker.LandmarkModel과 같은 run(rgb, roi) 형식이라 RoiTracker에 그대로 끼운다.

6점(0, 4, 5, 8, 9, 17)만 예측하고, 나머지 15점은 평균 손 모양(템플릿)을 6점에 맞춰 채운다.
C 제어기는 21점 메시지를 그대로 받는다 (C가 실제로 쓰는 점은 6점 + 13번, 13번은 템플릿 값).
"""
import json
import math

import cv2
import numpy as np


def _fit_similarity(src, dst):
    """src -> dst 2D 닮음 변환 (회전, 크기, 이동). 반환 (A 2x2, t), 잔차"""
    ms, md = src.mean(0), dst.mean(0)
    s, d = src - ms, dst - md
    cov = d.T @ s / len(src)
    U, S, Vt = np.linalg.svd(cov)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    scale = S.sum() / max((s ** 2).sum() / len(src), 1e-12)
    A = scale * R
    t = md - ms @ A.T
    res = np.linalg.norm(src @ A.T + t - dst, axis=1).mean()
    return A, t, res


class Kp6Model:
    def __init__(self, onnx_path, threads=4):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        meta = json.load(open(onnx_path.replace(".onnx", ".json")))
        self.kp = meta["kp"]
        self.size = meta["crop"]
        t = np.array(meta["template21"], np.float64)
        self.tmpl = t
        self.tmpl_m = t * [-1, 1]            # 반대 손
        self.roi_mode = meta.get("roi", "landmarks21")
        self.roi_scale = meta.get("roi_scale", 2.6)
        self.roi_ahead = meta.get("roi_ahead", 0.25)

    def fill21(self, p6):
        """템플릿(오른손/왼손 중 잘 맞는 쪽)을 6점에 맞춰 21점을 만들고, 6점은 예측값 그대로 둔다."""
        best = None
        for t in (self.tmpl, self.tmpl_m):
            A, b, res = _fit_similarity(t[self.kp], p6)
            if best is None or res < best[0]:
                best = (res, t @ A.T + b)
        p21 = best[1]
        p21[self.kp] = p6
        return p21

    def roi_from(self, pts21):
        """추적 영역: 학습 때와 같은 계산 (meta의 roi 방식)"""
        from hand_tracker import roi_from_kp6, roi_from_landmarks
        if self.roi_mode == "kp6":
            return roi_from_kp6(np.asarray(pts21)[self.kp], self.roi_scale, self.roi_ahead)
        return roi_from_landmarks(pts21)

    def run(self, rgb, roi):
        """-> (pts 21x3 이미지 픽셀, z=0), presence 0~1, handed 0.5(모름)"""
        k = roi.size / self.size
        c, s = math.cos(roi.rot), math.sin(roi.rot)
        h = self.size / 2
        M = np.array([[k * c, -k * s, roi.cx - k * (c * h - s * h)],
                      [k * s, k * c, roi.cy - k * (s * h + c * h)]], np.float32)
        crop = cv2.warpAffine(rgb, M, (self.size, self.size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        x = (crop.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        kp, logit = self.sess.run(None, {"image": x})
        uv = kp[0] * self.size
        p6 = uv @ M[:, :2].T + M[:, 2]
        pres = 1.0 / (1.0 + math.exp(-float(np.ravel(logit)[0])))
        p21 = self.fill21(p6.astype(np.float64))
        pts = np.concatenate([p21, np.zeros((21, 1))], 1)
        return pts, pres, 0.5
