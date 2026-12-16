"""팀 릴리즈 모델(webcam-hand-tracking-v1.0)로 손 21점 찾기: YOLO11n-pose 256 (NCNN) -> FPN SimCC 192 (ONNX)

YunJJ의 shadowless_light/backends/twostage_backend.py와 같은 계산을 한다. 다만 검출기를 ultralytics(PyTorch)
대신 ncnn 패키지로 바로 돌려서 Pi에 PyTorch를 깔지 않아도 된다.

  1. 검출: 영상을 256x256으로 비율 유지해 줄이고 회색(114)으로 채움 -> YOLO11n-pose
     출력 [68, 1344] = 상자(cx, cy, w, h) 4 + 손 점수 1 + 21점(x, y, 보임) 63. 겹친 상자는 NMS로 정리.
  2. 관절: 상자 중심에서 긴 변 x 1.5 정사각형을, 검출기의 손목(0) -> 중지 뿌리(9)가 위를 향하게 돌려 192로 자름
     -> FPN SimCC. x, y 각각 384칸 분포(-0.5~1.5, 잘린 영역 밖도 표현)의 기댓값 -> 원래 영상 좌표로 되돌림
  3. 손은 하나만: 직전 손과 가장 가까운(처음엔 점수가 가장 높은) 손.

모델 받기: python fetch_models.py  (models/release/ 아래에 풂)
"""
from pathlib import Path

import cv2
import numpy as np

from hand_tracker import _hand_dict

HERE = Path(__file__).resolve().parent
DET_DIR = HERE / "models/release/runs/simcc_pose/cropfix_1215/best_256_ncnn_model"
POSE_ONNX = HERE / "models/release/runs/simcc_pose/fpn_1216/crop/best.onnx"

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
AMODAL_MIN, AMODAL_MAX = -0.5, 1.5


def _softmax(z, temperature=0.25):
    z = z / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / (e.sum(axis=-1, keepdims=True) + 1e-8)


class YoloPoseNCNN:
    """YOLO11n-pose NCNN 검출기 (ultralytics 없이)"""

    def __init__(self, model_dir=DET_DIR, imgsz=256, conf=0.25, iou=0.7, threads=2):
        import ncnn
        self.ncnn, self.imgsz, self.conf, self.iou = ncnn, imgsz, conf, iou
        self.net = ncnn.Net()
        self.net.opt.num_threads = threads
        self.net.opt.use_vulkan_compute = False
        d = Path(model_dir)
        if self.net.load_param(str(d / "model.ncnn.param")) or self.net.load_model(str(d / "model.ncnn.bin")):
            raise RuntimeError(f"검출기를 못 읽음: {d}")

    def __call__(self, rgb):
        """-> [(score, box xyxy (4,), kpts (21, 3))] 원래 영상 픽셀"""
        h, w = rgb.shape[:2]
        s = min(self.imgsz / w, self.imgsz / h)
        nw, nh = round(w * s), round(h * s)
        px, py = (self.imgsz - nw) / 2, (self.imgsz - nh) / 2
        img = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, left = round(py - 0.1), round(px - 0.1)
        img = cv2.copyMakeBorder(img, top, self.imgsz - nh - top, left, self.imgsz - nw - left,
                                 cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x = np.ascontiguousarray(img.transpose(2, 0, 1), np.float32) / 255.0
        with self.net.create_extractor() as ex:
            ex.input("in0", self.ncnn.Mat(x))
            _, out = ex.extract("out0")
        out = np.array(out)                       # (68, 1344)
        score = out[4]
        keep = np.where(score > self.conf)[0]
        if len(keep) == 0:
            return []
        cx, cy, bw, bh = out[0, keep], out[1, keep], out[2, keep], out[3, keep]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], 1)
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), score[keep].tolist(), self.conf, self.iou)
        res = []
        for i in np.array(idx).reshape(-1):
            k = keep[i]
            kp = out[5:, k].reshape(21, 3).copy()
            kp[:, 0] = (kp[:, 0] - left) / s
            kp[:, 1] = (kp[:, 1] - top) / s
            b = np.array([cx[i] - bw[i] / 2 - left, cy[i] - bh[i] / 2 - top,
                          cx[i] + bw[i] / 2 - left, cy[i] + bh[i] / 2 - top], np.float32) / s
            res.append((float(score[k]), b, kp))
        return res


class FpnSimcc:
    """FPN SimCC 192 관절 모델 (ONNX)"""

    def __init__(self, onnx_path=POSE_ONNX, imgsz=192, crop_scale=1.5, threads=2):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.imgsz, self.crop_scale = imgsz, crop_scale
        self.bins = np.linspace(AMODAL_MIN, AMODAL_MAX, self.sess.get_outputs()[0].shape[-1], dtype=np.float32)

    def __call__(self, rgb, box, align_pts=None):
        """box xyxy, align_pts: 손목(0)과 중지 뿌리(9)가 있는 (21, 2+) 점 -> (21, 2) 픽셀, 보임 (21,)"""
        x1, y1, x2, y2 = [float(v) for v in box]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(x2 - x1, y2 - y1, 24.0) * self.crop_scale
        angle = 0.0
        if align_pts is not None:
            dx, dy = align_pts[9, :2] - align_pts[0, :2]
            if dx or dy:
                angle = float(np.degrees(np.arctan2(dy, dx))) + 90.0
        M = cv2.getRotationMatrix2D((cx, cy), angle, self.imgsz / side)
        M[:, 2] += self.imgsz * 0.5 - np.array([cx, cy])
        M = M.astype(np.float32)
        crop = cv2.warpAffine(rgb, M, (self.imgsz, self.imgsz), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        x = ((crop.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        sx, sy, vis = self.sess.run(None, {self.inp: x})
        nx = (_softmax(sx[0]) * self.bins).sum(-1)
        ny = (_softmax(sy[0]) * self.bins).sum(-1)
        xy = np.stack([nx, ny], -1) * self.imgsz
        inv = cv2.invertAffineTransform(M)
        pts = xy @ inv[:, :2].T + inv[:, 2]
        return pts, 1.0 / (1.0 + np.exp(-np.clip(vis[0], -30, 30)))


class YoloFpnTracker:
    """run_camera.py의 다른 추적기와 같은 꼴: process(rgb, t_ms) -> [손 dict] (손 하나)"""

    def __init__(self, det_dir=DET_DIR, pose_onnx=POSE_ONNX, conf=0.25, det_threads=2, pose_threads=2):
        self.det = YoloPoseNCNN(det_dir, conf=conf, threads=det_threads)
        self.pose = FpnSimcc(pose_onnx, threads=pose_threads)
        self.prev = None          # 직전 손 중심
        self.source = "fpn"

    def process(self, rgb, t_ms):
        dets = self.det(rgb)
        if not dets:
            self.prev, self.source = None, "-"
            return []
        if self.prev is None:
            score, box, kp = max(dets, key=lambda d: d[0])
        else:
            score, box, kp = min(dets, key=lambda d: np.hypot(*((d[1][:2] + d[1][2:]) / 2 - self.prev)))
        self.prev = (box[:2] + box[2:]) / 2
        pts, vis = self.pose(rgb, box, kp)
        pts3 = np.c_[pts, np.zeros(21)]       # 깊이는 없음 (z = 0)
        self.source = "fpn"
        hd = _hand_dict(pts3, score, 0.5, rgb.shape[1])
        hd["no_z"] = True                     # 후처리의 3D 뼈 길이 검사를 건너뜀
        return [hd]

    def close(self):
        pass
