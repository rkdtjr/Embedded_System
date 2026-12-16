"""Single-pass SpatialFPN on the entire RGB frame."""
import cv2
import numpy as np
import onnxruntime as ort
from shadowless_ai.backends.base import HandDetection
from shadowless_ai.backends.twostage_backend import IMAGENET_MEAN, IMAGENET_STD, _softmax, _sigmoid


class FullFPNBackend:
    name = 'FPN-320'

    def __init__(self, path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
        self.size = self.session.get_inputs()[0].shape[-1]
        self.bins = np.linspace(-.5,1.5,2*self.size,dtype=np.float32)

    def detect(self, frame_rgb):
        h,w = frame_rgb.shape[:2]
        side = max(w,h)
        scale = self.size/side
        offset = np.array([side-w,side-h],np.float32)*.5
        mat = np.array([[1,0,offset[0]],[0,1,offset[1]]],np.float32)*scale
        img = cv2.warpAffine(frame_rgb,mat,(self.size,self.size))
        x = (img.astype(np.float32)/255.-IMAGENET_MEAN)/IMAGENET_STD
        sx,sy,vis,pres = self.session.run(None,{'image':x.transpose(2,0,1)[None]})
        score = float(_sigmoid(pres)[0,0])
        if score < .5:
            return []
        pts = np.stack([_softmax(s[0]) @ self.bins for s in (sx,sy)],axis=-1)*side-offset
        box = np.concatenate([pts.min(0),pts.max(0)])
        return [HandDetection(box,score,pts,_sigmoid(vis[0]),source_tag=self.name)]

    def close(self):
        self.session = None
