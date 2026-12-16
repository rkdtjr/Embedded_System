import unittest
import tempfile
from pathlib import Path
import cv2
import torch
import numpy as np
import onnxruntime as ort
from training.train_fpn import SpatialFPN, AmodalHandCropDataset, AmodalSimCCLoss, objective


class TestFPN(unittest.TestCase):
    def test_frame_coordinates(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'cam.jpg'
            cv2.imwrite(str(p),np.zeros((240,320,3),np.uint8))
            items=[(p,np.array(box,'f'),np.tile([.25,.25,2.],(21,1)).astype('f'))
                   for box in [[0,0,1,1],[.1,.1,.3,.3]]]
            ds=AmodalHandCropDataset(items,img_size=320,augment=False,full_frame=True)
            for _,xy,flags in ds:
                np.testing.assert_allclose(xy[0],[.25,.3125])
                self.assertTrue((flags==2).all())

    def test_background(self):
        outputs=[torch.zeros(1,21,640,requires_grad=True) for _ in range(2)]
        outputs.extend([torch.zeros(1,21,requires_grad=True),torch.zeros(1,1,requires_grad=True)])
        loss=objective(outputs,torch.zeros(1,21,2),torch.zeros(1,21),AmodalSimCCLoss(640))
        loss.backward()
        self.assertTrue(all((v.grad==0).all() for v in outputs[:3]))
        self.assertGreater(outputs[3].grad.item(),0)

    def test_export(self):
        torch.manual_seed(42)
        for full,size in [(False,192),(True,320)]:
            model=SpatialFPN(full,pretrained=False).eval()
            x=torch.randn(1,3,size,size)
            with tempfile.TemporaryDirectory() as folder:
                p=Path(folder)/'test.onnx'
                torch.onnx.export(model,x,str(p),input_names=['image'],opset_version=17,dynamo=False)
                out=ort.InferenceSession(str(p),providers=['CPUExecutionProvider']).run(None,{'image':x.numpy()})
                self.assertEqual(len(out),4 if full else 3)
                self.assertEqual(out[0].shape,(1,21,2*size))
                for got,want in zip(out,model(x)):
                    np.testing.assert_allclose(got,want.detach().numpy(),rtol=1e-4,atol=1e-3)
