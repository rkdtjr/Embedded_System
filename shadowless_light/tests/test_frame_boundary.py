import unittest
import numpy as np
from training.train_simcc_pose import camera_edge
from benchmarks.frame_boundary import background


class BoundaryTest(unittest.TestCase):
    def test_camera_edges_preserve_coordinates(self):
        img = np.zeros((100,100,3), np.uint8)
        box = np.array([10,10,90,90])
        pts = np.column_stack([np.arange(10,91,4)]*2 + [np.full(21,2.)])
        pts[0,2] = 0
        for edge in range(4):
            crop, bbox, shifted = camera_edge(img,box,pts,edge,.5)
            axis = edge % 2
            self.assertEqual(crop.shape[1-axis],50)
            self.assertEqual(bbox[axis+2]-bbox[axis],40)
            np.testing.assert_allclose(shifted[:,axis],pts[:,axis]-(50 if edge<2 else 0))
            self.assertEqual(shifted[0,2],0)
            self.assertEqual(shifted[1 if edge<2 else -1,2],1)

    def test_background_excludes_box(self):
        img = np.zeros((200,300,3),np.uint8)
        img[40:160,100:200]=255
        self.assertFalse(background(img,[100,40,200,160]).any())
        self.assertIsNone(background(img,[0,0,300,200]))
