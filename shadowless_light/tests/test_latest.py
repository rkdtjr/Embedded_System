from queue import Queue
import threading
from threading import Event
import unittest

import numpy as np

from shadowless_ai.camera import LatestWebcam, PiCamera2Source


class TestLatest(unittest.TestCase):
    def test_replace_and_close(self):
        packets=Queue()
        ready=Event()
        closed=Event()
        class Cam:
            def read(self):
                if getattr(self,'timestamp_ms',0)==3:
                    ready.set()
                frame=packets.get(timeout=2)
                self.timestamp_ms=frame
                return frame is not None,frame
            def close(self):
                closed.set()
        source=LatestWebcam(Cam())
        for x in (1,2,3):
            packets.put(x)
        self.assertTrue(ready.wait(1))
        self.assertEqual(source.read(),(True,3))
        self.assertEqual(source.timestamp_ms,3)
        packets.put(4)
        self.assertEqual(source.read(),(True,4))
        packets.put(None)
        source.close()
        self.assertTrue(closed.is_set())
        self.assertEqual(source.read(),(False,None))

    def test_error(self):
        class Broken:
            def read(self):
                raise ValueError('no device')
            def close(self):
                pass
        cam=LatestWebcam(Broken())
        with self.assertRaisesRegex(RuntimeError,'Webcam capture'):
            cam.read()
        cam.close()

    def test_picam_no_duplicate_frame(self):
        source = object.__new__(PiCamera2Source)
        source._cond = threading.Condition()
        source._running = True
        source._latest_rgb = np.zeros((2, 2, 3))
        source._latest_ts = 1.0
        source._last_read_seq = 0
        source._seq = 1
        self.assertTrue(source.read()[0])
        self.assertEqual(source.read(), (False, None))
