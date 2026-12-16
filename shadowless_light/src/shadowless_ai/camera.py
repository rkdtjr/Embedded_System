import threading
import time
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


class CameraSource(Protocol):
    def read(self) -> tuple[bool, np.ndarray | None]:
        """Return (ok, frame_rgb)."""
        ...

    def close(self) -> None: ...


class OpenCVCameraSource:
    """Webcam or video file input returning RGB frames."""

    def __init__(
        self,
        source: int | str | Path = 0,
        *,
        width: int = 640,
        height: int = 480,
        loop_video: bool = True,
    ) -> None:
        self._is_file = isinstance(source, (str, Path))
        self._loop_video = loop_video
        self._cap = cv2.VideoCapture(str(source) if self._is_file else source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open camera/video source: {source}")
        if not self._is_file:
            # Prefer MJPG to avoid uncompressed YUYV bandwidth truncation (e.g. over USB/usbip)
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)

    def read(self) -> tuple[bool, np.ndarray | None]:
        ok, frame_bgr = self._cap.read()
        if not ok and self._is_file and self._loop_video:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame_bgr = self._cap.read()
        if not ok or frame_bgr is None:
            return False, None
        return True, cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    @property
    def timestamp_ms(self):
        return self._cap.get(cv2.CAP_PROP_POS_MSEC)

    def close(self) -> None:
        self._cap.release()


class LatestWebcam:
    """Consume each camera frame at most once, replacing any pending older frame."""

    def __init__(self, source: OpenCVCameraSource):
        self._source = source
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._pending = None
        self._error = None
        self.timestamp_ms = None
        self._thread = threading.Thread(target=self._capture, name="webcam", daemon=True)
        self._thread.start()

    def _capture(self):
        try:
            while not self._stop.is_set():
                ok, frame = self._source.read()
                if not ok:
                    self._stop.wait(.005)
                    continue
                stamp = self._source.timestamp_ms
                with self._condition:
                    self._pending = (frame, stamp)
                    self._condition.notify()
        except Exception as exc:
            with self._condition:
                self._error = exc
                self._condition.notify_all()
        finally:
            self._source.close()

    def read(self):
        with self._condition:
            self._condition.wait_for(lambda: self._pending is not None or
                                     self._stop.is_set() or self._error is not None, timeout=1)
            if self._error:
                raise RuntimeError("Webcam capture failed") from self._error
            if self._stop.is_set() or self._pending is None:
                return False, None
            frame, self.timestamp_ms = self._pending
            self._pending = None
            return True, frame

    def close(self):
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        # Only the capture thread may release VideoCapture while read() is active.
        self._thread.join(timeout=2)


class PiCamera2Source:
    """Raspberry Pi CSI camera with automatic Full-FoV sensor mode selection and async capture."""

    def __init__(
        self,
        *,
        width: int = 640,
        height: int = 480,
        swap_rb: bool = False,
        full_fov: bool = True,
    ) -> None:
        from picamera2 import Picamera2

        self._swap_rb = swap_rb
        self._picam2 = Picamera2()

        sensor_cfg = None
        if full_fov and getattr(self._picam2, "sensor_modes", None):
            # Pick the lowest-res mode that covers the full sensor crop_limits for max FoV + FPS
            modes = self._picam2.sensor_modes
            max_crop_area = max(
                m["crop_limits"][2] * m["crop_limits"][3] for m in modes if "crop_limits" in m
            )
            full_modes = [
                m
                for m in modes
                if "crop_limits" in m
                and m["crop_limits"][2] * m["crop_limits"][3] >= max_crop_area * 0.95
            ]
            if full_modes:
                chosen = min(full_modes, key=lambda m: m["size"][0] * m["size"][1])
                sensor_cfg = {"output_size": chosen["size"]}

        cfg_kwargs: dict = {"main": {"size": (width, height), "format": "RGB888"}}
        if sensor_cfg is not None:
            cfg_kwargs["sensor"] = sensor_cfg

        self._picam2.configure(self._picam2.create_preview_configuration(**cfg_kwargs))
        self._picam2.start()
        time.sleep(1.5)

        self._lock = threading.Lock()
        self._latest_rgb: np.ndarray | None = None
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _capture_loop(self) -> None:
        while self._running:
            raw = self._picam2.capture_array()
            if raw is None:
                continue
            # Picamera2 RGB888 buffer is BGR in OpenCV memory order unless swap_rb is set
            rgb = raw if self._swap_rb else cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            with self._lock:
                self._latest_rgb = rgb

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            frame = self._latest_rgb
        if frame is None:
            return False, None
        return True, frame

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self._picam2.stop()
