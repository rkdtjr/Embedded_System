from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(slots=True)
class HandDetection:
    bbox_xyxy: np.ndarray
    score: float
    landmarks_px: np.ndarray | None = None
    landmarks_conf: np.ndarray | None = None
    world_landmarks: np.ndarray | None = None
    handedness: str | None = None
    source_tag: str = ""


class HandDetectorBackend(Protocol):
    name: str

    def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]: ...

    def close(self) -> None: ...
