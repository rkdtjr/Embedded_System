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
    source_tag: str = ""
    # Image-plane depth of each landmark in pixels (MediaPipe z scaled like x).
    landmarks_z: np.ndarray | None = None
    # Repeated from an earlier frame by PostProcessor to bridge a short gap.
    hold: bool = False


class HandDetectorBackend(Protocol):
    @property
    def name(self) -> str: ...

    def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]: ...

    def close(self) -> None: ...
