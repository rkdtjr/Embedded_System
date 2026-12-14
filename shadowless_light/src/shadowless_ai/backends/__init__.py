from shadowless_ai.backends.base import HandDetection, HandDetectorBackend

__all__ = ["HandDetection", "HandDetectorBackend", "MediaPipeHandBackend"]


def __getattr__(name):
    # Camera-only installations on the Pi don't need a landmarker.
    if name == "MediaPipeHandBackend":
        from shadowless_ai.backends.mediapipe_backend import MediaPipeHandBackend
        return MediaPipeHandBackend
    raise AttributeError(name)
