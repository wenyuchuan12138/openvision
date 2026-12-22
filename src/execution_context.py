"""One inference lock across legacy callbacks, API, local UI and notebooks."""
import threading
from contextvars import ContextVar
from functools import wraps

MODEL_LOCK = threading.RLock()
OUTPUT_ROOT = ContextVar('openvision_output_root', default=None)
SMALL_OBJECTS = ContextVar('openvision_small_objects', default=False)
VIDEO_FAST_DETECT = ContextVar('openvision_video_fast_detect', default=False)


def serialized(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        with MODEL_LOCK:
            return function(*args, **kwargs)
    return wrapped
