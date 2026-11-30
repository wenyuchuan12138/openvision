"""Reuse the full construction inspection pipeline for one live frame."""
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from src.execution_context import OUTPUT_ROOT


def inspect_frame(frame, threshold):
    from src.recognition_api import RecognitionAPI
    from src.ppe_detector import DEFAULT_PPE_WEIGHTS
    if not DEFAULT_PPE_WEIGHTS.is_file():
        from download_ppe_evaluation import main as prepare_ppe
        prepare_ppe()
    # The existing inspection writes reports. Keep these frame-local and remove
    # them after materializing the result, rather than retaining camera images.
    with TemporaryDirectory(prefix='openvision-camera-') as directory:
        root = Path(directory)
        source = root / 'frame.jpg'
        frame.save(source, format='JPEG', quality=90)
        token = OUTPUT_ROOT.set(str(root / 'reports'))
        try:
            result = RecognitionAPI().run('construction', str(source), threshold=threshold, use_ppe=True)
            if isinstance(result.picture, Image.Image):
                picture = result.picture.copy()
            else:
                with Image.open(result.picture) as image:
                    picture = image.convert('RGB').copy()
            return picture, result.message
        finally:
            OUTPUT_ROOT.reset(token)
