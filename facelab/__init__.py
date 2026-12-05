"""facelab - face detection, recognition and expression recognition on OpenCV.

The public surface is small on purpose::

    from facelab import FacePipeline, Gallery

    pipeline = FacePipeline(gallery=Gallery("gallery.json"))
    image, results = pipeline.analyze_file("photo.jpg")
    for result in results:
        print(result.identity, result.emotion)
"""

from __future__ import annotations

from .align import ALIGNED_SIZE, align_face
from .detector import Face, FaceDetector
from .emotion import EXPRESSIONS, EmotionRecognizer, EmotionResult, EmotionSmoother
from .evaluate import EvaluationReport, evaluate_directory
from .models import ModelNotFoundError
from .pipeline import EnrollmentReport, FaceAnalysis, FacePipeline, read_image
from .recognizer import DEFAULT_THRESHOLD, FaceRecognizer, Gallery, Match

__version__ = "0.1.0"

__all__ = [
    "ALIGNED_SIZE",
    "DEFAULT_THRESHOLD",
    "EXPRESSIONS",
    "EmotionRecognizer",
    "EmotionResult",
    "EmotionSmoother",
    "EnrollmentReport",
    "EvaluationReport",
    "Face",
    "FaceAnalysis",
    "FaceDetector",
    "FacePipeline",
    "FaceRecognizer",
    "Gallery",
    "Match",
    "ModelNotFoundError",
    "__version__",
    "align_face",
    "evaluate_directory",
    "read_image",
]
