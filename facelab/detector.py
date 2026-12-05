"""Face detection: YuNet, via ``cv2.FaceDetectorYN``.

YuNet returns a box, a confidence score and five landmarks per face.  The
landmarks are what make the rest of the pipeline usable, because both the
expression model and the recognition model expect an aligned crop rather than
a raw rectangle.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import models


@dataclass(frozen=True)
class Face:
    """One detected face."""

    box: tuple[int, int, int, int]  # x, y, width, height in pixels
    score: float
    landmarks: np.ndarray  # (5, 2) float32: right eye, left eye, nose, mouth corners

    @property
    def x(self) -> int:
        return self.box[0]

    @property
    def y(self) -> int:
        return self.box[1]

    @property
    def width(self) -> int:
        return self.box[2]

    @property
    def height(self) -> int:
        return self.box[3]

    @property
    def area(self) -> int:
        return self.width * self.height

    def crop(self, image: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Return the face rectangle, optionally grown by ``margin`` (0-1)."""
        height, width = image.shape[:2]
        pad_x = int(self.width * margin)
        pad_y = int(self.height * margin)
        x0 = max(0, self.x - pad_x)
        y0 = max(0, self.y - pad_y)
        x1 = min(width, self.x + self.width + pad_x)
        y1 = min(height, self.y + self.height + pad_y)
        return image[y0:y1, x0:x1].copy()


def _to_bgr(image: np.ndarray) -> np.ndarray:
    if image is None or not isinstance(image, np.ndarray):
        raise TypeError("expected a numpy array image (BGR or grayscale)")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError(f"unsupported image shape {image.shape}")


class FaceDetector:
    """Thin wrapper around YuNet with sane defaults for still images."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
    ) -> None:
        path = Path(model_path) if model_path is not None else models.ensure("yunet")
        self.score_threshold = score_threshold
        self._detector = cv2.FaceDetectorYN_create(
            str(path), "", (320, 320), score_threshold, nms_threshold, top_k
        )

    def detect(self, image: np.ndarray) -> list[Face]:
        """Detect every face in ``image`` (BGR). Returns faces sorted left to right."""
        frame = _to_bgr(image)
        height, width = frame.shape[:2]
        if height == 0 or width == 0:
            return []
        self._detector.setInputSize((width, height))
        _, raw = self._detector.detect(frame)
        if raw is None:
            return []

        faces: list[Face] = []
        for row in raw:
            x, y, w, h = (int(round(float(value))) for value in row[:4])
            # Clip to the frame so downstream crops never index outside it.
            x0 = max(0, min(x, width - 1))
            y0 = max(0, min(y, height - 1))
            x1 = max(x0 + 1, min(x + w, width))
            y1 = max(y0 + 1, min(y + h, height))
            faces.append(
                Face(
                    box=(x0, y0, x1 - x0, y1 - y0),
                    score=float(row[-1]),
                    landmarks=np.asarray(row[4:14], dtype=np.float32).reshape(5, 2),
                )
            )
        faces.sort(key=lambda face: face.x)
        return faces
