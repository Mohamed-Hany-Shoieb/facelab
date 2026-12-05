"""Facial expression recognition.

Model: Progressive Teacher with a MobileFaceNet backbone (OpenCV Zoo), trained
on RAF-DB, seven classes.  Reported accuracy upstream is 88.27% on RAF-DB; that
number does not transfer to arbitrary photos, see ``docs/limitations.md``.

Input is an aligned 112x112 crop, RGB, scaled to [-1, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import models
from .align import ALIGNED_SIZE, align_face
from .detector import Face

EXPRESSIONS: tuple[str, ...] = (
    "angry",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
    "surprised",
)


@dataclass(frozen=True)
class EmotionResult:
    """Expression label plus the full score distribution."""

    label: str
    confidence: float
    scores: dict[str, float]

    def as_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "scores": {name: round(value, 4) for name, value in self.scores.items()},
        }


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum()


class EmotionRecognizer:
    """Expression classifier over an aligned face crop."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        path = Path(model_path) if model_path is not None else models.ensure("emotion")
        self._net = cv2.dnn.readNet(str(path))

    def predict(self, image: np.ndarray, face: Face) -> EmotionResult:
        """Classify the expression of ``face`` inside ``image`` (BGR)."""
        aligned = align_face(image, face.landmarks, size=ALIGNED_SIZE)
        return self.predict_aligned(aligned)

    def predict_aligned(self, aligned_bgr: np.ndarray) -> EmotionResult:
        """Classify an already aligned 112x112 BGR crop."""
        if aligned_bgr.shape[:2] != (ALIGNED_SIZE, ALIGNED_SIZE):
            aligned_bgr = cv2.resize(
                aligned_bgr, (ALIGNED_SIZE, ALIGNED_SIZE), interpolation=cv2.INTER_LINEAR
            )
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalised = (rgb - 0.5) / 0.5
        blob = cv2.dnn.blobFromImage(normalised)
        self._net.setInput(blob, "data")
        logits = self._net.forward(["label"])[0].reshape(-1)
        scores = _softmax(np.asarray(logits, dtype=np.float64))
        best = int(np.argmax(scores))
        return EmotionResult(
            label=EXPRESSIONS[best],
            confidence=float(scores[best]),
            scores={name: float(value) for name, value in zip(EXPRESSIONS, scores)},
        )


class EmotionSmoother:
    """Exponential moving average of scores, to stop labels flickering in video.

    Video frames are noisy: a single bad frame flips the label and the output
    looks broken even when the model is right most of the time.  Key the
    smoother by a stable track id (or by face index when tracking is absent).
    """

    def __init__(self, alpha: float = 0.5) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self._state: dict[str, np.ndarray] = {}

    def update(self, key: str, result: EmotionResult) -> EmotionResult:
        current = np.array([result.scores[name] for name in EXPRESSIONS], dtype=np.float64)
        previous = self._state.get(key)
        smoothed = current if previous is None else self.alpha * current + (1 - self.alpha) * previous
        self._state[key] = smoothed
        best = int(np.argmax(smoothed))
        return EmotionResult(
            label=EXPRESSIONS[best],
            confidence=float(smoothed[best]),
            scores={name: float(value) for name, value in zip(EXPRESSIONS, smoothed)},
        )

    def reset(self) -> None:
        self._state.clear()
