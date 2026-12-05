"""The three stages wired together.

    image -> detect -> align -> expression
                            -> embedding -> gallery match

Each stage is optional and independently replaceable.  Components load lazily,
so ``facelab detect`` never pays for the expression model and recognition never
loads unless you point the pipeline at a gallery.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .detector import Face, FaceDetector
from .emotion import EmotionResult, EmotionRecognizer, EmotionSmoother
from .recognizer import DEFAULT_THRESHOLD, FaceRecognizer, Gallery, Match
from .viz import annotate


@dataclass
class FaceAnalysis:
    """Everything the pipeline knows about one face."""

    face: Face
    emotion: EmotionResult | None = None
    identity: Match | None = None

    def as_dict(self, index: int | None = None) -> dict[str, object]:
        payload: dict[str, object] = {
            "box": {
                "x": self.face.x,
                "y": self.face.y,
                "width": self.face.width,
                "height": self.face.height,
            },
            "detection_score": round(self.face.score, 4),
            "landmarks": [[round(float(x), 1), round(float(y), 1)] for x, y in self.face.landmarks],
        }
        if index is not None:
            payload["index"] = index
        if self.emotion is not None:
            payload["emotion"] = self.emotion.as_dict()
        if self.identity is not None:
            payload["identity"] = self.identity.as_dict()
        return payload


@dataclass
class EnrollmentReport:
    name: str
    added: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "added": self.added,
            "skipped": [{"file": path, "reason": reason} for path, reason in self.skipped],
        }


def read_image(path: str | Path) -> np.ndarray:
    """Read an image or raise a clear error."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read an image from {path}")
    return image


class FacePipeline:
    """Detection, expression recognition and optional identification."""

    def __init__(
        self,
        gallery: Gallery | None = None,
        score_threshold: float = 0.6,
        detect_emotion: bool = True,
        detect_identity: bool = True,
        recognition_threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        self.gallery = gallery
        self.score_threshold = score_threshold
        self.detect_emotion = detect_emotion
        self.detect_identity = detect_identity
        self.recognition_threshold = recognition_threshold
        self._detector: FaceDetector | None = None
        self._emotion: EmotionRecognizer | None = None
        self._recognizer: FaceRecognizer | None = None
        self._smoother: EmotionSmoother | None = None

    # -- lazy components ------------------------------------------------
    @property
    def detector(self) -> FaceDetector:
        if self._detector is None:
            self._detector = FaceDetector(score_threshold=self.score_threshold)
        return self._detector

    @property
    def emotion(self) -> EmotionRecognizer:
        if self._emotion is None:
            self._emotion = EmotionRecognizer()
        return self._emotion

    @property
    def recognizer(self) -> FaceRecognizer:
        if self._recognizer is None:
            self._recognizer = FaceRecognizer(threshold=self.recognition_threshold)
        return self._recognizer

    @property
    def smoother(self) -> EmotionSmoother:
        if self._smoother is None:
            self._smoother = EmotionSmoother()
        return self._smoother

    @property
    def uses_recognition(self) -> bool:
        return self.detect_identity and self.gallery is not None and len(self.gallery) > 0

    # -- work -----------------------------------------------------------
    def analyze(self, image: np.ndarray, smooth: bool = False) -> list[FaceAnalysis]:
        """Run the whole chain on one BGR image."""
        results: list[FaceAnalysis] = []
        for index, face in enumerate(self.detector.detect(image)):
            analysis = FaceAnalysis(face=face)
            if self.detect_emotion:
                emotion = self.emotion.predict(image, face)
                analysis.emotion = self.smoother.update(str(index), emotion) if smooth else emotion
            if self.uses_recognition:
                embedding = self.recognizer.embed(image, face)
                analysis.identity = self.gallery.match(embedding, self.recognition_threshold)  # type: ignore[union-attr]
            results.append(analysis)
        return results

    def analyze_file(self, path: str | Path, smooth: bool = False) -> tuple[np.ndarray, list[FaceAnalysis]]:
        image = read_image(path)
        return image, self.analyze(image, smooth=smooth)

    def render(self, image: np.ndarray, results: list[FaceAnalysis]) -> np.ndarray:
        return annotate(
            image,
            results,
            show_identity=self.uses_recognition,
            show_emotion=self.detect_emotion,
        )

    def enroll(self, name: str, paths: list[str | Path], gallery_path: str | Path | None = None) -> EnrollmentReport:
        """Add every usable face found in ``paths`` to the gallery under ``name``."""
        gallery = self.gallery
        if gallery is None:
            gallery = Gallery(gallery_path or "gallery.json", threshold=self.recognition_threshold)
            self.gallery = gallery

        report = EnrollmentReport(name=name)
        for path in paths:
            try:
                image = read_image(path)
            except FileNotFoundError as exc:
                report.skipped.append((str(path), str(exc)))
                continue
            faces = self.detector.detect(image)
            if not faces:
                report.skipped.append((str(path), "no face detected"))
                continue
            face = max(faces, key=lambda item: item.area)
            embedding = self.recognizer.embed(image, face)
            gallery.add(name, embedding)
            report.added += 1
            if len(faces) > 1:
                report.skipped.append(
                    (str(path), f"{len(faces)} faces found, enrolled the largest")
                )
        if report.added:
            gallery.save()
        return report
