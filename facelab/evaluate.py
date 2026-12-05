"""Measure recognition accuracy on your own data.

A pipeline that runs is not the same as a pipeline that is right.  This module
does the smallest honest experiment: for every identity in a directory tree,
enrol all but one photo, use the remaining photo as a probe, and report how
often the probe lands on the right identity, at a range of thresholds.

Layout expected::

    data/people/
        alice/  01.jpg 02.jpg 03.jpg
        bob/    01.jpg 02.jpg
        ...

Two numbers matter more than the headline accuracy:

* mean genuine similarity - how close two photos of the same person are
* mean impostor similarity - how close the best wrong match is

If those two overlap, no threshold will separate them, and the honest fix is
better photos (front-facing, even light), not a different threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .detector import FaceDetector
from .pipeline import read_image
from .recognizer import FaceRecognizer

DEFAULT_THRESHOLD_GRID: tuple[float, ...] = (0.2, 0.28, 0.363, 0.45, 0.55)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Probe:
    identity: str
    predicted: str | None
    similarity: float
    impostor_similarity: float

    @property
    def correct(self) -> bool:
        return self.predicted == self.identity

    def as_dict(self) -> dict[str, object]:
        return {
            "identity": self.identity,
            "predicted": self.predicted,
            "similarity": round(self.similarity, 4),
            "impostor_similarity": round(self.impostor_similarity, 4),
            "correct": self.correct,
        }


@dataclass
class EvaluationReport:
    root: str
    identities: list[str] = field(default_factory=list)
    enrolled: int = 0
    probes: list[Probe] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        if not self.probes:
            return 0.0
        return sum(probe.correct for probe in self.probes) / len(self.probes)

    @property
    def mean_genuine(self) -> float:
        values = [probe.similarity for probe in self.probes if probe.correct]
        return float(np.mean(values)) if values else 0.0

    @property
    def mean_impostor(self) -> float:
        values = [probe.impostor_similarity for probe in self.probes]
        return float(np.mean(values)) if values else 0.0

    def at_threshold(self, threshold: float) -> float:
        """Share of probes that are both correct and above ``threshold``."""
        if not self.probes:
            return 0.0
        hits = sum(probe.correct and probe.similarity >= threshold for probe in self.probes)
        return hits / len(self.probes)

    def threshold_table(
        self, grid: tuple[float, ...] = DEFAULT_THRESHOLD_GRID
    ) -> list[dict[str, float]]:
        return [
            {"threshold": threshold, "accuracy": round(self.at_threshold(threshold), 4)}
            for threshold in grid
        ]

    def as_dict(self, grid: tuple[float, ...] = DEFAULT_THRESHOLD_GRID) -> dict[str, object]:
        return {
            "root": self.root,
            "identities": self.identities,
            "enrolled_embeddings": self.enrolled,
            "probes": len(self.probes),
            "accuracy": round(self.accuracy, 4),
            "mean_genuine_similarity": round(self.mean_genuine, 4),
            "mean_impostor_similarity": round(self.mean_impostor, 4),
            "by_threshold": self.threshold_table(grid),
            "probe_details": [probe.as_dict() for probe in self.probes],
        }


def evaluate_directory(
    root: str | Path,
    recognizer: FaceRecognizer | None = None,
    detector: FaceDetector | None = None,
) -> EvaluationReport:
    """Leave-one-out identification accuracy over ``root/<identity>/<images>``.

    Every photo is used as a probe once, matched against every *other* photo of
    the same person plus all photos of everyone else. An identity with a single
    photo cannot be probed (there is nothing left to enrol) and is skipped.
    """
    directory = Path(root)
    if not directory.is_dir():
        raise FileNotFoundError(f"{directory} is not a directory")

    detector = detector or FaceDetector()
    recognizer = recognizer or FaceRecognizer()
    report = EvaluationReport(root=str(directory))

    embeddings: dict[str, list[np.ndarray]] = {}
    for person in sorted(path for path in directory.iterdir() if path.is_dir()):
        images = sorted(
            path for path in person.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
        )
        vectors = []
        for path in images:
            embedding = _embed_one(recognizer, detector, path)
            if embedding is not None:
                vectors.append(embedding)
        if not vectors:
            continue
        embeddings[person.name] = vectors
        report.identities.append(person.name)
        report.enrolled += len(vectors)

    for identity, vectors in embeddings.items():
        if len(vectors) < 2:
            continue  # nothing to enrol once the probe is removed
        for index, query in enumerate(vectors):
            scores: dict[str, float] = {}
            for name, others in embeddings.items():
                pool = [
                    vector
                    for position, vector in enumerate(others)
                    if not (name == identity and position == index)
                ]
                if pool:
                    scores[name] = float(np.max(np.asarray(pool) @ query))
            if not scores:
                continue
            predicted = max(scores, key=lambda key: scores[key])
            impostor = max(
                (score for name, score in scores.items() if name != identity), default=0.0
            )
            report.probes.append(
                Probe(
                    identity=identity,
                    predicted=predicted,
                    similarity=scores[predicted],
                    impostor_similarity=impostor,
                )
            )
    return report


def _embed_one(
    recognizer: FaceRecognizer, detector: FaceDetector, path: Path
) -> np.ndarray | None:
    try:
        image = read_image(path)
    except FileNotFoundError:
        return None
    faces = detector.detect(image)
    if not faces:
        return None
    face = max(faces, key=lambda item: item.area)
    return recognizer.embed(image, face)
