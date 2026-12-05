"""Face recognition: SFace embeddings plus a small JSON gallery.

The model maps an aligned 112x112 crop to a 128-d embedding.  Two crops of the
same person land close together in that space; two different people do not.
Recognition is then a nearest-neighbour lookup over a gallery you build with
``facelab enroll`` - there is no classifier to train and no per-person
retraining when a new identity is added.

The 0.363 cosine threshold is the one OpenCV publishes for this model.  It is a
starting point, not a law: on your own data, sweep it (see ``docs/evaluation.md``)
and accept that a lower threshold buys recall at the cost of false matches.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import models
from .detector import Face

EMBEDDING_SIZE = 128
DEFAULT_THRESHOLD = 0.363
GALLERY_VERSION = 1


@dataclass(frozen=True)
class Match:
    """Result of comparing one embedding against a gallery."""

    name: str | None
    similarity: float
    matched: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "similarity": round(self.similarity, 4),
            "matched": self.matched,
        }


def _normalise(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


class FaceRecognizer:
    """SFace embedding extractor."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        path = Path(model_path) if model_path is not None else models.ensure("recognition")
        self._model = cv2.FaceRecognizerSF_create(str(path), "")
        self.threshold = threshold

    def embed(self, image: np.ndarray, face: Face) -> np.ndarray:
        """Return the L2-normalised 128-d embedding of ``face`` in ``image``."""
        row = np.concatenate(
            [
                np.asarray(face.box, dtype=np.float32),
                np.asarray(face.landmarks, dtype=np.float32).reshape(-1),
                np.asarray([face.score], dtype=np.float32),
            ]
        )
        aligned = self._model.alignCrop(image, row)
        return _normalise(self._model.feature(aligned))

    @staticmethod
    def similarity(left: np.ndarray, right: np.ndarray) -> float:
        """Cosine similarity between two embeddings."""
        return float(np.dot(_normalise(left), _normalise(right)))

    def match(
        self, embedding: np.ndarray, gallery: "Gallery", threshold: float | None = None
    ) -> Match:
        return gallery.match(embedding, self.threshold if threshold is None else threshold)


class Gallery:
    """Named embeddings on disk.

    The file is plain JSON on purpose: it diffs, it merges, and you can read it
    without the library.  Each identity holds every embedding you enrolled, and
    matching takes the best score across all of them, so two or three photos per
    person (front, slight angle, different light) is worth more than one.
    """

    def __init__(self, path: str | Path, threshold: float = DEFAULT_THRESHOLD) -> None:
        self.path = Path(path)
        self.threshold = threshold
        self._identities: dict[str, list[np.ndarray]] = {}
        if self.path.is_file():
            self._load()

    # -- construction ---------------------------------------------------
    @property
    def identities(self) -> dict[str, list[np.ndarray]]:
        return self._identities

    def names(self) -> list[str]:
        return sorted(self._identities)

    def count(self, name: str) -> int:
        return len(self._identities.get(name, []))

    def __len__(self) -> int:
        return sum(len(items) for items in self._identities.values())

    def __contains__(self, name: object) -> bool:
        return name in self._identities

    def add(self, name: str, embedding: np.ndarray) -> int:
        """Add one embedding under ``name``. Returns how many it now holds."""
        if not name or not name.strip():
            raise ValueError("identity name must not be empty")
        self._identities.setdefault(name.strip(), []).append(_normalise(embedding))
        return len(self._identities[name.strip()])

    def remove(self, name: str) -> bool:
        return self._identities.pop(name, None) is not None

    # -- matching -------------------------------------------------------
    def match(self, embedding: np.ndarray, threshold: float | None = None) -> Match:
        """Nearest identity above the threshold, else an unmatched result."""
        limit = self.threshold if threshold is None else threshold
        query = _normalise(embedding)
        best_name: str | None = None
        best_score = -1.0
        for name, items in self._identities.items():
            if not items:
                continue
            scores = np.asarray(items) @ query
            score = float(scores.max())
            if score > best_score:
                best_score, best_name = score, name
        if best_name is None:
            return Match(name=None, similarity=0.0, matched=False)
        matched = best_score >= limit
        return Match(
            name=best_name if matched else None,
            similarity=best_score,
            matched=matched,
        )

    # -- persistence ----------------------------------------------------
    def to_dict(self) -> dict[str, object]:
        return {
            "version": GALLERY_VERSION,
            "model": "sface-2021dec",
            "threshold": self.threshold,
            "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "identities": {
                name: {
                    "embeddings": [[round(float(value), 6) for value in vector] for vector in items]
                }
                for name, items in sorted(self._identities.items())
            },
        }

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path is not None else self.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    def _load(self) -> None:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        version = raw.get("version")
        if version != GALLERY_VERSION:
            raise ValueError(
                f"unsupported gallery version {version!r} in {self.path} "
                f"(this build reads version {GALLERY_VERSION})"
            )
        if "threshold" in raw:
            self.threshold = float(raw["threshold"])
        identities = raw.get("identities", {})
        for name, payload in identities.items():
            vectors = payload.get("embeddings", []) if isinstance(payload, dict) else payload
            self._identities[name] = [
                _normalise(np.asarray(vector, dtype=np.float32)) for vector in vectors
            ]
