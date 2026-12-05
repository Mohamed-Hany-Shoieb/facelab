"""Shared fixtures. Run with ``python -m pytest`` from the repository root."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from facelab import config, models  # noqa: E402

SECOND_FACE = config.PROJECT_ROOT / "examples" / "obama_portrait.jpg"

requires_recognition = pytest.mark.skipif(
    models.path_for("recognition") is None,
    reason="recognition model not downloaded (facelab models --download recognition)",
)
requires_second_face = pytest.mark.skipif(
    not SECOND_FACE.is_file(), reason="second example face not available"
)


@pytest.fixture(scope="session")
def sample_path() -> Path:
    assert config.SAMPLE_FACE.is_file(), "bundled sample image is missing"
    return config.SAMPLE_FACE


@pytest.fixture(scope="session")
def second_path() -> Path:
    return SECOND_FACE


@pytest.fixture(scope="session")
def sample_image(sample_path: Path) -> np.ndarray:
    import cv2

    image = cv2.imread(str(sample_path), cv2.IMREAD_COLOR)
    assert image is not None
    return image


@pytest.fixture()
def blank_image() -> np.ndarray:
    return np.full((240, 320, 3), 128, dtype=np.uint8)


@pytest.fixture(scope="session")
def detector():
    from facelab import FaceDetector

    return FaceDetector()


@pytest.fixture(scope="session")
def emotion_model():
    from facelab import EmotionRecognizer

    return EmotionRecognizer()
