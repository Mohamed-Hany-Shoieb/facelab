from __future__ import annotations

import pytest

from facelab import EXPRESSIONS, EmotionResult, EmotionSmoother
from facelab.align import ALIGNED_SIZE, align_face


def test_scores_are_a_distribution(emotion_model, detector, sample_image):
    face = detector.detect(sample_image)[0]
    result = emotion_model.predict(sample_image, face)
    assert result.label in EXPRESSIONS
    assert set(result.scores) == set(EXPRESSIONS)
    assert sum(result.scores.values()) == pytest.approx(1.0, abs=1e-6)
    assert result.confidence == pytest.approx(max(result.scores.values()))
    assert result.scores[result.label] == pytest.approx(result.confidence)


def test_sample_portrait_reads_as_happy(emotion_model, detector, sample_image):
    """Regression check: the bundled sample is a smiling portrait."""
    face = detector.detect(sample_image)[0]
    assert emotion_model.predict(sample_image, face).label == "happy"


def test_alignment_produces_the_expected_crop(detector, sample_image):
    face = detector.detect(sample_image)[0]
    aligned = align_face(sample_image, face.landmarks)
    assert aligned.shape == (ALIGNED_SIZE, ALIGNED_SIZE, 3)
    assert aligned.std() > 5  # not a flat patch


def test_predict_aligned_matches_predict(emotion_model, detector, sample_image):
    face = detector.detect(sample_image)[0]
    aligned = align_face(sample_image, face.landmarks)
    assert emotion_model.predict_aligned(aligned).label == emotion_model.predict(
        sample_image, face
    ).label


def test_smoother_moves_towards_the_new_scores():
    smoother = EmotionSmoother(alpha=0.5)
    happy = EmotionResult(
        "happy", 0.9, {name: 0.9 if name == "happy" else 0.1 / 6 for name in EXPRESSIONS}
    )
    sad = EmotionResult(
        "sad", 0.9, {name: 0.9 if name == "sad" else 0.1 / 6 for name in EXPRESSIONS}
    )
    first = smoother.update("face-1", happy)
    assert first.label == "happy"
    blended = smoother.update("face-1", sad)
    assert 0.1 < blended.scores["happy"] < 0.9
    assert blended.scores["sad"] > 0.1
    smoother.reset()
    assert smoother.update("face-1", sad).label == "sad"


def test_smoother_rejects_bad_alpha():
    with pytest.raises(ValueError):
        EmotionSmoother(alpha=0.0)
