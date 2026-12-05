from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_recognition, requires_second_face
from facelab import DEFAULT_THRESHOLD, FaceRecognizer, Gallery


@requires_recognition
def test_embedding_is_normalised(detector, sample_image):
    recognizer = FaceRecognizer()
    face = detector.detect(sample_image)[0]
    embedding = recognizer.embed(sample_image, face)
    assert embedding.shape == (128,)
    assert float(np.linalg.norm(embedding)) == pytest.approx(1.0, abs=1e-5)


@requires_recognition
def test_same_face_scores_above_threshold(detector, sample_image):
    import cv2

    recognizer = FaceRecognizer()
    resized = cv2.resize(sample_image, None, fx=0.6, fy=0.6)
    first = recognizer.embed(sample_image, detector.detect(sample_image)[0])
    second = recognizer.embed(resized, detector.detect(resized)[0])
    assert recognizer.similarity(first, second) > DEFAULT_THRESHOLD


@requires_recognition
@requires_second_face
def test_different_people_score_below_threshold(detector, sample_image, second_path):
    import cv2

    recognizer = FaceRecognizer()
    other = cv2.imread(str(second_path), cv2.IMREAD_COLOR)
    first = recognizer.embed(sample_image, detector.detect(sample_image)[0])
    second = recognizer.embed(other, detector.detect(other)[0])
    assert recognizer.similarity(first, second) < DEFAULT_THRESHOLD


def test_gallery_roundtrip(tmp_path):
    gallery = Gallery(tmp_path / "gallery.json")
    assert len(gallery) == 0 and gallery.names() == []
    assert gallery.match(np.ones(128, dtype=np.float32)).matched is False

    rng = np.random.default_rng(0)
    gallery.add("alice", rng.normal(size=128))
    gallery.add("bob", rng.normal(size=128))
    path = gallery.save()
    assert path.is_file()

    reloaded = Gallery(path)
    assert reloaded.names() == ["alice", "bob"]
    assert len(reloaded) == 2

    query = np.asarray(reloaded.identities["alice"][0])
    match = reloaded.match(query)
    assert match.matched and match.name == "alice"
    assert match.similarity == pytest.approx(1.0, abs=1e-4)


def test_gallery_rejects_blank_names_and_unknown_versions(tmp_path):
    gallery = Gallery(tmp_path / "gallery.json")
    with pytest.raises(ValueError):
        gallery.add("   ", np.ones(128, dtype=np.float32))

    broken = tmp_path / "broken.json"
    broken.write_text('{"version": 99, "identities": {}}', encoding="utf-8")
    with pytest.raises(ValueError):
        Gallery(broken)


def test_threshold_controls_matching(tmp_path):
    rng = np.random.default_rng(1)
    gallery = Gallery(tmp_path / "gallery.json", threshold=0.9)
    gallery.add("alice", rng.normal(size=128))
    query = np.asarray(gallery.identities["alice"][0]) + rng.normal(size=128) * 0.3
    strict = gallery.match(query)
    loose = gallery.match(query, threshold=0.0)
    assert strict.matched is False and strict.name is None
    assert loose.matched is True and loose.name == "alice"
