from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_recognition
from facelab import FacePipeline, Gallery, read_image


def test_analyze_reports_emotion_without_a_gallery(sample_path):
    pipeline = FacePipeline(detect_emotion=True, detect_identity=False)
    image, results = pipeline.analyze_file(sample_path)
    assert image.ndim == 3
    assert len(results) == 1
    assert results[0].emotion is not None
    assert results[0].identity is None
    assert pipeline.uses_recognition is False


def test_analysis_serialises(sample_path):
    pipeline = FacePipeline(detect_emotion=True, detect_identity=False)
    _, results = pipeline.analyze_file(sample_path)
    payload = results[0].as_dict(0)
    assert payload["index"] == 0
    assert set(payload["box"]) == {"x", "y", "width", "height"}
    assert payload["emotion"]["label"] in payload["emotion"]["scores"]


@requires_recognition
def test_enrol_then_match(sample_path, tmp_path):
    gallery = Gallery(tmp_path / "gallery.json")
    pipeline = FacePipeline(gallery=gallery, detect_emotion=False, detect_identity=True)
    report = pipeline.enroll("eileen_collins", [sample_path], gallery.path)
    assert report.added == 1 and report.skipped == []
    assert gallery.path.is_file()

    fresh = FacePipeline(gallery=Gallery(gallery.path), detect_emotion=True, detect_identity=True)
    _, results = fresh.analyze_file(sample_path)
    identity = results[0].identity
    assert identity is not None and identity.matched
    assert identity.name == "eileen_collins"
    assert identity.similarity > 0.9


@requires_recognition
def test_unrelated_face_is_reported_unknown(sample_path, second_path, tmp_path):
    gallery = Gallery(tmp_path / "gallery.json")
    pipeline = FacePipeline(gallery=gallery, detect_emotion=False, detect_identity=True)
    pipeline.enroll("eileen_collins", [sample_path], gallery.path)

    fresh = FacePipeline(gallery=Gallery(gallery.path), detect_emotion=False, detect_identity=True)
    _, results = fresh.analyze_file(second_path)
    assert results[0].identity is not None
    assert results[0].identity.matched is False
    assert results[0].identity.name is None


def test_enrol_skips_images_without_faces(blank_image, sample_path, tmp_path):
    import cv2

    blank_path = tmp_path / "blank.png"
    cv2.imwrite(str(blank_path), blank_image)
    gallery = Gallery(tmp_path / "gallery.json")
    pipeline = FacePipeline(gallery=gallery, detect_emotion=False)
    report = pipeline.enroll("nobody", [blank_path], gallery.path)
    assert report.added == 0
    assert report.skipped and "no face" in report.skipped[0][1]
    assert report.as_dict()["added"] == 0


def test_render_keeps_the_frame_size(sample_path):
    pipeline = FacePipeline(detect_emotion=True, detect_identity=False)
    image, results = pipeline.analyze_file(sample_path)
    rendered = pipeline.render(image, results)
    assert rendered.shape == image.shape
    assert not np.array_equal(rendered, image)


def test_read_image_rejects_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_image(tmp_path / "nope.jpg")
