from __future__ import annotations

import numpy as np
import pytest

from facelab import FaceDetector


def test_detects_the_face_in_the_sample_image(detector, sample_image):
    faces = detector.detect(sample_image)
    assert len(faces) == 1
    face = faces[0]
    assert face.score > 0.6
    assert 40 < face.width < sample_image.shape[1]
    assert 40 < face.height < sample_image.shape[0]


def test_box_and_landmarks_stay_inside_the_frame(detector, sample_image):
    height, width = sample_image.shape[:2]
    for face in detector.detect(sample_image):
        x, y, w, h = face.box
        assert 0 <= x < width and 0 <= y < height
        assert x + w <= width and y + h <= height
        assert face.landmarks.shape == (5, 2)
        assert (face.landmarks[:, 0] >= 0).all() and (face.landmarks[:, 0] < width).all()
        assert (face.landmarks[:, 1] >= 0).all() and (face.landmarks[:, 1] < height).all()


def test_grayscale_input_is_accepted(detector, sample_image):
    import cv2

    grey = cv2.cvtColor(sample_image, cv2.COLOR_BGR2GRAY)
    assert len(detector.detect(grey)) == 1


def test_blank_image_has_no_faces(detector, blank_image):
    assert detector.detect(blank_image) == []


def test_bad_input_raises(detector):
    with pytest.raises(TypeError):
        detector.detect(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        detector.detect(np.zeros((10, 10, 7), dtype=np.uint8))


def test_crop_respects_margin_and_frame(detector, sample_image):
    face = detector.detect(sample_image)[0]
    tight = face.crop(sample_image)
    loose = face.crop(sample_image, margin=0.3)
    assert tight.shape[0] == face.height and tight.shape[1] == face.width
    assert loose.shape[0] > tight.shape[0] and loose.shape[1] > tight.shape[1]
