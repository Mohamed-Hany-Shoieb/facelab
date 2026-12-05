from __future__ import annotations

import cv2
import pytest

from conftest import requires_recognition, requires_second_face
from facelab import evaluate_directory


@requires_recognition
@requires_second_face
def test_leave_one_out_separates_two_identities(sample_image, second_path, tmp_path):
    people = tmp_path / "people"
    other = cv2.imread(str(second_path), cv2.IMREAD_COLOR)
    variants = {
        "eileen": [sample_image, cv2.resize(sample_image, None, fx=0.8, fy=0.8)],
        "barack": [other, cv2.resize(other, None, fx=0.8, fy=0.8)],
    }
    for name, images in variants.items():
        folder = people / name
        folder.mkdir(parents=True)
        for index, image in enumerate(images):
            cv2.imwrite(str(folder / f"{index}.jpg"), image)

    report = evaluate_directory(people)
    assert report.identities == ["barack", "eileen"]
    assert len(report.probes) == 4
    assert report.accuracy == 1.0
    assert report.mean_genuine > report.mean_impostor
    assert report.as_dict()["by_threshold"][0]["threshold"] == pytest.approx(0.2)


def test_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        evaluate_directory(tmp_path / "nope")
