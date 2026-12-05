from __future__ import annotations

import json

from conftest import requires_recognition
from facelab.cli import main


def test_models_lists_every_model(capsys):
    assert main(["models"]) == 0
    out = capsys.readouterr().out
    for key in ("yunet", "emotion", "recognition"):
        assert key in out


def test_info_runs(capsys):
    assert main(["info"]) == 0
    assert "facelab" in capsys.readouterr().out


def test_detect_prints_a_summary(sample_path, capsys):
    assert main(["detect", str(sample_path)]) == 0
    out = capsys.readouterr().out
    assert "1 face" in out
    assert "score" in out


def test_analyze_json_is_machine_readable(sample_path, capsys):
    assert main(["analyze", str(sample_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["image"].endswith("sample_face.jpg")
    assert len(payload["faces"]) == 1
    assert payload["faces"][0]["emotion"]["label"] in payload["faces"][0]["emotion"]["scores"]


def test_analyze_writes_an_annotated_copy(sample_path, tmp_path, capsys):
    target = tmp_path / "annotated.jpg"
    assert main(["analyze", str(sample_path), "-o", str(target)]) == 0
    assert target.is_file() and target.stat().st_size > 0
    assert "wrote" in capsys.readouterr().out


def test_analyze_rejects_a_missing_gallery(sample_path, tmp_path, capsys):
    code = main(["analyze", str(sample_path), "--gallery", str(tmp_path / "missing.json")])
    assert code == 1
    assert "does not exist" in capsys.readouterr().err


def test_analyze_rejects_a_missing_image(tmp_path, capsys):
    assert main(["analyze", str(tmp_path / "nope.jpg")]) == 1
    assert "could not read" in capsys.readouterr().err


@requires_recognition
def test_enroll_then_analyze_through_the_cli(sample_path, tmp_path, capsys):
    gallery = tmp_path / "gallery.json"
    assert main(["enroll", "--name", "eileen", "--gallery", str(gallery), str(sample_path)]) == 0
    capsys.readouterr()

    assert main(["gallery", str(gallery), "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert listing["identities"] == {"eileen": 1}

    assert main(["analyze", str(sample_path), "--gallery", str(gallery), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    identity = payload["faces"][0]["identity"]
    assert identity["matched"] is True and identity["name"] == "eileen"

    assert main(["gallery", str(gallery), "--remove", "eileen"]) == 0
    capsys.readouterr()
    assert main(["gallery", str(gallery), "--remove", "eileen"]) == 1


def test_demo_produces_output(tmp_path, capsys):
    assert main(["demo", "-o", str(tmp_path)]) == 0
    assert (tmp_path / "demo.jpg").is_file()
    assert "stage" in capsys.readouterr().out
