"""Registry of the ONNX models the pipeline needs, and their downloader.

Every model here is a third-party pretrained network from OpenCV Zoo.  Nothing
in this project trains or fine-tunes a model; the value added is the pipeline
around them, the evaluation harness and the documentation of where the chain
breaks.  Licences are listed per model and repeated in ``MODELS.md``.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import config

_ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"


class ModelNotFoundError(FileNotFoundError):
    """A required model file is neither bundled nor present in the cache."""


@dataclass(frozen=True)
class ModelSpec:
    key: str
    filename: str
    url: str
    sha256: str
    size_mb: float
    license: str
    description: str


MODELS: dict[str, ModelSpec] = {
    "yunet": ModelSpec(
        key="yunet",
        filename="face_detection_yunet_2023mar.onnx",
        url=f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        size_mb=0.23,
        license="MIT",
        description="YuNet face detector (boxes, 5 landmarks, confidence)",
    ),
    "emotion": ModelSpec(
        key="emotion",
        filename="facial_expression_recognition_mobilefacenet_2022july.onnx",
        url=(
            f"{_ZOO}/facial_expression_recognition/"
            "facial_expression_recognition_mobilefacenet_2022july.onnx"
        ),
        sha256="4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9",
        size_mb=4.79,
        license="Apache-2.0",
        description="Progressive Teacher / MobileFaceNet, 7 expressions, RAF-DB",
    ),
    "recognition": ModelSpec(
        key="recognition",
        filename="face_recognition_sface_2021dec.onnx",
        url=f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        size_mb=38.7,
        license="Apache-2.0",
        description="SFace embeddings (128-d) for face recognition",
    ),
}


def spec(key: str) -> ModelSpec:
    try:
        return MODELS[key]
    except KeyError:
        raise KeyError(
            f"unknown model {key!r}; available: {', '.join(sorted(MODELS))}"
        ) from None


def is_bundled(key: str) -> bool:
    return (config.BUNDLED_MODEL_DIR / spec(key).filename).exists()


def path_for(key: str) -> Path | None:
    """Return the first existing copy of the model, or ``None``."""
    filename = spec(key).filename
    for directory in config.model_search_paths():
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    return None


def ensure(key: str) -> Path:
    """Return the path to a model, raising a helpful error if it is missing."""
    found = path_for(key)
    if found is not None:
        return found
    item = spec(key)
    raise ModelNotFoundError(
        f"model {key!r} ({item.filename}, {item.size_mb:g} MB) is not available.\n"
        f"Download it with:  facelab models --download {key}"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _report(key: str, done: int, total: int) -> None:
    if not sys.stderr.isatty():
        return
    total = total or 1
    width = 30
    filled = int(width * done / total)
    sys.stderr.write(
        f"\r  {key}: [{'#' * filled}{'.' * (width - filled)}] {done / 1e6:6.1f} MB"
    )
    sys.stderr.flush()


def download(key: str, force: bool = False, quiet: bool = False) -> Path:
    """Download one model into :func:`config.download_dir` and verify its hash."""
    item = spec(key)
    target_dir = config.download_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / item.filename

    if target.is_file() and not force:
        if _sha256(target) == item.sha256:
            if not quiet:
                print(f"{key}: already present at {target}")
            return target
        if not quiet:
            print(f"{key}: checksum mismatch, re-downloading")

    partial = target.with_suffix(target.suffix + ".part")
    if not quiet:
        print(f"{key}: downloading {item.size_mb:g} MB from {item.url}")
    try:
        with urllib.request.urlopen(item.url, timeout=60) as response, partial.open("wb") as out:
            total = int(response.headers.get("content-length") or 0)
            done = 0
            while True:
                chunk = response.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                _report(key, done, total)
    except (urllib.error.URLError, TimeoutError) as exc:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"could not download {key} from {item.url}: {exc}") from exc
    if sys.stderr.isatty():
        sys.stderr.write("\n")

    digest = _sha256(partial)
    if digest != item.sha256:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"checksum mismatch for {key}: expected {item.sha256}, got {digest}"
        )
    shutil.move(str(partial), str(target))
    if not quiet:
        print(f"{key}: saved to {target}")
    return target


def status() -> list[dict[str, object]]:
    """Where each model currently resolves from, for ``facelab info``."""
    rows: list[dict[str, object]] = []
    for key in ("yunet", "emotion", "recognition"):
        item = spec(key)
        found = path_for(key)
        rows.append(
            {
                "key": key,
                "filename": item.filename,
                "size_mb": item.size_mb,
                "license": item.license,
                "bundled": is_bundled(key),
                "path": str(found) if found else None,
            }
        )
    return rows
