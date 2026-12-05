"""Filesystem locations for model weights, sample data and the download cache.

Resolution order for a model file (first hit wins):

1. ``$FACELAB_MODEL_DIR`` - an explicit override, also used as the download target
2. the ``models_data`` directory shipped inside the package
3. ``$XDG_CACHE_HOME/facelab/models`` (usually ``~/.cache/facelab/models``)

The two small models (detector and expression recogniser) are bundled with the
package.  The larger face-recognition model is downloaded on demand into the
cache, see ``facelab models --download recognition``.
"""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
BUNDLED_MODEL_DIR = PACKAGE_DIR / "models_data"
DATA_DIR = PACKAGE_DIR / "data"

SAMPLE_FACE = DATA_DIR / "sample_face.jpg"


def _override() -> Path | None:
    value = os.environ.get("FACELAB_MODEL_DIR")
    return Path(value).expanduser() if value else None


def cache_dir() -> Path:
    """Directory used for models that are not shipped with the package."""
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".cache"
    return root / "facelab" / "models"


def download_dir() -> Path:
    """Where ``facelab models --download`` writes files."""
    return _override() or cache_dir()


def model_search_paths() -> list[Path]:
    """Directories searched for model files, in priority order."""
    paths: list[Path] = []
    override = _override()
    if override is not None:
        paths.append(override)
    paths.append(BUNDLED_MODEL_DIR)
    paths.append(cache_dir())
    return paths
