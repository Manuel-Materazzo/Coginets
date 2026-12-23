"""
Manifest of the saved artifacts: library versions and a SHA-256 per file, so that the inference API can detect
artifacts that were changed or replaced, or built with other versions.
"""
import hashlib
import json
import logging
import platform
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from src.utils.paths import get_target_dir

MANIFEST_FILE = 'manifest.json'
ARTIFACT_FILES = ('model.pkl', 'preprocessor.pkl', 'pipeline.pkl', 'data-model.json')
_LIBRARIES = ('pandas', 'numpy', 'scikit-learn', 'xgboost', 'lightgbm', 'catboost', 'torch', 'pytorch-tabnet')

_logger = logging.getLogger(__name__)


class ArtifactMismatchError(RuntimeError):
    """The artifacts on disk are not the ones listed in the manifest."""


def _current_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {'python': platform.python_version()}
    for library in _LIBRARIES:
        try:
            versions[library] = version(library)
        except PackageNotFoundError:
            versions[library] = None
    return versions


def _sha256(path: Path) -> str:
    with open(path, 'rb') as file:
        return hashlib.sha256(file.read()).hexdigest()


def save_manifest() -> None:
    """
    Writes manifest.json for the artifacts in the target directory. Call it after all of them are saved.
    """
    target_dir = get_target_dir()
    manifest = {
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'versions': _current_versions(),
        'artifacts': {name: _sha256(target_dir / name) for name in ARTIFACT_FILES},
    }

    with open(target_dir / MANIFEST_FILE, 'w') as file:
        json.dump(manifest, file, indent=4)


def verify_manifest(target_dir: Path) -> dict | None:
    """
    Checks the artifacts in target_dir against its manifest, before they are loaded. Version differences and a
    missing manifest only log a warning.
    :return: the manifest, or None if there is none.
    :raises ArtifactMismatchError: if an artifact is missing, not listed, or its hash differs.
    """
    path = target_dir / MANIFEST_FILE
    if not path.exists():
        _logger.warning(f"No {MANIFEST_FILE} in {target_dir}, loading the artifacts without verifying them")
        return None

    with open(path, 'r') as file:
        manifest = json.load(file)

    mismatched = [name for name in ARTIFACT_FILES
                  if not (target_dir / name).is_file() or manifest['artifacts'].get(name) != _sha256(target_dir / name)]
    if mismatched:
        raise ArtifactMismatchError(f"Artifacts in {target_dir} don't match {MANIFEST_FILE}: {', '.join(mismatched)}. "
                                    f"Train again, or call save_manifest() if you saved them yourself.")

    for name, current in _current_versions().items():
        saved = manifest['versions'].get(name)
        if saved != current:
            _logger.warning(f"Artifacts were saved with {name} {saved}, but {current} is installed")

    return manifest
