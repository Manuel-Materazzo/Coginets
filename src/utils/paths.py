import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def get_target_dir() -> Path:
    """
    Directory where artifacts are saved to and loaded from: COGINETS_TARGET_DIR if set, else <repo root>/target.
    """
    override = os.environ.get('COGINETS_TARGET_DIR')
    return Path(override) if override else _REPO_ROOT / 'target'
