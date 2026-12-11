"""Canonical workspace paths and idempotent sys.path registration."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence, Union

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = PROJECT_ROOT / "agent"
ENVIRONMENT_DIR = PROJECT_ROOT / "environment"
DATA_DIR = PROJECT_ROOT / "data"
RESULT_DIR = PROJECT_ROOT / "result"
CONFIGS_DIR = PROJECT_ROOT / "configs"


def ensure_project_paths(extra_dirs: Sequence[Union[str, Path]] = ()) -> Path:
    """Idempotently register project root, agent, environment, and any extra directories."""
    for directory in (PROJECT_ROOT, AGENT_DIR, ENVIRONMENT_DIR, *extra_dirs):
        path_str = str(directory)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
    return PROJECT_ROOT
