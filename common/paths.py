"""Canonical workspace paths and idempotent sys.path registration."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = PROJECT_ROOT / "agent"
ENVIRONMENT_DIR = PROJECT_ROOT / "environment"
DATA_DIR = PROJECT_ROOT / "data"
RESULT_DIR = PROJECT_ROOT / "result"
CONFIGS_DIR = PROJECT_ROOT / "configs"


def ensure_project_paths() -> Path:
    """Idempotently register project root, agent, and environment directories."""
    for directory in (PROJECT_ROOT, AGENT_DIR, ENVIRONMENT_DIR):
        path_str = str(directory)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
    return PROJECT_ROOT
