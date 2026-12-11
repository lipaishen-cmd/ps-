"""Configuration and manifest resolution for the six approved rule baselines."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
_DEFAULT_ARTIFACTS_DIR = _PROJECT_ROOT / "result" / "对比算法"


if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common.paths import ensure_project_paths

ensure_project_paths()

from configs.experiment_protocol import FORMAL_SEED_COUNT
from scope_selector import DEFAULT_SCOPE_MODE, VALID_SCOPE_MODES


# 1. Rule Configuration


@dataclass
class BaselineConfig:
    """Versioned defaults for six-rule offline replay."""

    project_root: str = str(_PROJECT_ROOT)
    comparison_root: str = str(_THIS_DIR)
    artifacts_dir: str = str(_DEFAULT_ARTIFACTS_DIR)
    k_seed: int = 5
    k_scope: int = 8
    delta_k: int = 4
    max_partition_templates: int = 16

    formal_min_completion_rate: float = 1.0
    formal_min_completed_scenarios: Optional[int] = None
    formal_seed_start: int = 1
    formal_seed_count: int = FORMAL_SEED_COUNT

    sheet_name: str = "Sheet1"
    pool_type: str = "Pool_D"
    formal_mode: bool = True
    scope_mode: str = DEFAULT_SCOPE_MODE
    create_output_dirs: bool = True

    def __post_init__(self) -> None:
        if self.k_seed <= 0 or self.k_scope < self.k_seed:
            raise ValueError("正式主设置要求 1 <= k_seed <= k_scope。")
        if self.delta_k <= 0:
            raise ValueError("delta_k 必须为正整数。")
        if self.scope_mode not in VALID_SCOPE_MODES:
            raise ValueError(f"未知 scope_mode={self.scope_mode!r}；允许值 {VALID_SCOPE_MODES}。")
        if not 1 <= self.max_partition_templates <= 16:
            raise ValueError("分批模板候选上限必须位于 1..16。")
        if not 0.0 < float(self.formal_min_completion_rate) <= 1.0:
            raise ValueError("formal_min_completion_rate 必须位于 (0, 1]。")
        if self.formal_min_completed_scenarios is not None and int(self.formal_min_completed_scenarios) <= 0:
            raise ValueError("formal_min_completed_scenarios 必须为正整数或 None。")
        if self.formal_seed_start <= 0 or self.formal_seed_count <= 0:
            raise ValueError("正式种子起点与数量必须为正整数。")
        if self.create_output_dirs:
            os.makedirs(self.artifacts_dir, exist_ok=True)

    def audit_dict(self) -> Dict[str, Any]:
        """Return the complete JSON-serializable effective configuration."""
        return {
            key: value
            for key, value in vars(self).items()
            if not key.startswith("_")
            and isinstance(value, (int, float, str, bool, list, dict, tuple, type(None)))
        }

    def config_sha256(self) -> str:
        """Hash the effective configuration for checkpoints and result provenance."""
        payload = json.dumps(
            self.audit_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
