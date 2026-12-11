"""Shared configuration and checkpoint loading helpers for table generation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.io_utils import sha256_file
from common.paths import ensure_project_paths

ensure_project_paths()
if str(ROOT / "experiments" / "ablations" / "single_actor") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments" / "ablations" / "single_actor"))

from data_models import POOL_D
from experiments.ablations.single_actor.train_single_actor import load_single_actor_trainer
from hppo_trainer import HPPOTrainer


def load_table_config(path: Optional[str] = None) -> Tuple[Dict[str, Any], str]:
    """Load ``configs/paper_tables.json`` and return ``(config_dict, sha256)``."""
    cfg_path = Path(path) if path else ROOT / "configs" / "paper_tables.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    if cfg.get("schema") != "paper_tables_v1":
        raise ValueError("Paper tables configuration schema must be paper_tables_v1.")
    digest = sha256_file(cfg_path)
    return cfg, digest


def load_trained_policy(
    method_id: str,
    checkpoint_path: Path,
    sample_orders: Sequence[Any],
) -> Any:
    """Load an AD-HG-DAPPO or AD-HG-SAPPO checkpoint in eval mode."""
    if method_id == "AD-HG-DAPPO":
        trainer = HPPOTrainer(orders=list(sample_orders), pool_type=POOL_D, device=torch.device("cpu"))
        payload = trainer.load_checkpoint(str(checkpoint_path), load_optimizer=False)
        trainer.checkpoint_payload = payload  # type: ignore[attr-defined]
    elif method_id == "AD-HG-SAPPO":
        trainer = load_single_actor_trainer(checkpoint_path, sample_orders, device=torch.device("cpu"))
    else:
        raise ValueError(f"Unsupported method_id for table generation: {method_id!r}")
    for mod in (
        trainer.hgnn,
        getattr(trainer, "manager_policy", None),
        getattr(trainer, "worker_policy", None),
        getattr(trainer, "single_actor_policy", None),
        trainer.shared_critic,
    ):
        if mod is not None:
            mod.eval()
    return trainer
