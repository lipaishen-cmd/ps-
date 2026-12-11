"""Shared base trainer for graph-based PPO trainers (dual-actor and single-actor)."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from batch_hgnn import encode_hgnn_graph_batch
from common.rng_utils import capture_rng_state, restore_rng_state


class BaseGraphPPOTrainer:
    """Common utilities for graph-encoded PPO trainers."""

    hgnn: Any
    device: torch.device
    c_ent: float
    min_c_ent: float
    c_ent_decay: float

    def _encode_graph_batch(
        self,
        graphs: List[Any],
    ) -> Tuple[Optional[Any], List[Tuple[Dict[str, torch.Tensor], torch.Tensor]], Optional[Tuple[Dict[str, torch.Tensor], torch.Tensor]]]:
        """Encode a list of HeteroData graphs using PyG batching."""
        return encode_hgnn_graph_batch(self.hgnn, graphs, self.device)

    def step_entropy_anneal(self) -> float:
        """Exponentially decay entropy regularization coefficient down to ``min_c_ent``."""
        self.c_ent = max(self.min_c_ent, self.c_ent * self.c_ent_decay)
        return self.c_ent

    @staticmethod
    def _capture_rng_payload() -> Dict[str, Any]:
        return capture_rng_state()

    @staticmethod
    def _restore_rng_payload(payload: Dict[str, Any]) -> None:
        restore_rng_state(payload)

    @staticmethod
    def _atomic_torch_save(payload: Dict[str, Any], filepath: str) -> str:
        """Atomically save a PyTorch checkpoint with retry on Windows file locks."""
        filepath = os.path.abspath(filepath)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        tmp_path = f"{filepath}.tmp.{os.getpid()}"
        for attempt in range(3):
            try:
                torch.save(payload, tmp_path)
                os.replace(tmp_path, filepath)
                break
            except PermissionError:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
                if attempt == 2:
                    raise
                time.sleep(0.15)
        return filepath
