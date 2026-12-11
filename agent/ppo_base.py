"""Shared base trainer for graph-based PPO trainers (dual-actor and single-actor)."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from batch_hgnn import encode_hgnn_graph_batch
from common.rng_utils import capture_rng_state, restore_rng_state


class BaseGraphPPOTrainer:
    """Common utilities for graph-encoded PPO trainers."""

    hgnn: Any
    device: torch.device
    c_ent: float

    def _encode_graph_batch(
        self,
        graphs: List[Any],
    ) -> Tuple[Optional[Any], List[Tuple[Dict[str, torch.Tensor], torch.Tensor]], Optional[Tuple[Dict[str, torch.Tensor], torch.Tensor]]]:
        """Encode a list of HeteroData graphs using PyG batching."""
        return encode_hgnn_graph_batch(self.hgnn, graphs, self.device)

    def step_entropy_anneal(self, factor: float = 0.9997, min_ent: float = 0.0005) -> float:
        """Exponentially decay entropy regularization coefficient down to ``min_ent``."""
        self.c_ent = max(float(min_ent), float(self.c_ent) * float(factor))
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
            except (PermissionError, OSError):
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
                if attempt == 2:
                    raise
                time.sleep(0.15)
        return filepath

    @staticmethod
    def _prepare_gae_tensors(
        advantages: List[float],
        returns: List[float],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert GAE advantages/returns to float32 tensors and normalize advantages."""
        adv_t = torch.tensor(advantages, dtype=torch.float32, device=device)
        ret_t = torch.tensor(returns, dtype=torch.float32, device=device)
        if len(adv_t) > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        return adv_t, ret_t

    @staticmethod
    def _ppo_surrogate_step(
        new_log_prob: torch.Tensor,
        old_log_prob: torch.Tensor,
        advantage: torch.Tensor,
        clip_eps: float,
        label: str,
    ) -> Tuple[torch.Tensor, float, float, float]:
        """Compute clipped PPO surrogate loss and (ratio, clipped_flag, approx_kl)."""
        ratio = torch.exp(new_log_prob - old_log_prob)
        if not torch.isfinite(ratio):
            raise FloatingPointError(f"Non-finite {label} PPO probability ratio.")
        surr1 = ratio * advantage
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantage
        policy_loss = -torch.min(surr1, surr2)
        with torch.no_grad():
            r_val = float(ratio.detach().item())
            is_clip = float(r_val < (1.0 - clip_eps) or r_val > (1.0 + clip_eps))
            log_ratio = float((old_log_prob - new_log_prob).detach().item())
            approx_kl = 0.5 * (log_ratio ** 2)
        return policy_loss, r_val, is_clip, approx_kl

    @staticmethod
    def _load_torch_payload(filepath: str, device: torch.device) -> Dict[str, Any]:
        """Load a PyTorch checkpoint dict with weights_only=False compatibility."""
        try:
            return torch.load(filepath, map_location=device, weights_only=False)
        except TypeError:
            return torch.load(filepath, map_location=device)

    @staticmethod
    def _step_clipped_optimizer(
        optimizer: torch.optim.Optimizer,
        params: Iterable[torch.nn.Parameter],
        max_grad_norm: float,
    ) -> Tuple[float, bool]:
        """Clip gradients, verify finiteness, and step or zero out optimizer."""
        norm = nn.utils.clip_grad_norm_(list(params), max_grad_norm)
        norm_val = float(norm.item() if hasattr(norm, "item") else norm)
        if torch.isfinite(torch.as_tensor(norm)):
            optimizer.step()
            return norm_val, True
        optimizer.zero_grad()
        return norm_val, False

    @staticmethod
    def _check_authoritative_identity(
        sources: Sequence[Tuple[str, Dict[str, Any]]],
        authoritative: Dict[str, Any],
        label: str,
    ) -> None:
        """Ensure external metadata never overrides authoritative method identity fields."""
        for source_name, source in sources:
            for key, expected in authoritative.items():
                if key in source and source[key] != expected:
                    raise ValueError(
                        f"{source_name} cannot override {label} identity field {key!r}: "
                        f"received {source[key]!r}, expected {expected!r}."
                    )

    @staticmethod
    def _validate_base_checkpoint_contract(
        payload: Dict[str, Any],
        *,
        expected_format_version: int,
        expected_graph_schema: str,
        expected_template_encoding: str,
        expected_init_builder: str,
        expected_init_rule: str,
        expected_reward_contract: str,
        label: str,
    ) -> None:
        """Validate shared graph, template, initial-solution, and reward contracts."""
        if payload.get("graph_schema_version") != expected_graph_schema:
            raise ValueError(f"{label} checkpoint graph schema is incompatible with the current project.")
        if payload.get("template_encoding_version") != expected_template_encoding:
            raise ValueError(
                f"Checkpoint template_encoding_version {payload.get('template_encoding_version')!r} "
                f"is incompatible with current {expected_template_encoding!r}. Incompatible template encoding."
            )
        if payload.get("format_version") != expected_format_version:
            raise ValueError(f"{label} checkpoint format version mismatch.")
        if payload.get("initial_solution_builder_version") != expected_init_builder:
            raise ValueError(f"{label} checkpoint initial-solution contract mismatch.")
        if payload.get("initial_solution_dispatch_rule") != expected_init_rule:
            raise ValueError(f"{label} checkpoint initial dispatch rule mismatch; expected {expected_init_rule}.")
        if payload.get("reward_contract_version") not in (None, expected_reward_contract):
            raise ValueError(f"{label} checkpoint reward contract mismatch.")
