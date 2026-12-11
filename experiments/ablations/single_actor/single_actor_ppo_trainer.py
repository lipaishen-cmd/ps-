"""Executable single-Actor PPO ablation with the main method's environment."""

from __future__ import annotations

import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parents[2]
_AGENT_DIR = _PROJECT_ROOT / "agent"
_ENVIRONMENT_DIR = _PROJECT_ROOT / "environment"

for _p in (str(_THIS_DIR), str(_PROJECT_ROOT), str(_AGENT_DIR), str(_ENVIRONMENT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from batch_hgnn import PCBBatchHGNN
from ppo_base import BaseGraphPPOTrainer
from critics import SharedValueCritic
from data_models import Order
from dynamic_event_manager import (
    DynamicEventManager,
    INITIAL_SOLUTION_BUILDER_VERSION,
    INITIAL_SOLUTION_DISPATCH_RULE,
)
from dynamic_two_agent_runner import DynamicDecision, DynamicTwoAgentRunner
from graph_builder import GRAPH_SCHEMA_VERSION, PCBGraphBuilder
from partition_template_generator import DEFAULT_TEMPLATE_MODE, VALID_TEMPLATE_MODES
from scope_selector import (
    DEFAULT_SCOPE_MODE,
    SCOPE_SELECTOR_VERSION,
    VALID_SCOPE_MODES,
)
from template_encoding import TEMPLATE_ENCODING_VERSION, TEMPLATE_FEATURE_DIM
from reward import REWARD_CONTRACT_VERSION
from hppo_trainer import (
    ADAPTIVE_ENTROPY_MAX_MULTIPLIER,
    FORMAL_DYNAMIC_C_ENT,
    FORMAL_DYNAMIC_LR,
    FORMAL_DYNAMIC_PROTOCOL_VERSION,
    FORMAL_DYNAMIC_REWARD_SCALE,
    PLACEMENT_NORM_ENTROPY_TARGET,
    SPLIT_NORM_ENTROPY_TARGET,
    compute_adaptive_entropy_coeff,
)

from single_actor_buffer import SingleActorRolloutBuffer
from single_actor_policy import (
    PLACEMENT_ACTION,
    SPLIT_ACTION,
    SingleActorPolicy,
)


SINGLE_ACTOR_METHOD_ID = "AD-HG-SAPPO"
SINGLE_ACTOR_CODE_ID = "c2_single_actor_ppo"
SINGLE_ACTOR_CHECKPOINT_FORMAT_VERSION = 6
SINGLE_ACTOR_ABLATION_SCOPE = "hierarchical_dual_policy_to_unified_single_policy"
SINGLE_ACTOR_CREDIT_ASSIGNMENT = "single_step_gae_on_unified_chronological_trajectory"
SINGLE_ACTOR_EVENT_REWARD_ASSIGNMENT = "last_placement_transition"
SINGLE_ACTOR_OBJECTIVE_WEIGHTING = "transition_frequency_weighted"
SINGLE_ACTOR_LR_SEMANTICS = "one_shared_actor_optimizer_uniform_lr_no_action_reweighting"
SINGLE_ACTOR_ENTROPY_REGULARIZATION = "type_conditioned_manager_worker_thresholds_frequency_weighted"
SPLIT_ENTROPY_TARGET = SPLIT_NORM_ENTROPY_TARGET
PLACEMENT_ENTROPY_TARGET = PLACEMENT_NORM_ENTROPY_TARGET


class SingleActorPPOTrainer(BaseGraphPPOTrainer):
    """PPO trainer containing one Actor, one buffer and one Actor optimizer."""

    method_id = SINGLE_ACTOR_METHOD_ID
    code_id = SINGLE_ACTOR_CODE_ID

    def __init__(
        self,
        orders: List[Order],
        pool_type: str,
        d_h: int = 32,
        lr: float = FORMAL_DYNAMIC_LR,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.30,
        c_val: float = 0.25,
        c_ent: float = FORMAL_DYNAMIC_C_ENT,
        max_grad_norm: float = 0.5,
        ppo_epochs: int = 4,
        device: torch.device = torch.device("cpu"),
        reward_mode: str = "scaled_relative",
        target_kl: float = 0.05,
        max_kl: float = 0.15,
        template_mode: str = DEFAULT_TEMPLATE_MODE,
        scope_mode: str = DEFAULT_SCOPE_MODE,
    ):
        if template_mode not in VALID_TEMPLATE_MODES:
            raise ValueError(
                f"Unknown template_mode {template_mode!r}; expected one of {VALID_TEMPLATE_MODES}."
            )
        if scope_mode not in VALID_SCOPE_MODES:
            raise ValueError(
                f"Unknown scope_mode {scope_mode!r}; expected one of {VALID_SCOPE_MODES}."
            )
        self.orders = list(orders)
        self.pool_type = pool_type
        self.device = device
        self.d_h = int(d_h)
        self.lr = float(lr)
        self.worker_lr = self.lr
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_eps = float(clip_eps)
        self.c_val = float(c_val)
        self.c_ent = float(c_ent)
        self.max_grad_norm = float(max_grad_norm)
        self.ppo_epochs = max(1, int(ppo_epochs))
        self.reward_mode = str(reward_mode)
        self.target_kl = float(target_kl)
        self.max_kl = float(max_kl)
        self.template_mode = str(template_mode)
        self.scope_mode = str(scope_mode)
        self.graph_schema_version = GRAPH_SCHEMA_VERSION

        self.graph_builder = PCBGraphBuilder(
            orders=self.orders, pool_type=pool_type, device=device
        )
        self.hgnn = PCBBatchHGNN(d_h=self.d_h).to(device)
        self.single_actor_policy = SingleActorPolicy(d_h=self.d_h).to(device)
        self.shared_critic = SharedValueCritic(
            d_g=2 * self.d_h,
            d_order=self.d_h,
            d_batch=self.d_h,
            d_hidden=self.d_h,
        ).to(device)

        # Compatibility aliases point to the same objects; no second Actor or
        # second Critic is instantiated.
        self.manager_policy = self.single_actor_policy
        self.worker_policy = self.single_actor_policy
        self.manager_critic = self.shared_critic
        self.worker_critic = self.shared_critic

        self.rollout_buffer = SingleActorRolloutBuffer(gamma=gamma, gae_lambda=gae_lambda)
        self.manager_buffer = self.rollout_buffer
        self.worker_buffer = self.rollout_buffer

        self.actor_params = list(self.hgnn.parameters()) + list(
            self.single_actor_policy.parameters()
        )
        self.critic_params = list(self.shared_critic.parameters())
        self.optimizer_actor = optim.Adam(self.actor_params, lr=self.lr)
        self.optimizer_critic = optim.Adam(self.critic_params, lr=self.lr)
        self.optimizer = self.optimizer_actor
        self.checkpoint_contract: Dict[str, Any] = {}

    def adaptive_entropy_coefficient(
        self,
        decision_type: str,
        entropy_value: Optional[float],
    ) -> float:
        """Return the main-method-matched entropy coefficient for one action type.

        Uses cardinality-normalized entropy H / ln(K) for non-trivial (K >= 2)
        decisions, matching HPPOTrainer exactly while preserving empirical
        transition-frequency weighting across action types.
        """
        if decision_type == SPLIT_ACTION:
            return compute_adaptive_entropy_coeff(
                self.c_ent,
                entropy_value,
                SPLIT_ENTROPY_TARGET,
                max_multiplier=ADAPTIVE_ENTROPY_MAX_MULTIPLIER,
            )
        if decision_type == PLACEMENT_ACTION:
            return compute_adaptive_entropy_coeff(
                self.c_ent,
                entropy_value,
                PLACEMENT_ENTROPY_TARGET,
                max_multiplier=ADAPTIVE_ENTROPY_MAX_MULTIPLIER,
            )
        raise ValueError(f"Unsupported decision_type for entropy protection: {decision_type!r}")

    def _add_manager_record(self, record: Dict[str, Any]) -> None:
        self.rollout_buffer.add(
            {
                "decision_type": SPLIT_ACTION,
                "g": record["g"],
                "h_order": record["h_order"],
                "graph": record.get("graph"),
                "frontier_idx": int(record.get("frontier_idx", 0)),
                "templates": list(record["templates"]),
                "template_mask": dict(record["mask"]),
                "order_W": int(record["order_W"]),
                "action_idx": int(record["action_idx"]),
                "reward": 0.0,
                "done": False,
                "log_prob": record["log_prob"],
                "value": record["value"],
            }
        )

    def _add_worker_record(self, record: Dict[str, Any]) -> None:
        self.rollout_buffer.add(
            {
                "decision_type": PLACEMENT_ACTION,
                "g": record["g"],
                "h_order": record["h_order"],
                "h_batch": record["h_batch"],
                "h_slots": record["h_slots"],
                "graph": record.get("graph"),
                "sub_idx": int(record.get("sub_idx", 0)),
                "order_idx": int(record.get("order_idx", 0)),
                "slot_keys": list(record["slot_keys"]),
                "valid_slots": list(record["valid_slots"]),
                "action_idx": int(record["action_idx"]),
                "reward": float(record["step_reward"]),
                "done": False,
                "log_prob": record["log_prob"],
                "value": record["value"],
            }
        )

    def collect_dynamic_episode(
        self,
        manager: DynamicEventManager,
        deterministic: bool = False,
        reward_scale: float = FORMAL_DYNAMIC_REWARD_SCALE,
        clear_buffer: bool = True,
        record_rollout: bool = True,
    ) -> List[DynamicDecision]:
        """Collect one scenario using the main runner and a single policy object."""
        if clear_buffer and record_rollout:
            self.rollout_buffer.reset()
        ep_start_idx = len(self.rollout_buffer)
        runner = DynamicTwoAgentRunner(
            manager=manager,
            hgnn=self.hgnn,
            manager_policy=self.single_actor_policy,
            worker_policy=self.single_actor_policy,
            value_critic=self.shared_critic,
            device=self.device,
            reward_mode=self.reward_mode,
            reward_scale=reward_scale,
            template_mode=self.template_mode,
        )
        if runner.manager_policy is not runner.worker_policy:
            raise AssertionError("Single-Actor ablation created more than one policy instance.")

        decisions: List[DynamicDecision] = []
        while manager.pending_event_ids:
            decision = runner.run_next_event(deterministic=deterministic)
            decisions.append(decision)
            is_last_event = len(manager.pending_event_ids) == 0
            if record_rollout and decision.trainable:
                event_start = len(self.rollout_buffer)
                chronological = list(getattr(decision, "chronological_records", []) or [])
                expected_total = len(decision.manager_records) + len(decision.worker_records)
                if not chronological:
                    raise RuntimeError(
                        "A trainable DynamicDecision is missing chronological_records for SingleActor GAE."
                    )
                if len(chronological) != expected_total:
                    raise RuntimeError(
                        "chronological_records length does not match manager_records + worker_records: "
                        f"{len(chronological)} != {expected_total}."
                    )
                for record_type, record in chronological:
                    if record_type == SPLIT_ACTION:
                        self._add_manager_record(record)
                    elif record_type == PLACEMENT_ACTION:
                        self._add_worker_record(record)
                    else:
                        raise ValueError(f"Unsupported chronological record_type: {record_type!r}")
                if len(self.rollout_buffer) == event_start:
                    raise RuntimeError("A trainable event produced no SingleActor transitions.")
                if self.rollout_buffer.transitions[-1]["decision_type"] != PLACEMENT_ACTION:
                    raise RuntimeError(
                        "Expected the final transition of a trainable event to be a placement action."
                    )
                # The event-level makespan reward is assigned once to the last
                # physical placement action; preceding interleaved split/placement
                # decisions receive it in true execution order through GAE.
                self.rollout_buffer.add_terminal_reward(float(decision.reward))
                if is_last_event:
                    self.rollout_buffer.mark_last_done()

            if not decision.committed or manager.active_context is not None:
                # 与主方法保持同一事件失败语义：只回滚当前事件，保留此前
                # 已提交的合法轨迹；episode 在未解决事件处终止并注入失败惩罚。
                remaining_events = 1 + len(manager.pending_event_ids)
                failure_penalty = -min(50.0, max(15.0, 5.0 * float(remaining_events)))
                manager.rollback_active()
                if record_rollout:
                    if len(self.rollout_buffer) > ep_start_idx:
                        self.rollout_buffer.add_terminal_reward(failure_penalty)
                        self.rollout_buffer.mark_last_done()
                break
        return decisions

    def _distribution_from_encoded(
        self,
        item: Dict[str, Any],
        global_embedding: torch.Tensor,
        h_order: Optional[torch.Tensor] = None,
        h_templates: Optional[torch.Tensor] = None,
        h_batch: Optional[torch.Tensor] = None,
        h_slots: Optional[torch.Tensor] = None,
    ):
        if item["decision_type"] == SPLIT_ACTION:
            return self.single_actor_policy.split_distribution(
                global_embedding,
                h_order,
                item["templates"],
                item["template_mask"],
                item["order_W"],
                h_templates=h_templates,
            )
        return self.single_actor_policy.placement_distribution(
            h_batch,
            h_slots,
            item["slot_keys"],
            item["valid_slots"],
        )

    def _recompute_distribution(self, item: Dict[str, Any]):
        graph = item.get("graph")
        if graph is None:
            raise RuntimeError("Single-Actor transition is missing its source graph.")

        embeddings, global_embedding = self.hgnn(graph.to(self.device))
        if item["decision_type"] == SPLIT_ACTION:
            frontier_idx = int(item["frontier_idx"])
            return self._distribution_from_encoded(
                item,
                global_embedding=global_embedding,
                h_order=embeddings["order"][frontier_idx : frontier_idx + 1],
                h_templates=embeddings["template"],
            )
        sub_idx = int(item["sub_idx"])
        return self._distribution_from_encoded(
            item,
            global_embedding=global_embedding,
            h_batch=embeddings["subbatch"][sub_idx : sub_idx + 1],
            h_slots=embeddings["slot"],
        )

    def _current_critic_inputs(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        global_rows: List[torch.Tensor] = []
        order_rows: List[torch.Tensor] = []
        batch_rows: List[torch.Tensor] = []
        chunk_size = 64
        transitions = self.rollout_buffer.transitions
        n_tp = len(transitions)
        with torch.no_grad():
            for start in range(0, n_tp, chunk_size):
                chunk = transitions[start : start + chunk_size]
                chunk_graphs = []
                for item in chunk:
                    graph = item.get("graph")
                    if graph is None:
                        raise RuntimeError("Single-Actor transition is missing its source graph.")
                    chunk_graphs.append(graph)
                batched, emb_out, g_out = self._encode_graph_batch(chunk_graphs)
                if batched is not None:
                    order_ptr = batched["order"].ptr.tolist()
                    sub_ptr = batched["subbatch"].ptr.tolist()
                    order_sel = torch.tensor(
                        [
                            order_ptr[k]
                            + int(
                                item.get("frontier_idx", 0)
                                if item["decision_type"] == SPLIT_ACTION
                                else item.get("order_idx", 0)
                            )
                            for k, item in enumerate(chunk)
                        ],
                        dtype=torch.long,
                        device=self.device,
                    )
                    global_rows.append(g_out.detach())
                    order_rows.append(emb_out["order"][order_sel].detach())
                    chunk_batches = torch.zeros(
                        (len(chunk), self.d_h),
                        dtype=emb_out["subbatch"].dtype,
                        device=self.device,
                    )
                    place_positions = [
                        k for k, item in enumerate(chunk) if item["decision_type"] == PLACEMENT_ACTION
                    ]
                    if place_positions:
                        place_pos_t = torch.tensor(place_positions, dtype=torch.long, device=self.device)
                        sub_sel = torch.tensor(
                            [sub_ptr[k] + int(chunk[k]["sub_idx"]) for k in place_positions],
                            dtype=torch.long,
                            device=self.device,
                        )
                        chunk_batches[place_pos_t] = emb_out["subbatch"][sub_sel].detach()
                    batch_rows.append(chunk_batches)
                else:
                    for (embeddings, global_embedding), item in zip(emb_out, chunk):
                        order_idx = int(
                            item.get("frontier_idx", 0)
                            if item["decision_type"] == SPLIT_ACTION
                            else item.get("order_idx", 0)
                        )
                        global_rows.append(global_embedding.detach())
                        order_rows.append(embeddings["order"][order_idx : order_idx + 1].detach())
                        if item["decision_type"] == PLACEMENT_ACTION:
                            sub_idx = int(item["sub_idx"])
                            batch_rows.append(embeddings["subbatch"][sub_idx : sub_idx + 1].detach())
                        else:
                            batch_rows.append(torch.zeros((1, self.d_h), device=self.device))
        return (
            torch.cat(global_rows, dim=0),
            torch.cat(order_rows, dim=0),
            torch.cat(batch_rows, dim=0),
        )

    def update_policies(self) -> Dict[str, float]:
        """Run one transition-weighted PPO objective across split/placement."""
        n_tp = len(self.rollout_buffer)
        if n_tp == 0:
            return {}

        self.rollout_buffer.compute_returns_and_advantages(last_value=0.0)
        raw_advantages = torch.tensor(
            self.rollout_buffer.advantages, dtype=torch.float32, device=self.device
        )
        advantages = raw_advantages.clone()
        returns = torch.tensor(
            self.rollout_buffer.returns, dtype=torch.float32, device=self.device
        )
        if n_tp > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1.0e-8)
        old_log_probs = torch.stack(
            [torch.as_tensor(t["log_prob"]).to(self.device).reshape(()) for t in self.rollout_buffer.transitions]
        )
        type_counts = self.rollout_buffer.decision_type_counts()
        type_indices = {
            decision_type: [
                index
                for index, item in enumerate(self.rollout_buffer.transitions)
                if item["decision_type"] == decision_type
            ]
            for decision_type in (SPLIT_ACTION, PLACEMENT_ACTION)
        }

        def _type_tensor_stat(values: torch.Tensor, decision_type: str, stat: str) -> float:
            indices = type_indices[decision_type]
            if not indices:
                return 0.0
            selected = values[torch.tensor(indices, dtype=torch.long, device=self.device)]
            if stat == "mean":
                return float(selected.mean().item())
            if stat == "std":
                return float(selected.std(unbiased=False).item())
            raise ValueError(f"Unsupported statistic: {stat}")

        total_actor_items = n_tp
        batch_size = max(8, min(64, max(1, total_actor_items)))
        last_metrics: Dict[str, float] = {}
        stopped = False
        actor_optimizer_steps = 0
        critic_optimizer_steps = 0
        mini_batches_processed = 0
        adaptive_entropy_values = {
            SPLIT_ACTION: [],
            PLACEMENT_ACTION: [],
        }
        for epoch in range(self.ppo_epochs):
            aborted_first_kl = None
            type_diagnostics = {
                SPLIT_ACTION: {
                    "evaluations": 0.0,
                    "policy_loss_sum": 0.0,
                    "entropy_sum": 0.0,
                    "kl_sum": 0.0,
                    "clip_sum": 0.0,
                    "ratio_sum": 0.0,
                },
                PLACEMENT_ACTION: {
                    "evaluations": 0.0,
                    "policy_loss_sum": 0.0,
                    "entropy_sum": 0.0,
                    "kl_sum": 0.0,
                    "clip_sum": 0.0,
                    "ratio_sum": 0.0,
                },
            }
            policy_loss_sum = 0.0
            entropy_loss_sum = 0.0
            processed_count = 0
            ratios: List[float] = []
            clipped: List[float] = []
            kls: List[float] = []
            actor_norms: List[float] = []
            critic_norms: List[float] = []

            if total_actor_items > 0:
                permutation = torch.randperm(total_actor_items)
                for start in range(0, total_actor_items, batch_size):
                    indices = permutation[start : start + batch_size]
                    policy_loss = torch.tensor(0.0, device=self.device)
                    entropy_loss_by_type = {
                        SPLIT_ACTION: torch.tensor(0.0, device=self.device),
                        PLACEMENT_ACTION: torch.tensor(0.0, device=self.device),
                    }
                    entropy_count_by_type = {
                        SPLIT_ACTION: 0,
                        PLACEMENT_ACTION: 0,
                    }
                    norm_entropy_sum_by_type = {
                        SPLIT_ACTION: 0.0,
                        PLACEMENT_ACTION: 0.0,
                    }
                    norm_entropy_count_by_type = {
                        SPLIT_ACTION: 0,
                        PLACEMENT_ACTION: 0,
                    }
                    mb_ratios: List[float] = []
                    mb_clipped: List[float] = []
                    mb_kls: List[float] = []
                    mb_type_diag = {
                        SPLIT_ACTION: {
                            "evaluations": 0.0,
                            "policy_loss_sum": 0.0,
                            "entropy_sum": 0.0,
                            "kl_sum": 0.0,
                            "clip_sum": 0.0,
                            "ratio_sum": 0.0,
                        },
                        PLACEMENT_ACTION: {
                            "evaluations": 0.0,
                            "policy_loss_sum": 0.0,
                            "entropy_sum": 0.0,
                            "kl_sum": 0.0,
                            "clip_sum": 0.0,
                            "ratio_sum": 0.0,
                        },
                    }
                    idx_list = [int(tensor_index.item()) for tensor_index in indices]
                    mb_graphs = []
                    for index in idx_list:
                        item = self.rollout_buffer.transitions[index]
                        graph = item.get("graph")
                        if graph is None:
                            raise RuntimeError("Single-Actor transition is missing its source graph.")
                        mb_graphs.append(graph)
                    batched_g, emb_out, g_out = self._encode_graph_batch(mb_graphs)
                    if batched_g is not None:
                        order_ptr = batched_g["order"].ptr.tolist()
                        tpl_ptr = batched_g["template"].ptr.tolist()
                        sub_ptr = batched_g["subbatch"].ptr.tolist()
                        slot_ptr = batched_g["slot"].ptr.tolist()

                    for local_k, index in enumerate(idx_list):
                        item = self.rollout_buffer.transitions[index]
                        if batched_g is not None:
                            global_embedding = g_out[local_k : local_k + 1]
                            if item["decision_type"] == SPLIT_ACTION:
                                abs_f = order_ptr[local_k] + int(item["frontier_idx"])
                                distribution, _ = self._distribution_from_encoded(
                                    item,
                                    global_embedding=global_embedding,
                                    h_order=emb_out["order"][abs_f : abs_f + 1],
                                    h_templates=emb_out["template"][tpl_ptr[local_k] : tpl_ptr[local_k + 1]],
                                )
                            else:
                                abs_s = sub_ptr[local_k] + int(item["sub_idx"])
                                distribution, _ = self._distribution_from_encoded(
                                    item,
                                    global_embedding=global_embedding,
                                    h_batch=emb_out["subbatch"][abs_s : abs_s + 1],
                                    h_slots=emb_out["slot"][slot_ptr[local_k] : slot_ptr[local_k + 1]],
                                )
                        else:
                            embeddings, global_embedding = emb_out[local_k]
                            if item["decision_type"] == SPLIT_ACTION:
                                f_idx = int(item["frontier_idx"])
                                distribution, _ = self._distribution_from_encoded(
                                    item,
                                    global_embedding=global_embedding,
                                    h_order=embeddings["order"][f_idx : f_idx + 1],
                                    h_templates=embeddings["template"],
                                )
                            else:
                                s_idx = int(item["sub_idx"])
                                distribution, _ = self._distribution_from_encoded(
                                    item,
                                    global_embedding=global_embedding,
                                    h_batch=embeddings["subbatch"][s_idx : s_idx + 1],
                                    h_slots=embeddings["slot"],
                                )
                        action = torch.tensor(item["action_idx"], dtype=torch.long, device=self.device)
                        new_log_prob = distribution.log_prob(action)
                        ratio = torch.exp(new_log_prob - old_log_probs[index])
                        if not torch.isfinite(ratio):
                            raise FloatingPointError("Non-finite SingleActor PPO probability ratio.")
                        surrogate_1 = ratio * advantages[index]
                        surrogate_2 = torch.clamp(
                            ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps
                        ) * advantages[index]
                        sample_policy_loss = -torch.min(surrogate_1, surrogate_2)
                        sample_entropy = distribution.entropy()
                        decision_type = item["decision_type"]
                        ratio_value = float(ratio.detach().item())
                        kl_value = float(
                            0.5 * (old_log_probs[index] - new_log_prob).pow(2).detach().item()
                        )
                        clipped_value = float(
                            ratio_value < 1.0 - self.clip_eps
                            or ratio_value > 1.0 + self.clip_eps
                        )

                        policy_loss = policy_loss + sample_policy_loss
                        entropy_loss_by_type[decision_type] = (
                            entropy_loss_by_type[decision_type] - sample_entropy
                        )
                        entropy_count_by_type[decision_type] += 1
                        if decision_type == SPLIT_ACTION:
                            n_valid_act = sum(
                                1 for t in item["templates"] if item["template_mask"].get(t, 0) == 1
                            )
                            if n_valid_act >= 2:
                                norm_entropy_sum_by_type[decision_type] += (
                                    float(sample_entropy.detach().item()) / math.log(n_valid_act)
                                )
                                norm_entropy_count_by_type[decision_type] += 1
                        elif decision_type == PLACEMENT_ACTION:
                            n_valid_act = len(item["valid_slots"])
                            if n_valid_act >= 2:
                                norm_entropy_sum_by_type[decision_type] += (
                                    float(sample_entropy.detach().item()) / math.log(n_valid_act)
                                )
                                norm_entropy_count_by_type[decision_type] += 1
                        mb_ratios.append(ratio_value)
                        mb_clipped.append(clipped_value)
                        mb_kls.append(kl_value)
                        diagnostics = mb_type_diag[decision_type]
                        diagnostics["evaluations"] += 1.0
                        diagnostics["policy_loss_sum"] += float(sample_policy_loss.detach().item())
                        diagnostics["entropy_sum"] += float(sample_entropy.detach().item())
                        diagnostics["kl_sum"] += kl_value
                        diagnostics["clip_sum"] += clipped_value
                        diagnostics["ratio_sum"] += ratio_value

                    size = max(1, len(indices))
                    recent_kl = float(sum(mb_kls) / max(1, len(mb_kls))) if mb_kls else 0.0
                    if recent_kl > self.max_kl:
                        stopped = True
                        aborted_first_kl = recent_kl if (epoch == 0 and processed_count == 0) else None
                        break

                    policy_loss = policy_loss / size
                    entropy_loss = sum(entropy_loss_by_type.values()) / size
                    entropy_regularizer = torch.tensor(0.0, device=self.device)
                    mb_adaptive_entropies: List[Tuple[str, float]] = []
                    for decision_type in (SPLIT_ACTION, PLACEMENT_ACTION):
                        type_count = entropy_count_by_type[decision_type]
                        if type_count <= 0:
                            continue
                        norm_count = norm_entropy_count_by_type[decision_type]
                        mean_norm_ent = (
                            norm_entropy_sum_by_type[decision_type] / norm_count
                            if norm_count > 0
                            else None
                        )
                        adaptive_entropy = self.adaptive_entropy_coefficient(
                            decision_type,
                            mean_norm_ent,
                        )
                        mb_adaptive_entropies.append((decision_type, adaptive_entropy))
                        entropy_regularizer = entropy_regularizer + (
                            adaptive_entropy
                            * entropy_loss_by_type[decision_type]
                            / size
                        )
                    actor_loss = policy_loss + entropy_regularizer
                    self.optimizer_actor.zero_grad()
                    actor_loss.backward()
                    actor_norm = nn.utils.clip_grad_norm_(self.actor_params, self.max_grad_norm)
                    if torch.isfinite(torch.as_tensor(actor_norm)):
                        self.optimizer_actor.step()
                        actor_optimizer_steps += 1
                    actor_norms.append(float(torch.as_tensor(actor_norm).item()))
                    mini_batches_processed += 1
                    for decision_type, adaptive_entropy in mb_adaptive_entropies:
                        adaptive_entropy_values[decision_type].append(adaptive_entropy)
                    ratios.extend(mb_ratios)
                    clipped.extend(mb_clipped)
                    kls.extend(mb_kls)
                    for decision_type, mb_vals in mb_type_diag.items():
                        for key, val in mb_vals.items():
                            type_diagnostics[decision_type][key] += val
                    policy_loss_sum += float(policy_loss.item()) * size
                    entropy_loss_sum += float(entropy_loss.item()) * size
                    processed_count += size

            policy_total = policy_loss_sum / max(1, processed_count)
            entropy_total = entropy_loss_sum / max(1, processed_count)

            g_batch, h_order_batch, h_batch = self._current_critic_inputs()
            values = self.shared_critic(
                g_batch.detach(), h_order_batch.detach(), h_batch.detach()
            ).squeeze(-1)
            value_loss = F.smooth_l1_loss(values, returns, beta=1.0)
            loss_tp_val = float(value_loss.item())
            if value_loss.requires_grad:
                self.optimizer_critic.zero_grad()
                (self.c_val * value_loss).backward()
                critic_norm = nn.utils.clip_grad_norm_(self.critic_params, self.max_grad_norm)
                if torch.isfinite(torch.as_tensor(critic_norm)):
                    self.optimizer_critic.step()
                    critic_optimizer_steps += 1
                critic_norms.append(float(torch.as_tensor(critic_norm).item()))

            mean_kl = (
                float(sum(kls) / len(kls))
                if kls
                else (float(aborted_first_kl) if aborted_first_kl is not None else 0.0)
            )
            if self.target_kl is not None and mean_kl > 1.5 * self.target_kl:
                stopped = True
            mean_entropy = -entropy_total
            processed_transition_evaluations = sum(
                values["evaluations"] for values in type_diagnostics.values()
            )

            def _type_mean(decision_type: str, key: str) -> float:
                values = type_diagnostics[decision_type]
                return float(values[key] / max(1.0, values["evaluations"]))

            gn_actor = float(sum(actor_norms) / len(actor_norms)) if actor_norms else 0.0
            gn_critic = float(sum(critic_norms) / len(critic_norms)) if critic_norms else 0.0
            if processed_count == 0 and last_metrics:
                last_metrics["single_value_loss"] = loss_tp_val
                last_metrics["m_val_loss"] = loss_tp_val
                last_metrics["total_loss"] = float(last_metrics["single_policy_loss"]) + self.c_val * loss_tp_val
                last_metrics["grad_norm_critic"] = gn_critic
                last_metrics["grad_norm"] = float(last_metrics["grad_norm_actor"]) + gn_critic
                last_metrics["ppo_epochs_completed"] = float(epoch + 1)
                last_metrics["kl_early_stopped"] = float(stopped)
                last_metrics["critic_optimizer_steps"] = float(critic_optimizer_steps)
                break
            last_metrics = {
                "total_loss": policy_total + self.c_val * loss_tp_val,
                "single_policy_loss": policy_total,
                "single_value_loss": loss_tp_val,
                "single_entropy": mean_entropy,
                "single_clip_fraction": float(sum(clipped) / len(clipped)) if clipped else 0.0,
                "single_ratio_mean": float(sum(ratios) / len(ratios)) if ratios else 1.0,
                "single_approx_kl": mean_kl,
                "grad_norm_actor": gn_actor,
                "grad_norm_critic": gn_critic,
                "grad_norm": gn_actor + gn_critic,
                "c_ent": float(self.c_ent),
                "split_entropy_coeff_effective": float(
                    sum(adaptive_entropy_values[SPLIT_ACTION])
                    / max(1, len(adaptive_entropy_values[SPLIT_ACTION]))
                ),
                "placement_entropy_coeff_effective": float(
                    sum(adaptive_entropy_values[PLACEMENT_ACTION])
                    / max(1, len(adaptive_entropy_values[PLACEMENT_ACTION]))
                ),
                "ppo_epochs": float(self.ppo_epochs),
                "ppo_epochs_completed": float(epoch + 1),
                "kl_early_stopped": float(stopped),
                "num_transitions": float(n_tp),
                "split_transition_count": float(type_counts[SPLIT_ACTION]),
                "placement_transition_count": float(type_counts[PLACEMENT_ACTION]),
                "split_transition_ratio": float(type_counts[SPLIT_ACTION] / max(1, n_tp)),
                "placement_transition_ratio": float(type_counts[PLACEMENT_ACTION] / max(1, n_tp)),
                "split_advantage_raw_mean": _type_tensor_stat(
                    raw_advantages, SPLIT_ACTION, "mean"
                ),
                "split_advantage_raw_std": _type_tensor_stat(
                    raw_advantages, SPLIT_ACTION, "std"
                ),
                "placement_advantage_raw_mean": _type_tensor_stat(
                    raw_advantages, PLACEMENT_ACTION, "mean"
                ),
                "placement_advantage_raw_std": _type_tensor_stat(
                    raw_advantages, PLACEMENT_ACTION, "std"
                ),
                "split_advantage_normalized_mean": _type_tensor_stat(
                    advantages, SPLIT_ACTION, "mean"
                ),
                "split_advantage_normalized_std": _type_tensor_stat(
                    advantages, SPLIT_ACTION, "std"
                ),
                "placement_advantage_normalized_mean": _type_tensor_stat(
                    advantages, PLACEMENT_ACTION, "mean"
                ),
                "placement_advantage_normalized_std": _type_tensor_stat(
                    advantages, PLACEMENT_ACTION, "std"
                ),
                "split_policy_loss_diagnostic": _type_mean(
                    SPLIT_ACTION, "policy_loss_sum"
                ),
                "placement_policy_loss_diagnostic": _type_mean(
                    PLACEMENT_ACTION, "policy_loss_sum"
                ),
                "split_entropy_diagnostic": _type_mean(SPLIT_ACTION, "entropy_sum"),
                "placement_entropy_diagnostic": _type_mean(
                    PLACEMENT_ACTION, "entropy_sum"
                ),
                "split_approx_kl_diagnostic": _type_mean(SPLIT_ACTION, "kl_sum"),
                "placement_approx_kl_diagnostic": _type_mean(
                    PLACEMENT_ACTION, "kl_sum"
                ),
                "split_clip_fraction_diagnostic": _type_mean(
                    SPLIT_ACTION, "clip_sum"
                ),
                "placement_clip_fraction_diagnostic": _type_mean(
                    PLACEMENT_ACTION, "clip_sum"
                ),
                "split_ratio_mean_diagnostic": _type_mean(SPLIT_ACTION, "ratio_sum"),
                "placement_ratio_mean_diagnostic": _type_mean(
                    PLACEMENT_ACTION, "ratio_sum"
                ),
                "actor_optimizer_steps": float(actor_optimizer_steps),
                "critic_optimizer_steps": float(critic_optimizer_steps),
                "mini_batches_processed": float(mini_batches_processed),
                "processed_transition_evaluations": float(
                    processed_transition_evaluations
                ),
                # Compatibility keys for the experiment logger.
                "m_policy_loss": policy_total,
                "m_val_loss": loss_tp_val,
                "m_clip_fraction": float(sum(clipped) / len(clipped)) if clipped else 0.0,
                "m_approx_kl": mean_kl,
                "m_ratio_mean": float(sum(ratios) / len(ratios)) if ratios else 1.0,
                "w_policy_loss": 0.0,
                "w_val_loss": 0.0,
                "w_clip_fraction": 0.0,
                "w_approx_kl": 0.0,
                "w_ratio_mean": 1.0,
                "m_entropy": mean_entropy,
                "w_entropy": mean_entropy,
            }
            if stopped:
                break

        self.rollout_buffer.reset()
        return last_metrics

    def step_entropy_anneal(self, factor: float = 0.9997, min_ent: float = 0.0005):
        self.c_ent = max(float(min_ent), self.c_ent * float(factor))

    def set_lr_multiplier(self, multiplier: float) -> None:
        value = max(0.01, min(1.0, float(multiplier)))
        for group in self.optimizer_actor.param_groups:
            group["lr"] = self.lr * value
        for group in self.optimizer_critic.param_groups:
            group["lr"] = self.lr * value

    def save_checkpoint(self, filepath: str, extra_meta: Optional[Dict[str, Any]] = None) -> str:
        filepath = os.path.abspath(filepath)
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        contract_meta = dict(self.checkpoint_contract or {})
        external_meta = dict(extra_meta or {})
        authoritative_identity = {
            "method_id": self.method_id,
            "code_id": self.code_id,
            "ablation_scope": SINGLE_ACTOR_ABLATION_SCOPE,
            "credit_assignment": SINGLE_ACTOR_CREDIT_ASSIGNMENT,
            "event_reward_assignment": SINGLE_ACTOR_EVENT_REWARD_ASSIGNMENT,
            "objective_weighting": SINGLE_ACTOR_OBJECTIVE_WEIGHTING,
        }
        for source_name, source in (
            ("checkpoint_contract", contract_meta),
            ("extra_meta", external_meta),
        ):
            for key, expected in authoritative_identity.items():
                if key in source and source[key] != expected:
                    raise ValueError(
                        f"{source_name} cannot override AD-HG-SAPPO identity field {key!r}: "
                        f"received {source[key]!r}, expected {expected!r}."
                    )
        protected_contract_fields = (
            "stage",
            "seed",
            "protocol_version",
            "graph_schema_version",
            "dataset_manifest_sha256",
            "active_package_sha256",
        )
        for key in protected_contract_fields:
            if (
                key in contract_meta
                and key in external_meta
                and contract_meta[key] != external_meta[key]
            ):
                raise ValueError(
                    f"extra_meta conflicts with checkpoint_contract field {key!r}: "
                    f"{external_meta[key]!r} != {contract_meta[key]!r}."
                )
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            import numpy as np
            numpy_rng = np.random.get_state()
        except ImportError:
            numpy_rng = None
        payload: Dict[str, Any] = {
            "format_version": SINGLE_ACTOR_CHECKPOINT_FORMAT_VERSION,
            "initial_solution_builder_version": INITIAL_SOLUTION_BUILDER_VERSION,
            "initial_solution_dispatch_rule": INITIAL_SOLUTION_DISPATCH_RULE,
            "protocol_version": FORMAL_DYNAMIC_PROTOCOL_VERSION,
            "graph_schema_version": GRAPH_SCHEMA_VERSION,
            "template_encoding_version": TEMPLATE_ENCODING_VERSION,
            "template_feature_dim": TEMPLATE_FEATURE_DIM,
            "reward_contract_version": REWARD_CONTRACT_VERSION,
            "template_mode": self.template_mode,
            "scope_mode": self.scope_mode,
            "scope_selector_version": SCOPE_SELECTOR_VERSION,
            "c_ent": float(self.c_ent),
            "pool_type": self.pool_type,
            "d_h": self.d_h,
            "actor_learning_rate": self.lr,
            "actor_lr_semantics": SINGLE_ACTOR_LR_SEMANTICS,
            "entropy_regularization": SINGLE_ACTOR_ENTROPY_REGULARIZATION,
            "split_entropy_target": SPLIT_ENTROPY_TARGET,
            "placement_entropy_target": PLACEMENT_ENTROPY_TARGET,
            "single_actor_hidden": self.single_actor_policy.d_hidden,
            "single_actor_parameter_count": sum(
                p.numel() for p in self.single_actor_policy.parameters()
            ),
            "reference_dual_actor_parameter_count": self.single_actor_policy.reference_actor_parameters,
            "parameter_match_error": self.single_actor_policy.parameter_match_error,
            "hgnn": self.hgnn.state_dict(),
            "single_actor_policy": self.single_actor_policy.state_dict(),
            "shared_critic": self.shared_critic.state_dict(),
            "optimizer_actor": self.optimizer_actor.state_dict(),
            "optimizer_critic": self.optimizer_critic.state_dict(),
            "python_rng": random.getstate(),
            "numpy_rng": numpy_rng,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": cuda_rng,
        }
        payload.update(external_meta)
        payload.update(contract_meta)
        payload.update(authoritative_identity)
        tmp_path = filepath + ".tmp"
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

    def load_checkpoint(
        self,
        filepath: str,
        load_optimizer: bool = True,
        restore_rng: bool = False,
    ) -> Dict[str, Any]:
        filepath = os.path.abspath(filepath)
        if not os.path.isfile(filepath):
            raise FileNotFoundError(f"SingleActor checkpoint does not exist: {filepath}")
        try:
            payload = torch.load(filepath, map_location=self.device, weights_only=False)
        except TypeError:
            payload = torch.load(filepath, map_location=self.device)
        if payload.get("method_id") != SINGLE_ACTOR_METHOD_ID:
            raise ValueError("Checkpoint is not an AD-HG-SAPPO single-Actor checkpoint.")
        if payload.get("code_id") != SINGLE_ACTOR_CODE_ID:
            raise ValueError("Checkpoint code_id is not the current AD-HG-SAPPO implementation.")
        if payload.get("ablation_scope") != SINGLE_ACTOR_ABLATION_SCOPE:
            raise ValueError("Checkpoint does not implement the current AD-HG-SAPPO architecture scope.")
        if payload.get("actor_lr_semantics") != SINGLE_ACTOR_LR_SEMANTICS:
            raise ValueError("Checkpoint does not use the current shared-Actor LR semantics.")
        if payload.get("entropy_regularization") != SINGLE_ACTOR_ENTROPY_REGULARIZATION:
            raise ValueError("Checkpoint does not use the current type-conditioned entropy contract.")
        if payload.get("graph_schema_version") != GRAPH_SCHEMA_VERSION:
            raise ValueError("Checkpoint graph schema is incompatible with the current project.")
        if payload.get("template_encoding_version") != TEMPLATE_ENCODING_VERSION:
            raise ValueError(
                f"Checkpoint template_encoding_version {payload.get('template_encoding_version')!r} "
                f"is incompatible with current {TEMPLATE_ENCODING_VERSION!r}. Old checkpoints with feature collisions are prohibited."
            )
        if payload.get("format_version") != SINGLE_ACTOR_CHECKPOINT_FORMAT_VERSION:
            raise ValueError("AD-HG-SAPPO checkpoint format is obsolete; old checkpoints are forbidden.")
        if payload.get("initial_solution_builder_version") != INITIAL_SOLUTION_BUILDER_VERSION:
            raise ValueError(
                "AD-HG-SAPPO checkpoint initial-solution contract is obsolete; retrain from scratch."
            )
        if payload.get("initial_solution_dispatch_rule") != INITIAL_SOLUTION_DISPATCH_RULE:
            raise ValueError(
                "AD-HG-SAPPO checkpoint initial dispatch rule is obsolete; only SPT is allowed."
            )
        if payload.get("reward_contract_version") not in (None, REWARD_CONTRACT_VERSION):
            raise ValueError("AD-HG-SAPPO checkpoint reward contract is obsolete.")
        required = ("hgnn", "single_actor_policy", "shared_critic")
        missing = [key for key in required if key not in payload]
        if missing:
            raise ValueError(f"SingleActor checkpoint is missing fields: {missing}")
        self.hgnn.load_state_dict(payload["hgnn"])
        self.single_actor_policy.load_state_dict(payload["single_actor_policy"])
        self.shared_critic.load_state_dict(payload["shared_critic"])
        if "scope_mode" in payload:
            self.scope_mode = str(payload["scope_mode"])
        if "template_mode" in payload and str(payload["template_mode"]) in VALID_TEMPLATE_MODES:
            self.template_mode = str(payload["template_mode"])
        if load_optimizer:
            if "c_ent" in payload:
                self.c_ent = float(payload["c_ent"])
            if payload.get("optimizer_actor") is not None:
                self.optimizer_actor.load_state_dict(payload["optimizer_actor"])
            if payload.get("optimizer_critic") is not None:
                self.optimizer_critic.load_state_dict(payload["optimizer_critic"])
        if restore_rng:
            if payload.get("python_rng") is not None:
                random.setstate(payload["python_rng"])
            if payload.get("numpy_rng") is not None:
                try:
                    import numpy as np
                    np.random.set_state(payload["numpy_rng"])
                except ImportError:
                    pass
            if payload.get("torch_rng") is not None:
                torch_rng = payload["torch_rng"]
                if isinstance(torch_rng, torch.Tensor):
                    torch_rng = torch_rng.detach().cpu().to(dtype=torch.uint8)
                torch.set_rng_state(torch_rng)
            if payload.get("cuda_rng") is not None and torch.cuda.is_available():
                cuda_rng = [
                    state.detach().cpu().to(dtype=torch.uint8)
                    if isinstance(state, torch.Tensor)
                    else state
                    for state in payload["cuda_rng"]
                ]
                torch.cuda.set_rng_state_all(cuda_rng)
        return payload

