"""
dynamic_multi_scenario_trainer.py
=================================
多场景分层强化学习 HPPO 训练驱动器。

功能说明：
  1. 解析动态场景数据集（包含 train / val / test 划分与 manifest 元数据）；
  2. 在训练迭代中随机抽取训练场景，驱动 DynamicEventManager 推进动态插单事件；
  3. 对奖励差值执行尺度缩放，稳定 Critic 训练梯度；
  4. 联合更新 HGNN、ManagerPolicy、WorkerPolicy 与共享 Critic 网络；
  5. 周期性在验证集上执行确定性策略评估，追踪 Actor Cmax、完整事件可行率与 PPO 损失；
  6. 自动保存最优 Checkpoint 与全量训练日志。
"""

from __future__ import annotations

import argparse
import atexit
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_ENVIRONMENT_DIR = os.path.join(_ROOT_DIR, "environment")
_ACTIVE_DATASET_POINTER = os.path.join(_ROOT_DIR, "data", "active_experiment_package.json")
_TRAIN_PROCESS_LOCK = os.path.join(_ROOT_DIR, ".dynamic_multi_scenario_trainer.lock")
_TRAIN_PROCESS_LOCK_HANDLES: Dict[str, Any] = {}
_LOCK_ATEXIT_REGISTERED = False
for _p in (_THIS_DIR, _ENVIRONMENT_DIR, _ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from configs.experiment_protocol import DEFAULT_FORMAL_SEED, FORMAL_SEEDS
from partition_template_generator import (
    DEFAULT_TEMPLATE_MODE,
    PARTITION_GENERATOR_VERSION,
    VALID_TEMPLATE_MODES,
)
from scope_selector import (
    DEFAULT_SCOPE_MODE,
    SCOPE_SELECTOR_VERSION,
    VALID_SCOPE_MODES,
)

try:
    import msvcrt
except ImportError:
    msvcrt = None

from checkpoint_io import (
    _LOCK_ATEXIT_REGISTERED,
    _TRAIN_PROCESS_LOCK,
    _TRAIN_PROCESS_LOCK_HANDLES,
    _acquire_single_training_process_lock,
    _release_all_training_process_locks,
)
from curriculum import (
    ProgressiveCurriculumSampler,
    compute_stage_only_lr_multiplier,
    compute_stage_only_quotas,
)
from dataset_contract import (
    STAGE_VALIDATION_FILENAMES,
    _CHECKPOINT_SELECTION_EPS,
    _DATASET_LEDGER_SPLIT_FIELDS,
    _is_validation_metrics_better,
    _scenario_scale_rank_key,
    _sha256_file,
    build_decoded_dataset_ledger,
    compute_stage_only_bounds,
    is_stage_validation_candidate_better,
    load_active_dataset_contract,
    resolve_trainer_identity,
    stage_validation_protocol,
    summarize_stage_validation_selection,
    validate_dataset_ledger_integrity,
    validate_dataset_manifest_integrity,
)

import torch
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None


from data_models import POOL_D
from dynamic_event_manager import (
    DynamicEventManager,
    INITIAL_SOLUTION_BUILDER_VERSION,
    INITIAL_SOLUTION_DISPATCH_RULE,
)
from dynamic_validator import load_dynamic_orders_and_events
from graph_builder import GRAPH_SCHEMA_VERSION
from hppo_trainer import (
    DUAL_ACTOR_LR_CONTRACT_VERSION,
    DUAL_ACTOR_SEMANTICS_VERSION,
    FORMAL_DYNAMIC_C_ENT,
    FORMAL_DYNAMIC_LR,
    FORMAL_DYNAMIC_PLACEMENT_LR,
    FORMAL_DYNAMIC_PROTOCOL_VERSION,
    FORMAL_DYNAMIC_REWARD_SCALE,
    HPPOTrainer,
)
from reward import REWARD_CONTRACT_VERSION
from template_encoding import TEMPLATE_ENCODING_VERSION

class DynamicMultiScenarioTrainer:
    """多场景 HPPO 联合训练驱动器"""

    def __init__(
        self,
        dataset_dir: Optional[str] = None,
        sheet_name: str = "Sheet1",
        pool_type: str = POOL_D,
        d_h: int = 32,
        lr: float = FORMAL_DYNAMIC_LR,
        placement_lr: float = FORMAL_DYNAMIC_PLACEMENT_LR,
        ppo_epochs: int = 4,
        reward_scale: float = FORMAL_DYNAMIC_REWARD_SCALE,
        checkpoint_in: Optional[str] = None,
        device: Optional[torch.device] = None,
        max_train_scenarios: Optional[int] = None,
        max_val_scenarios: Optional[int] = None,
        single_scenario_file: Optional[str] = None,
        stage_only: Optional[int] = None,
        rollout_scenarios: int = 6,
        reward_mode: str = "scaled_relative",
        target_kl: float = 0.05,
        max_kl: float = 0.15,
        base_quota: int = 300,
        step_quota: int = 0,
        c_ent: float = FORMAL_DYNAMIC_C_ENT,
        template_mode: str = DEFAULT_TEMPLATE_MODE,
        scope_mode: str = DEFAULT_SCOPE_MODE,
        seed: Optional[int] = None,
    ):
        if seed is not None:
            random.seed(int(seed))
            try:
                import numpy as np
                np.random.seed(int(seed))
            except ImportError:
                pass
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
        self.init_seed = int(seed) if seed is not None else None
        if template_mode not in VALID_TEMPLATE_MODES:
            raise ValueError(
                f"Unknown template_mode {template_mode!r}; expected one of {VALID_TEMPLATE_MODES}."
            )
        if scope_mode not in VALID_SCOPE_MODES:
            raise ValueError(
                f"Unknown scope_mode {scope_mode!r}; expected one of {VALID_SCOPE_MODES}."
            )
        self.template_mode = str(template_mode)
        self.scope_mode = str(scope_mode)
        self.dataset_contract = load_active_dataset_contract()
        active_dataset_dir = self.dataset_contract["resolved_dataset_dir"]
        if dataset_dir is None:
            dataset_dir = active_dataset_dir
        elif not os.path.isabs(dataset_dir):
            dataset_dir = os.path.join(_ROOT_DIR, dataset_dir)
        self.dataset_dir = os.path.abspath(dataset_dir)
        if os.path.normcase(self.dataset_dir) != os.path.normcase(active_dataset_dir):
            raise ValueError(
                "当前训练器只接受活动动态实验数据集 "
                f"{self.dataset_contract['contract_version']}：{active_dataset_dir}；"
                f"不接受 {self.dataset_dir}。"
            )
        self.dataset_manifest = self.dataset_contract["manifest"]
        self.training_curriculum_policy = self.dataset_contract["training_curriculum_policy"]
        self.sheet_name = sheet_name
        self.pool_type = pool_type
        self.reward_scale = max(1.0, float(reward_scale))
        self.ppo_epochs = max(1, int(ppo_epochs))
        self.rollout_scenarios = max(1, int(rollout_scenarios))
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.base_quota = int(base_quota)
        self.step_quota = int(step_quota)
        self.c_ent = float(c_ent)
        self.curriculum_sampler: Optional[ProgressiveCurriculumSampler] = None
        self.train_scale_keys: Dict[str, Tuple[int, int, str]] = {}
        self.stage_only = int(stage_only) if stage_only is not None else None
        self.stage_quota_override: Optional[List[int]] = None
        self.stage_label: Optional[str] = None
        self.model_selection_protocol = "feasibility_then_mean_cmax_v1"
        self.model_selection_val_files: List[str] = []

        if self.stage_only is not None:
            if single_scenario_file:
                raise ValueError("--stage-only 不能与 --scenario-file 同时使用。")
            if max_train_scenarios is not None or max_val_scenarios is not None:
                raise ValueError("--stage-only 会按正式阶段边界选择场景，不能再叠加 --max-*-scenarios。")

        # 加载数据集文件清单
        if single_scenario_file:
            if not os.path.isabs(single_scenario_file):
                single_scenario_file = os.path.join(_ROOT_DIR, single_scenario_file)
            if os.path.exists(single_scenario_file):
                single_abs = os.path.abspath(single_scenario_file)
                if os.path.commonpath([self.dataset_dir, single_abs]) != self.dataset_dir:
                    raise ValueError(
                        "单算例调试文件必须属于当前活动动态实验数据集："
                        f"{self.dataset_dir}"
                    )
                self.train_files = [single_abs]
                self.val_files = [single_abs]
                train_records = self.dataset_manifest.get("splits", {}).get("train", [])
                for record in train_records:
                    record_path = os.path.abspath(os.path.join(self.dataset_dir, record["filepath"]))
                    if os.path.normcase(record_path) == os.path.normcase(single_abs):
                        self.train_scale_keys[single_abs] = _scenario_scale_rank_key(record)
                        break
                print(f"模式：单算例专属训练，目标算例: {single_abs}")
            else:
                raise FileNotFoundError(f"未找到指定的单算例文件: {single_scenario_file}")
        else:
            all_train_files = self._discover_split_files("train")
            if self.stage_only is None:
                self.train_files = all_train_files
                self.val_files = self._discover_split_files("val")
                if max_train_scenarios is not None and max_train_scenarios > 0:
                    self.train_files = self.train_files[:max_train_scenarios]
                if max_val_scenarios is not None and max_val_scenarios > 0:
                    self.val_files = self.val_files[:max_val_scenarios]
            else:
                n_formal = int(self.training_curriculum_policy["formal_train_scenarios"])
                if len(all_train_files) != n_formal:
                    raise ValueError(
                        "活动 Manifest 的训练场景数与正式课程策略不一致："
                        f"files={len(all_train_files)}, formal_train_scenarios={n_formal}。"
                    )
                start, end = compute_stage_only_bounds(
                    stage_index=self.stage_only,
                    n_scenarios=n_formal,
                )
                self.train_files = all_train_files[start:end]
                self.val_files = self._discover_stage_validation_files(self.stage_only)
                self.stage_quota_override = compute_stage_only_quotas(
                    stage_index=self.stage_only,
                    n_scenarios=n_formal,
                    total_episodes=int(self.training_curriculum_policy["formal_total_episodes"]),
                    base_quota=int(self.training_curriculum_policy["base_quota"]),
                    step_quota=int(self.training_curriculum_policy["quota_step"]),
                )
                self.stage_label = (
                    "独立阶段3:大规模高负荷高扰动"
                    if self.stage_only == 3
                    else f"独立阶段{self.stage_only}"
                )
                print(
                    f"模式：独立 Stage {self.stage_only} 训练（非 18 场景正式主实验续跑）；"
                    f"训练场景排名 {start + 1}..{end}，固定配额 {self.stage_quota_override}，"
                    f"总轮数 {sum(self.stage_quota_override)}。"
                )

        if not self.train_files:
            raise FileNotFoundError(f"在 {self.dataset_dir} 中未找到训练场景文件。")
        if self.stage_only is not None:
            self.model_selection_protocol = stage_validation_protocol(self.stage_only)
            self.model_selection_val_files = [os.path.basename(path) for path in self.val_files]

        # 使用首个训练文件的初始订单初始化 HGNN 与 Policy 骨干网络
        sample_init_orders, _ = load_dynamic_orders_and_events(self.train_files[0], self.sheet_name)
        self.reward_mode = str(reward_mode)
        self.target_kl = float(target_kl)
        self.max_kl = float(max_kl)
        self.trainer = HPPOTrainer(
            orders=sample_init_orders,
            pool_type=self.pool_type,
            d_h=d_h,
            lr=lr,
            placement_lr=placement_lr,
            ppo_epochs=self.ppo_epochs,
            c_ent=self.c_ent,
            device=self.device,
            reward_mode=self.reward_mode,
            target_kl=self.target_kl,
            max_kl=self.max_kl,
            template_mode=self.template_mode,
            scope_mode=self.scope_mode,
        )

        self.checkpoint_payload: Optional[Dict[str, Any]] = None
        if checkpoint_in and os.path.exists(checkpoint_in):
            print(f"正在加载已有权重: {checkpoint_in}")
            self.checkpoint_payload = self.trainer.load_checkpoint(
                checkpoint_in, load_optimizer=True, restore_rng=True
            )

    def _discover_split_files(self, split: str) -> List[str]:
        """仅从已锁定的活动 V20261027 Manifest 解析场景文件。"""
        expected_count = self.dataset_contract["expected_scenarios"].get(split)
        if expected_count is None:
            raise ValueError(f"活动动态实验数据合同未定义 split={split!r}。")
        records = self.dataset_manifest.get("splits", {}).get(split, [])
        if len(records) != expected_count:
            raise ValueError(
                f"活动数据 Manifest 的 {split} 场景数错误："
                f"期望 {expected_count}，实际 {len(records)}。"
            )
        if split == "train":
            records = sorted(records, key=_scenario_scale_rank_key)
        files = [
            os.path.abspath(os.path.join(self.dataset_dir, record["filepath"]))
            for record in records
        ]
        missing = [path for path in files if not os.path.isfile(path)]
        if missing:
            raise FileNotFoundError(
                f"活动数据 Manifest 的 {split} 场景文件缺失：{missing}"
            )
        if split == "train":
            self.train_scale_keys = {
                path: _scenario_scale_rank_key(record)
                for path, record in zip(files, records)
            }
        return files

    @staticmethod
    def _capture_rng_snapshot() -> Dict[str, Any]:
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            import numpy as np
            numpy_rng = np.random.get_state()
        except ImportError:
            numpy_rng = None
        return {
            "python_rng": random.getstate(),
            "numpy_rng": numpy_rng,
            "torch_rng": torch.get_rng_state().detach().cpu(),
            "cuda_rng": [state.detach().cpu() for state in cuda_rng] if cuda_rng is not None else None,
        }

    @staticmethod
    def _restore_rng_snapshot(snapshot: Optional[Dict[str, Any]]) -> None:
        if not snapshot:
            return
        if snapshot.get("python_rng") is not None:
            random.setstate(snapshot["python_rng"])
        if snapshot.get("numpy_rng") is not None:
            try:
                import numpy as np
                np.random.set_state(snapshot["numpy_rng"])
            except ImportError:
                pass
        if snapshot.get("torch_rng") is not None:
            torch_rng = snapshot["torch_rng"]
            if isinstance(torch_rng, torch.Tensor):
                torch_rng = torch_rng.detach().cpu().to(dtype=torch.uint8)
            torch.set_rng_state(torch_rng)
        if snapshot.get("cuda_rng") is not None and torch.cuda.is_available():
            cuda_rng = [
                state.detach().cpu().to(dtype=torch.uint8)
                if isinstance(state, torch.Tensor)
                else state
                for state in snapshot["cuda_rng"]
            ]
            torch.cuda.set_rng_state_all(cuda_rng)

    def validate_resume_log(
        self,
        log_out: str,
        *,
        total_episodes: Optional[int] = None,
        checkpoint_payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Validate saved log compatibility before any resume side effects occur."""
        if not log_out or not os.path.exists(log_out):
            raise FileNotFoundError(f"未找到可校验的续训日志：{log_out}")
        with open(log_out, "r", encoding="utf-8") as f:
            past_report = json.load(f)
        saved_template_mode = past_report.get("template_mode", DEFAULT_TEMPLATE_MODE)
        if saved_template_mode != self.template_mode:
            raise RuntimeError(
                f"模板生成模式与历史日志不一致（saved={saved_template_mode!r}, active={self.template_mode!r}）；"
                "禁止混用不同动作空间模式的断点/日志。"
            )
        saved_scope_mode = past_report.get("scope_mode", DEFAULT_SCOPE_MODE)
        if saved_scope_mode != self.scope_mode:
            raise RuntimeError(
                f"受影响域模式与历史日志不一致（saved={saved_scope_mode!r}, active={self.scope_mode!r}）；"
                "禁止混用不同受影响域模式的断点/日志。"
            )
        saved_protocol = past_report.get("model_selection_protocol")
        if self.stage_only is not None:
            if saved_protocol != self.model_selection_protocol:
                raise RuntimeError(
                    f"Stage {self.stage_only} 验证选模协议与历史日志不一致；"
                    "禁止混用不同验证协议的历史日志。"
                )
            if past_report.get("stage_only") != self.stage_only:
                raise RuntimeError(
                    f"断点日志属于 Stage {past_report.get('stage_only')!r}，"
                    f"不能用于独立 Stage {self.stage_only}。"
                )
            saved_val_files = list(past_report.get("model_selection_val_files", []))
            if saved_val_files != self.model_selection_val_files:
                raise RuntimeError(
                    f"Stage {self.stage_only} 验证文件与历史日志不一致："
                    f"saved={saved_val_files}, active={self.model_selection_val_files}"
                )
        history = past_report.get("training_history", [])
        if history:
            log_episode = int(history[-1]["episode"])
            payload = checkpoint_payload if checkpoint_payload is not None else (self.checkpoint_payload or {})
            checkpoint_episode = int(payload.get("episode", log_episode))
            if checkpoint_episode < log_episode or checkpoint_episode > log_episode + 1:
                raise RuntimeError(
                    "断点与日志不一致："
                    f"checkpoint Episode={checkpoint_episode}, log Episode={log_episode}"
                )
        if total_episodes is not None:
            completed_ep = int(past_report.get("current_episode", len(history)))
            if not (0 < completed_ep < total_episodes):
                raise RuntimeError(
                    f"日志轮数 {completed_ep} 不在可续训区间 1..{total_episodes - 1}"
                )
        return past_report

    def _discover_stage_validation_files(self, stage_index: int) -> List[str]:
        """Resolve the fixed two-scenario validation window for one Stage."""
        stage = int(stage_index)
        expected_filenames = STAGE_VALIDATION_FILENAMES.get(stage)
        if expected_filenames is None:
            raise ValueError(f"未知独立阶段: {stage_index!r}。")
        records = self.dataset_manifest.get("splits", {}).get("val", [])
        paths_by_name: Dict[str, List[str]] = {}
        for record in records:
            name = os.path.basename(str(record.get("filepath", "")))
            path = os.path.abspath(os.path.join(self.dataset_dir, record["filepath"]))
            paths_by_name.setdefault(name, []).append(path)

        selected: List[str] = []
        for filename in expected_filenames:
            matches = paths_by_name.get(filename, [])
            if len(matches) != 1:
                raise ValueError(
                    f"独立 Stage {stage} 的固定验证窗口要求且仅要求一个文件: "
                    f"{filename}; 实际找到 {len(matches)} 个。"
                )
            if not os.path.isfile(matches[0]):
                raise FileNotFoundError(f"独立 Stage {stage} 验证场景缺失: {matches[0]}")
            selected.append(matches[0])
        return selected

    def _sample_curriculum_scenario(
        self,
        ep: int,
        total_episodes: int,
        rng: random.Random,
        mode: str = "curriculum",
    ) -> Tuple[str, str]:
        """按三组规模顺序执行 18 场景、5400 episode 的正式课程采样。"""
        if self.curriculum_sampler is None:
            self.curriculum_sampler = ProgressiveCurriculumSampler(
                train_files=self.train_files,
                total_episodes=total_episodes,
                base_quota=self.base_quota,
                step_quota=self.step_quota,
                seed=DEFAULT_FORMAL_SEED,
                scenario_scale_keys=self.train_scale_keys or None,
                quota_override=self.stage_quota_override,
                stage_label=self.stage_label,
            )
        effective_mode = "stage_only" if self.stage_only is not None else mode
        return self.curriculum_sampler.sample(ep, mode=effective_mode)

    def _new_evaluation_manager(self, scenario_file: str) -> DynamicEventManager:
        """Build one independent state trajectory for a fixed validation scenario."""
        init_orders, events = load_dynamic_orders_and_events(scenario_file, self.sheet_name)
        return DynamicEventManager(
            pool_type=self.pool_type,
            initial_orders=init_orders,
            events=events,
            instance_name=self.sheet_name,
            formal_mode=True,
            scope_mode=self.scope_mode,
        )

    def evaluate_on_val(self) -> Dict[str, Any]:
        """Evaluate fixed validation scenarios without altering PPO rollout state.

        每个场景只执行一条确定性 Actor 轨迹。无参考轨、无质量门、无替代交付轨。
        任一事件失败即将该场景记为自主失败，失败场景不伪造最终可行 Cmax。

        All Actor calls use ``record_rollout=False`` and ``clear_buffer=False``.
        Consequently evaluation is read-only with respect to existing training
        buffers, optimizer state, and the next PPO batch.
        """
        if not self.val_files:
            return {
                "count": 0,
                "successful_scenarios": 0,
                "total_scenarios": 0,
                "mean_cmax": float("inf"),
                "mean_actor_cmax": float("inf"),
                "worst_cmax": float("inf"),
                "var_cmax": float("inf"),
                "std_cmax": float("inf"),
                "autonomous_feasibility_rate": 0.0,
                "details": [],
            }

        results: List[Dict[str, Any]] = []
        all_raw_cmax: List[float] = []
        all_scope_ratios: List[float] = []
        successful_scenarios = 0

        # Evaluation must not update batch-normalization/dropout state either.
        eval_modules = (
            self.trainer.hgnn,
            self.trainer.manager_policy,
            self.trainer.worker_policy,
            self.trainer.shared_critic,
        )
        was_training = [module.training for module in eval_modules]
        for module in eval_modules:
            module.eval()

        try:
            with torch.inference_mode():
                for v_file in self.val_files:
                    raw_manager = self._new_evaluation_manager(v_file)

                    raw_decisions = self.trainer.collect_dynamic_episode(
                        raw_manager,
                        deterministic=True,
                        clear_buffer=False,
                        record_rollout=False,
                    )
                    expected_events = len(raw_manager.events)
                    autonomous_success = (
                        len(raw_decisions) == expected_events
                        and all(decision.committed for decision in raw_decisions)
                        and not raw_manager.pending_event_ids
                        and raw_manager.active_context is None
                    )
                    raw_cmax = float(raw_manager.current_solution.makespan) if autonomous_success else float("inf")
                    if autonomous_success:
                        successful_scenarios += 1
                        all_raw_cmax.append(raw_cmax)
                    ev_scope_ratios = [float(d.scope_ratio) for d in raw_decisions if d.committed]
                    all_scope_ratios.extend(ev_scope_ratios)

                    results.append({
                        "file": os.path.basename(v_file),
                        "final_cmax": raw_cmax,
                        "actor_cmax": raw_cmax,
                        "raw_actor_cmax": raw_cmax,
                        "autonomous_success": autonomous_success,
                        "event_count": len(raw_decisions),
                        "raw_event_count": len(raw_decisions),
                        "failed_event_count": sum(int(not d.committed) for d in raw_decisions),
                        "mean_scope_ratio": (sum(ev_scope_ratios) / len(ev_scope_ratios)) if ev_scope_ratios else 0.0,
                    })
        finally:
            for module, training in zip(eval_modules, was_training):
                module.train(training)

        if all_raw_cmax:
            mean_raw_cmax = sum(all_raw_cmax) / len(all_raw_cmax)
            worst_raw_cmax = max(all_raw_cmax)
            var_raw_cmax = sum((x - mean_raw_cmax) ** 2 for x in all_raw_cmax) / len(all_raw_cmax)
            std_raw_cmax = math.sqrt(var_raw_cmax)
        else:
            mean_raw_cmax = float("inf")
            worst_raw_cmax = float("inf")
            var_raw_cmax = float("inf")
            std_raw_cmax = float("inf")
        selection_summary = None
        if self.stage_only is not None:
            selection_summary = summarize_stage_validation_selection(self.stage_only, results)

        return {
            "count": len(results),
            "successful_scenarios": successful_scenarios,
            "total_scenarios": len(results),
            "mean_cmax": mean_raw_cmax,
            "mean_actor_cmax": mean_raw_cmax,
            "worst_cmax": worst_raw_cmax,
            "var_cmax": var_raw_cmax,
            "std_cmax": std_raw_cmax,
            "autonomous_feasibility_rate": successful_scenarios / max(1, len(results)),
            "mean_scope_ratio": (sum(all_scope_ratios) / len(all_scope_ratios)) if all_scope_ratios else 0.0,
            "details": results,
            "selection_protocol": self.model_selection_protocol,
            "selection_summary": selection_summary,
        }

    def train(
        self,
        total_episodes: Optional[int] = None,
        episodes_per_scenario: int = 400,
        eval_interval: int = 20,
        checkpoint_out: Optional[str] = None,
        latest_checkpoint_out: Optional[str] = None,
        log_out: Optional[str] = None,
        tensorboard_dir: Optional[str] = None,
        curriculum_mode: str = "curriculum",
        resume: bool = False,
        seed: int = DEFAULT_FORMAL_SEED,
    ) -> Dict[str, Any]:
        """运行多场景联合训练主循环。

        支持课程/轮询调度、逐轮日志落盘、pause.flag 暂停保存、断点续训与最优检查点筛选。
        """
        random.seed(seed)
        try:
            import numpy as np
            np.random.seed(seed)
        except ImportError:
            pass
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        rng = random.Random(seed)
        if resume and getattr(self, "checkpoint_payload", None):
            self._restore_rng_snapshot(self.checkpoint_payload)

        n_scenes = len(self.train_files)
        if total_episodes is None or total_episodes <= 0:
            total_episodes = n_scenes * episodes_per_scenario
        else:
            episodes_per_scenario = max(1, total_episodes // max(1, n_scenes))

        best_autonomous_feasibility_rate = -1.0
        best_val_cmax = float("inf")
        best_worst_val_cmax = float("inf")
        best_std_val_cmax = float("inf")
        history: List[Dict[str, Any]] = []
        val_history: List[Dict[str, Any]] = []
        start_episode = 1
        last_committed_ep = 0
        last_committed_rng = self._capture_rng_snapshot()
        last_committed_sampler_rng = None
        resumed_extra_train_file: Optional[str] = None
        manifest_path = os.path.abspath(self.dataset_contract["resolved_manifest_path"])
        method_id, code_id = resolve_trainer_identity(self.trainer)
        checkpoint_contract_meta = {
            "method_id": method_id,
            "code_id": code_id,
            "protocol_version": FORMAL_DYNAMIC_PROTOCOL_VERSION,
            "initial_solution_builder_version": INITIAL_SOLUTION_BUILDER_VERSION,
            "initial_solution_dispatch_rule": INITIAL_SOLUTION_DISPATCH_RULE,
            "stage": self.stage_only,
            "seed": int(seed),
            "dataset_contract_version": self.dataset_contract["contract_version"],
            "dataset_manifest_version": self.dataset_contract["manifest_version"],
            "dataset_manifest_path": manifest_path,
            "dataset_manifest_sha256": _sha256_file(manifest_path),
            "active_package_path": os.path.abspath(_ACTIVE_DATASET_POINTER),
            "active_package_sha256": _sha256_file(_ACTIVE_DATASET_POINTER),
            "split_learning_rate": self.trainer.lr,
            "placement_learning_rate": self.trainer.worker_lr,
            "template_mode": self.template_mode,
            "partition_generator_version": PARTITION_GENERATOR_VERSION,
            "scope_mode": self.scope_mode,
            "scope_selector_version": SCOPE_SELECTOR_VERSION,
        }
        dual_actor_semantics_version = getattr(
            self.trainer, "dual_actor_semantics_version", None
        )
        if dual_actor_semantics_version is not None:
            checkpoint_contract_meta["dual_actor_semantics_version"] = str(
                dual_actor_semantics_version
            )

        # 尝试断点续训恢复。日志和 latest checkpoint 分别原子落盘，
        # 进程若恰好在两次写入之间中断，checkpoint 最多可能比日志领先 1 轮。
        if resume and log_out and os.path.exists(log_out):
            try:
                past_report = self.validate_resume_log(
                    log_out,
                    checkpoint_payload=self.checkpoint_payload,
                )
                history = past_report.get("training_history", [])
                val_history = past_report.get("validation_history", [])
                best_autonomous_feasibility_rate = float(
                    past_report.get("best_autonomous_feasibility_rate", -1.0)
                )
                raw_best_cmax = past_report.get("best_val_cmax")
                best_val_cmax = float("inf") if raw_best_cmax is None else float(raw_best_cmax)
                raw_best_worst = past_report.get("best_worst_val_cmax")
                best_worst_val_cmax = float("inf") if raw_best_worst is None else float(raw_best_worst)
                raw_best_std = past_report.get("best_std_val_cmax")
                best_std_val_cmax = float("inf") if raw_best_std is None else float(raw_best_std)
                selection_switch = past_report.get("model_selection_switch")
                raw_committed_sampler = past_report.get("last_committed_curriculum_sampler_rng")
                if history:
                    log_episode = int(history[-1]["episode"])
                    ckpt_payload = self.checkpoint_payload or {}
                    checkpoint_episode = int(ckpt_payload.get("episode", log_episode))
                    ckpt_committed_on_ep = (
                        checkpoint_episode == log_episode + 1
                        and bool(ckpt_payload.get("ppo_updated"))
                    )
                    if ckpt_committed_on_ep:
                        # Crash occurred after saving latest_checkpoint on a PPO-update
                        # episode but before _persist_live_log: keep checkpoint_episode
                        # committed instead of rolling back and replaying its update twice.
                        if "best_autonomous_feasibility_rate" in ckpt_payload:
                            best_autonomous_feasibility_rate = float(ckpt_payload["best_autonomous_feasibility_rate"])
                        raw_ckpt_best = ckpt_payload.get("best_val_cmax")
                        if raw_ckpt_best is not None:
                            best_val_cmax = float(raw_ckpt_best)
                        raw_ckpt_worst = ckpt_payload.get("best_worst_val_cmax")
                        if raw_ckpt_worst is not None:
                            best_worst_val_cmax = float(raw_ckpt_worst)
                        raw_ckpt_std = ckpt_payload.get("best_std_val_cmax")
                        if raw_ckpt_std is not None:
                            best_std_val_cmax = float(raw_ckpt_std)
                        last_committed_ep = checkpoint_episode
                        last_committed_rng = self._capture_rng_snapshot()
                        resumed_extra_train_file = ckpt_payload.get("train_file")
                        start_episode = checkpoint_episode + 1
                        print(
                            f"  >>> [Resume] 检测到最新 PPO 更新已落盘但日志尚未写入 "
                            f"(Episode {checkpoint_episode})，直接从 Episode {start_episode} 继续。"
                        )
                    else:
                        last_updated_idx = max(
                            (idx for idx, item in enumerate(history) if item.get("ppo_updated")),
                            default=-1,
                        )
                        if last_updated_idx < len(history) - 1 or (
                            checkpoint_episode > log_episode and not ckpt_committed_on_ep
                        ):
                            history = history[: last_updated_idx + 1]
                            last_committed_ep = int(history[-1]["episode"]) if history else 0
                            val_history = [
                                vh for vh in val_history if int(vh.get("episode", 0)) <= last_committed_ep
                            ]
                            best_autonomous_feasibility_rate = -1.0
                            best_val_cmax = float("inf")
                            best_worst_val_cmax = float("inf")
                            best_std_val_cmax = float("inf")
                            for vh in val_history:
                                vh_feas = float(vh.get("autonomous_feasibility_rate", 0.0))
                                vh_cmax = vh.get("mean_actor_cmax")
                                vh_sum = vh.get("selection_summary") or {}
                                vh_worst = vh_sum.get("worst_cmax")
                                vh_std = vh_sum.get("std_cmax")
                                if (vh_worst is None or vh_std is None) and vh.get("details"):
                                    succ_vals = [
                                        float(d["raw_actor_cmax"])
                                        for d in vh["details"]
                                        if d.get("autonomous_success")
                                        and d.get("raw_actor_cmax") is not None
                                        and math.isfinite(float(d["raw_actor_cmax"]))
                                    ]
                                    if succ_vals:
                                        mu = sum(succ_vals) / len(succ_vals)
                                        vh_worst = max(succ_vals)
                                        vh_std = math.sqrt(sum((x - mu) ** 2 for x in succ_vals) / len(succ_vals))
                                if vh_cmax is not None and math.isfinite(float(vh_cmax)):
                                    if vh_feas > best_autonomous_feasibility_rate + 1e-4 or (
                                        abs(vh_feas - best_autonomous_feasibility_rate) <= 1e-4
                                        and float(vh_cmax) < best_val_cmax - _CHECKPOINT_SELECTION_EPS
                                    ):
                                        best_autonomous_feasibility_rate = vh_feas
                                        best_val_cmax = float(vh_cmax)
                                        best_worst_val_cmax = float(vh_worst) if vh_worst is not None and math.isfinite(float(vh_worst)) else float("inf")
                                        best_std_val_cmax = float(vh_std) if vh_std is not None and math.isfinite(float(vh_std)) else float("inf")
                            committed_rng = ckpt_payload.get("committed_rng")
                            if isinstance(committed_rng, dict) and int(ckpt_payload.get("last_committed_ep", -1)) == last_committed_ep:
                                self._restore_rng_snapshot(committed_rng)
                                last_committed_rng = committed_rng
                            if raw_committed_sampler is not None:
                                last_committed_sampler_rng = raw_committed_sampler
                            start_episode = last_committed_ep + 1
                            print(
                                f"  >>> [Resume] 检测到未满批采样尾段，已对齐回滚至最近 PPO 更新轮次: "
                                f"Episode {last_committed_ep}（将从 Episode {start_episode} 继续）。"
                            )
                        else:
                            last_committed_ep = log_episode
                            last_committed_rng = self._capture_rng_snapshot()
                            if past_report.get("curriculum_sampler_rng") is not None:
                                last_committed_sampler_rng = past_report.get("curriculum_sampler_rng")
                            start_episode = max(log_episode, checkpoint_episode) + 1
                            print(
                                f"  >>> [Resume] 成功从已有日志恢复！续训起始轮数: Episode {start_episode}/{total_episodes} "
                                f"(已继承历史样本 {len(history)} 条, 最优自主可行率={best_autonomous_feasibility_rate * 100:.1f}%)"
                            )
                            if checkpoint_episode == log_episode + 1:
                                print(
                                    f"  >>> [Resume] checkpoint 已包含 Episode {checkpoint_episode} 的权重状态；"
                                    "该轮日志在中断前尚未落盘，不伪造补写指标。"
                                )
            except Exception as e:
                raise RuntimeError(
                    f"续训恢复失败：{e}。已停止启动以防止覆盖历史；"
                    "如确需从头训练，请显式使用 --fresh-start。"
                ) from e

        if self.curriculum_sampler is None:
            self.curriculum_sampler = ProgressiveCurriculumSampler(
                train_files=self.train_files,
                total_episodes=total_episodes,
                base_quota=self.base_quota,
                step_quota=self.step_quota,
                seed=seed,
                scenario_scale_keys=self.train_scale_keys or None,
                quota_override=self.stage_quota_override,
                stage_label=self.stage_label,
            )
        if resume and (history or resumed_extra_train_file):
            counts = [0] * len(self.train_files)
            train_basenames = [os.path.basename(f) for f in self.train_files]
            for h in history:
                tf = h.get("train_file")
                if tf in train_basenames:
                    counts[train_basenames.index(tf)] += 1
            if resumed_extra_train_file and resumed_extra_train_file in train_basenames:
                counts[train_basenames.index(resumed_extra_train_file)] += 1
            self.curriculum_sampler.set_counts(counts)
            if resume and log_out and os.path.exists(log_out):
                try:
                    with open(log_out, "r", encoding="utf-8") as f:
                        past_report_rng = json.load(f)
                    past_rng_raw = (
                        last_committed_sampler_rng
                        if last_committed_sampler_rng is not None
                        else past_report_rng.get("curriculum_sampler_rng")
                    )
                    if past_rng_raw is not None:
                        self.curriculum_sampler.rng.setstate(
                            (int(past_rng_raw[0]), tuple(int(x) for x in past_rng_raw[1]), past_rng_raw[2])
                        )
                except Exception:
                    pass
            print(
                f"  >>> [Resume] 成功恢复 {len(self.train_files)} 个训练算例的采样计数，"
                f"当前已完成轮数: {sum(counts)}/{total_episodes}"
            )
        if last_committed_sampler_rng is None and self.curriculum_sampler is not None:
            st = self.curriculum_sampler.rng.getstate()
            last_committed_sampler_rng = [st[0], list(st[1]), st[2]]

        writer = None
        if tensorboard_dir:
            # 统一锁定单一运行目录 active_run：
            run_dir = os.path.join(tensorboard_dir, "active_run")
            if not resume:
                # 全新开始新进程时，清理历史事件文件，确保 TensorBoard 曲线从 Episode 1 全新绘制
                if os.path.exists(run_dir):
                    for f in os.listdir(run_dir):
                        if f.startswith("events.out.tfevents"):
                            try:
                                os.remove(os.path.join(run_dir, f))
                            except Exception:
                                pass
            os.makedirs(run_dir, exist_ok=True)
            has_existing_events = any(
                f.startswith("events.out.tfevents") for f in os.listdir(run_dir)
            )
            if SummaryWriter is not None:
                writer = SummaryWriter(log_dir=run_dir)
                print(f"TensorBoard 实时监控已就绪，统一日志目录: {run_dir}")
                # 新建子目录且存在历史日志时回填历史指标
                if resume and history and not has_existing_events:
                    print(f"  >>> [TensorBoard] 正在快速同步回填历史 {len(history)} 轮训练曲线与 {len(val_history)} 轮评估曲线...")
                    for h in history:
                        h_ep = h.get("episode", 0)
                        if "final_cmax" in h:
                            writer.add_scalar("Train/Makespan_Cmax", h["final_cmax"], h_ep)
                        if "mean_reward" in h:
                            writer.add_scalar("Train/Mean_Reward", h["mean_reward"], h_ep)
                        if "trainable_events" in h:
                            writer.add_scalar("Train/Trainable_Events", h["trainable_events"], h_ep)
                        if "committed_events" in h:
                            writer.add_scalar("Train/Committed_Events", h["committed_events"], h_ep)
                        loss_h = h.get("loss", {})
                        if loss_h and bool(h.get("ppo_updated", True)):
                            if "total_loss" in loss_h:
                                writer.add_scalar("Train/Total_Loss", loss_h.get("total_loss", 0.0), h_ep)
                            if "m_policy_loss" in loss_h:
                                writer.add_scalar("Train/Manager_Policy_Loss", loss_h.get("m_policy_loss", 0.0), h_ep)
                            if "m_val_loss" in loss_h:
                                writer.add_scalar("Train/Manager_Value_Loss", loss_h.get("m_val_loss", 0.0), h_ep)
                            if "w_policy_loss" in loss_h:
                                writer.add_scalar("Train/Worker_Policy_Loss", loss_h.get("w_policy_loss", 0.0), h_ep)
                            if "w_val_loss" in loss_h:
                                writer.add_scalar("Train/Worker_Value_Loss", loss_h.get("w_val_loss", 0.0), h_ep)
                            if "m_clip_fraction" in loss_h:
                                writer.add_scalar("Train/Manager_Clip_Fraction", loss_h.get("m_clip_fraction", 0.0), h_ep)
                            if "w_clip_fraction" in loss_h:
                                writer.add_scalar("Train/Worker_Clip_Fraction", loss_h.get("w_clip_fraction", 0.0), h_ep)
                            if "m_approx_kl" in loss_h:
                                writer.add_scalar("Train/Manager_Approx_KL", loss_h.get("m_approx_kl", 0.0), h_ep)
                            if "w_approx_kl" in loss_h:
                                writer.add_scalar("Train/Worker_Approx_KL", loss_h.get("w_approx_kl", 0.0), h_ep)
                            if "m_ratio_mean" in loss_h:
                                writer.add_scalar("Train/Manager_Ratio_Mean", loss_h.get("m_ratio_mean", 1.0), h_ep)
                            if "w_ratio_mean" in loss_h:
                                writer.add_scalar("Train/Worker_Ratio_Mean", loss_h.get("w_ratio_mean", 1.0), h_ep)
                            if "grad_norm" in loss_h:
                                writer.add_scalar("Train/Grad_Norm", loss_h.get("grad_norm", 0.0), h_ep)
                            if "c_ent" in loss_h:
                                writer.add_scalar("Train/Entropy_Coeff", float(loss_h.get("c_ent", 0.0)), h_ep)
                            if "kl_early_stopped" in loss_h:
                                writer.add_scalar("Train/KL_Early_Stopped", float(loss_h.get("kl_early_stopped", 0.0)), h_ep)
                            if "ppo_epochs_completed" in loss_h:
                                writer.add_scalar("Train/PPO_Epochs_Completed", float(loss_h.get("ppo_epochs_completed", 4.0)), h_ep)
                    for vh in val_history:
                        vh_ep = vh.get("episode", 0)
                        if "mean_actor_cmax" in vh:
                            writer.add_scalar("Val/Actor_Makespan_Cmax", vh["mean_actor_cmax"], vh_ep)
                        if "autonomous_feasibility_rate" in vh:
                            writer.add_scalar(
                                "Val/Autonomous_Feasibility_Rate_Percent",
                                vh["autonomous_feasibility_rate"] * 100.0,
                                vh_ep,
                            )
                    writer.flush()
                    print("  >>> [TensorBoard] 历史全量曲线同步完成！")
            else:
                print("未检测到 torch.utils.tensorboard，跳过 TensorBoard 写入。")

        print(
            f"=== 开始 HPPO 多场景训练: 训练算例数 {n_scenes}, 每订单/算例目标 {episodes_per_scenario} 轮, "
            f"计划总轮数 {total_episodes} (起始 Ep {start_episode}), 模式: {curriculum_mode.upper()}, "
            f"验证算例: {len(self.val_files)} ==="
        )
        print("提示：支持随时按 Ctrl+C 或创建 'pause.flag' 优雅暂停训练；训练曲线每轮实时原子落盘，绝不丢数据。\n")

        def _persist_live_log(current_ep: int, is_paused: bool = False):
            """实时将当前曲线与总结写入 JSON 文件，采用原子写出防止中断时损坏。"""
            if not log_out:
                return
            log_out_abs = os.path.abspath(log_out)
            os.makedirs(os.path.dirname(log_out_abs), exist_ok=True)
            report_data = {
                "total_episodes": total_episodes,
                "episodes_per_scenario": episodes_per_scenario,
                "current_episode": current_ep,
                "status": "PAUSED" if is_paused else ("COMPLETED" if current_ep >= total_episodes else "RUNNING"),
                "curriculum_mode": curriculum_mode,
                "run_scope": "INDEPENDENT_STAGE_ONLY" if self.stage_only is not None else "FULL_FORMAL_CURRICULUM",
                "stage_only": self.stage_only,
                "method_id": method_id,
                "code_id": code_id,
                "protocol_version": FORMAL_DYNAMIC_PROTOCOL_VERSION,
                "initial_solution_builder_version": INITIAL_SOLUTION_BUILDER_VERSION,
                "initial_solution_dispatch_rule": INITIAL_SOLUTION_DISPATCH_RULE,
                "dual_actor_semantics_version": dual_actor_semantics_version,
                "split_learning_rate": self.trainer.lr,
                "placement_learning_rate": self.trainer.worker_lr,
                "template_mode": self.template_mode,
                "partition_generator_version": PARTITION_GENERATOR_VERSION,
                "scope_mode": self.scope_mode,
                "scope_selector_version": SCOPE_SELECTOR_VERSION,
                "seed": int(seed),
                # 实验复现绑定：B 规则、Manifest 版本及源输入哈希必须和
                # 每一份逐轮日志一起落盘，不能仅由目录名称或人工说明推断。
                "dataset_contract_version": self.dataset_contract["contract_version"],
                "dataset_manifest_version": self.dataset_contract["manifest_version"],
                "dataset_manifest_path": self.dataset_contract["resolved_manifest_path"],
                "dataset_manifest_sha256": checkpoint_contract_meta["dataset_manifest_sha256"],
                "active_package_path": checkpoint_contract_meta["active_package_path"],
                "active_package_sha256": checkpoint_contract_meta["active_package_sha256"],
                "source_workbook_sha256": self.dataset_contract["source_workbook"]["sha256"],
                "training_curriculum_policy": self.training_curriculum_policy,
                "train_scenes_count": len(self.train_files),
                "val_scenes_count": len(self.val_files),
                "curriculum_quotas": self.curriculum_sampler.quotas if self.curriculum_sampler else [],
                "curriculum_counts": self.curriculum_sampler.counts if self.curriculum_sampler else [],
                "curriculum_sampler_rng": (
                    [
                        self.curriculum_sampler.rng.getstate()[0],
                        list(self.curriculum_sampler.rng.getstate()[1]),
                        self.curriculum_sampler.rng.getstate()[2],
                    ]
                    if self.curriculum_sampler
                    else None
                ),
                "last_committed_curriculum_sampler_rng": last_committed_sampler_rng,
                "curriculum_scale_rank_plan": self.curriculum_sampler.scale_rank_plan if self.curriculum_sampler else [],
                "model_selection_protocol": self.model_selection_protocol,
                "model_selection_val_files": self.model_selection_val_files,
                "best_autonomous_feasibility_rate": best_autonomous_feasibility_rate,
                "best_val_cmax": best_val_cmax if math.isfinite(best_val_cmax) else None,
                "best_worst_val_cmax": best_worst_val_cmax if math.isfinite(best_worst_val_cmax) else None,
                "best_std_val_cmax": best_std_val_cmax if math.isfinite(best_std_val_cmax) else None,
                                "reward_scale": self.reward_scale,
                "checkpoint_out": checkpoint_out,
                "latest_checkpoint_out": latest_checkpoint_out,
                "training_history": history,
                "validation_history": val_history,
            }
            tmp_path = log_out_abs + ".tmp"
            try:
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(report_data, f, ensure_ascii=False, indent=2)
                if os.path.exists(log_out_abs):
                    try:
                        os.replace(tmp_path, log_out_abs)
                    except OSError:
                        with open(log_out_abs, "w", encoding="utf-8") as f:
                            json.dump(report_data, f, ensure_ascii=False, indent=2)
                else:
                    os.rename(tmp_path, log_out_abs)
            except Exception as exc:
                print(f"[警告] 实时日志落盘波动: {exc}")

        pause_flag_file = os.path.join(_ROOT_DIR, "pause.flag")
        paused_requested = False
        last_executed_ep = start_episode - 1
        scenarios_in_batch = 0
        last_loss_dict: Dict[str, float] = {}

        try:
            for ep in range(start_episode, total_episodes + 1):
                # 检测外部文件暂停指令
                if os.path.exists(pause_flag_file):
                    print(f"\n[检测到 pause.flag 暂停请求文件] 正在优雅暂停训练...")
                    try:
                        os.remove(pause_flag_file)
                    except Exception:
                        pass
                    paused_requested = True
                    break
                last_executed_ep = ep

                # 依据 Bengio 2009 课程学习难度阶梯挑选训练场景
                train_file, stage_tag = self._sample_curriculum_scenario(
                    ep=ep,
                    total_episodes=total_episodes,
                    rng=rng,
                    mode=curriculum_mode,
                )
                init_orders, events = load_dynamic_orders_and_events(train_file, self.sheet_name)
                manager = DynamicEventManager(
                    pool_type=self.pool_type,
                    initial_orders=init_orders,
                    events=events,
                    instance_name=self.sheet_name,
                    formal_mode=True,
                    scope_mode=self.scope_mode,
                )

                # 多场景经验累积机制 (Rollout Scenarios Accumulation)
                # 仅在每个累积周期的首个场景清理经验池，跨多个场景收集轨迹，以增强 PPO batch 统计鲁棒性与重要性采样方差
                scenarios_in_batch += 1
                is_batch_start = (scenarios_in_batch == 1)

                # 收集纯自主同策略探索轨迹；无质量门、无参考解回退。
                decisions = self.trainer.collect_dynamic_episode(
                    manager,
                    deterministic=False,
                    reward_scale=self.reward_scale,
                    clear_buffer=is_batch_start,
                )

                # 检查是否满足多场景累积更新条件
                should_update = (scenarios_in_batch >= self.rollout_scenarios) or (ep == total_episodes)
                batch_scenarios_before_update = scenarios_in_batch
                manager_buffer_before_update = len(self.trainer.manager_buffer)
                worker_buffer_before_update = len(self.trainer.worker_buffer)
                if should_update:
                    # 动态阶段过渡学习率调节 (Transition LR Annealing & Warmup)
                    if self.stage_only is not None:
                        cur_lr_mult = compute_stage_only_lr_multiplier(ep, total_episodes)
                    elif self.curriculum_sampler and hasattr(self.curriculum_sampler, "thresholds"):
                        cur_lr_mult = compute_transition_lr_multiplier(ep, self.curriculum_sampler.thresholds)
                    else:
                        cur_lr_mult = 1.0
                    if hasattr(self.trainer, "set_lr_multiplier"):
                        self.trainer.set_lr_multiplier(cur_lr_mult)

                    # 只有真正执行 PPO 更新的 episode 才保存 loss。以前把
                    # last_loss_dict 复制到每一个累积 episode，造成价值损失和
                    # KL 曲线被重复点伪造为连续训练信号。
                    loss_dict = self.trainer.update_policies()
                    ppo_updated = bool(loss_dict)
                    if ppo_updated:
                        last_loss_dict = loss_dict.copy()
                    scenarios_in_batch = 0
                    self.trainer.step_entropy_anneal()
                    last_committed_ep = ep
                    last_committed_rng = self._capture_rng_snapshot()
                    if self.curriculum_sampler is not None:
                        st = self.curriculum_sampler.rng.getstate()
                        last_committed_sampler_rng = [st[0], list(st[1]), st[2]]
                else:
                    loss_dict = {}
                    ppo_updated = False
                    cur_lr_mult = (
                        compute_stage_only_lr_multiplier(ep, total_episodes)
                        if self.stage_only is not None
                        else (compute_transition_lr_multiplier(ep, self.curriculum_sampler.thresholds) if self.curriculum_sampler else 1.0)
                    )

                # 控制台可展示最近一次更新的诊断，但它不进入 JSON/TensorBoard
                # 曲线，避免把同一更新重复解释为多次梯度步骤。
                display_loss_dict = loss_dict if ppo_updated else last_loss_dict

                committed_count = sum(int(d.committed) for d in decisions)
                trainable_count = sum(int(d.trainable) for d in decisions)
                mean_ep_reward = sum(d.reward for d in decisions) / max(1, len(decisions))
                committed_ratios = [float(d.scope_ratio) for d in decisions if d.committed]
                mean_ep_scope_ratio = (sum(committed_ratios) / len(committed_ratios)) if committed_ratios else 0.0

                ep_record = {
                    "episode": ep,
                    "curriculum_stage": stage_tag,
                    "train_file": os.path.basename(train_file),
                    "mean_scope_ratio": mean_ep_scope_ratio,
                    "committed_events": committed_count,
                    "trainable_events": trainable_count,
                    "manager_buffer_size": len(self.trainer.manager_buffer),
                    "worker_buffer_size": len(self.trainer.worker_buffer),
                    "ppo_updated": ppo_updated,
                    "rollout_batch_scenarios": batch_scenarios_before_update if should_update else scenarios_in_batch,
                    "manager_buffer_size_before_update": manager_buffer_before_update if should_update else None,
                    "worker_buffer_size_before_update": worker_buffer_before_update if should_update else None,
                    "mean_reward": mean_ep_reward,
                    "final_cmax": float(manager.current_solution.makespan),
                    "lr_multiplier": cur_lr_mult,
                    "loss": loss_dict,
                }
                history.append(ep_record)

                # 记录 TensorBoard 训练指标并即刻 flush
                if writer is not None:
                    writer.add_scalar("Train/Makespan_Cmax", manager.current_solution.makespan, ep)
                    writer.add_scalar("Train/Mean_Reward", mean_ep_reward, ep)
                    writer.add_scalar("Train/LR_Multiplier", cur_lr_mult, ep)
                    writer.add_scalar("Train/Manager_LR", self.trainer.lr * cur_lr_mult, ep)
                    writer.add_scalar("Train/Worker_LR", self.trainer.worker_lr * cur_lr_mult, ep)
                    if ppo_updated:
                        writer.add_scalar("Train/Total_Loss", loss_dict.get("total_loss", 0.0), ep)
                        writer.add_scalar("Train/Manager_Policy_Loss", loss_dict.get("m_policy_loss", 0.0), ep)
                        writer.add_scalar("Train/Manager_Value_Loss", loss_dict.get("m_val_loss", 0.0), ep)
                        writer.add_scalar("Train/Worker_Policy_Loss", loss_dict.get("w_policy_loss", 0.0), ep)
                        writer.add_scalar("Train/Worker_Value_Loss", loss_dict.get("w_val_loss", 0.0), ep)
                        writer.add_scalar("Train/Manager_Clip_Fraction", loss_dict.get("m_clip_fraction", 0.0), ep)
                        writer.add_scalar("Train/Worker_Clip_Fraction", loss_dict.get("w_clip_fraction", 0.0), ep)
                        writer.add_scalar("Train/Manager_Approx_KL", loss_dict.get("m_approx_kl", 0.0), ep)
                        writer.add_scalar("Train/Worker_Approx_KL", loss_dict.get("w_approx_kl", 0.0), ep)
                        writer.add_scalar("Train/Manager_Ratio_Mean", loss_dict.get("m_ratio_mean", 1.0), ep)
                        writer.add_scalar("Train/Worker_Ratio_Mean", loss_dict.get("w_ratio_mean", 1.0), ep)
                        writer.add_scalar("Train/Grad_Norm", loss_dict.get("grad_norm", 0.0), ep)
                        writer.add_scalar("Train/Entropy_Coeff", float(self.trainer.c_ent), ep)
                        writer.add_scalar("Train/KL_Early_Stopped", float(loss_dict.get("kl_early_stopped", 0.0)), ep)
                        writer.add_scalar("Train/PPO_Epochs_Completed", float(loss_dict.get("ppo_epochs_completed", 4.0)), ep)
                    writer.add_scalar("Train/Trainable_Events", trainable_count, ep)
                    writer.add_scalar("Train/Committed_Events", committed_count, ep)
                    writer.add_scalar("Train/Mean_Scope_Ratio", mean_ep_scope_ratio, ep)
                    writer.flush()

                if ep % max(1, eval_interval // 2) == 0 or ep == total_episodes or should_update:
                    m_pl = display_loss_dict.get('m_policy_loss', 0.0)
                    w_pl = display_loss_dict.get('w_policy_loss', 0.0)
                    m_cf = display_loss_dict.get('m_clip_fraction', 0.0) * 100.0
                    w_cf = display_loss_dict.get('w_clip_fraction', 0.0) * 100.0
                    m_kl = display_loss_dict.get('m_approx_kl', 0.0)
                    w_kl = display_loss_dict.get('w_approx_kl', 0.0)
                    upd_tag = "[PPO更新]" if should_update else f"[累积 {scenarios_in_batch}/{self.rollout_scenarios}]"
                    print(
                        f"Episode {ep:03d}/{total_episodes}: [{stage_tag}] {upd_tag} 场景={os.path.basename(train_file)} | "
                        f"样本={trainable_count}/{len(decisions)} | "
                        f"Cmax={manager.current_solution.makespan:.1f} | "
                        f"Scope={mean_ep_scope_ratio * 100.0:.1f}% | "
                        f"P_Loss(M/W)={m_pl:.4f}/{w_pl:.4f} | "
                        f"KL(M/W)={m_kl:.2e}/{w_kl:.2e} | "
                        f"Clip(M/W)={m_cf:.1f}%/{w_cf:.1f}%"
                    )

                # 周期性验证评估（纯双 Actor 策略评估）
                if ep % eval_interval == 0 or ep == total_episodes:
                    val_res = self.evaluate_on_val()
                    safe_mean_cmax = val_res["mean_cmax"] if math.isfinite(float(val_res["mean_cmax"])) else None
                    safe_mean_actor_cmax = (
                        val_res["mean_actor_cmax"] if math.isfinite(float(val_res["mean_actor_cmax"])) else None
                    )
                    val_record = {
                        "episode": ep,
                        "mean_cmax": safe_mean_cmax,
                        "mean_actor_cmax": safe_mean_actor_cmax,
                        "autonomous_feasibility_rate": val_res["autonomous_feasibility_rate"],
                        "details": val_res["details"],
                        "selection_protocol": val_res.get("selection_protocol"),
                        "selection_summary": val_res.get("selection_summary"),
                    }
                    val_history.append(val_record)
                    print(
                        f"  >>> [Validation @ Ep {ep:03d}] Actor Cmax={val_res['mean_actor_cmax']:.1f} min | "
                        f"完整自主可行率={val_res['autonomous_feasibility_rate'] * 100:.1f}%"
                    )
                    if val_res.get("details"):
                        sc_infos = [
                            f"{d['file'].replace('.xlsx','')}: Cmax={d['raw_actor_cmax']:.1f}, success={int(d['autonomous_success'])}"
                            for d in val_res["details"]
                        ]
                        print("      阶梯算例明细: " + " | ".join(sc_infos))

                    if writer is not None:
                        writer.add_scalar("Val/Actor_Makespan_Cmax", val_res["mean_actor_cmax"], ep)
                        writer.add_scalar("Val/Autonomous_Feasibility_Rate_Percent", val_res["autonomous_feasibility_rate"] * 100.0, ep)
                        writer.add_scalar("Val/Autonomous_Feasibility_Percent", val_res["autonomous_feasibility_rate"] * 100.0, ep)
                        writer.flush()

                    # 选模规则：先比自主可行率，可行率相同时按验证集平均 Cmax 最优排序。
                    is_improved = False
                    feasibility_rate = float(val_res["autonomous_feasibility_rate"])
                    actor_cmax = float(val_res["mean_actor_cmax"])
                    worst_cmax = float(val_res["worst_cmax"])
                    std_cmax = float(val_res["std_cmax"])
                    successful_cnt = int(val_res["successful_scenarios"])
                    total_val_cnt = int(val_res["total_scenarios"])
                    selection_summary = val_res.get("selection_summary")
                    if self.stage_only is not None:
                        if selection_summary is None:
                            raise RuntimeError(
                                f"Stage {self.stage_only} 两场景选模未生成验证摘要。"
                            )
                        is_improved = is_stage_validation_candidate_better(
                            candidate=selection_summary,
                            best_mean_cmax=best_val_cmax,
                            best_worst_cmax=best_worst_val_cmax,
                            best_feasibility_rate=best_autonomous_feasibility_rate,
                            best_std_cmax=best_std_val_cmax,
                        )
                    else:
                        is_improved = _is_validation_metrics_better(
                            eligible=(successful_cnt > 0 and math.isfinite(actor_cmax)),
                            cand_feasibility_rate=feasibility_rate,
                            cand_mean_cmax=actor_cmax,
                            best_feasibility_rate=best_autonomous_feasibility_rate,
                            best_mean_cmax=best_val_cmax,
                        )

                    if is_improved:
                        if self.stage_only is not None:
                            cand_best_feas = float(selection_summary["feasibility_rate"])
                            cand_best_val = float(selection_summary["mean_cmax"])
                            cand_best_worst = float(selection_summary["worst_cmax"])
                            cand_best_std = float(selection_summary["std_cmax"])
                            succ_cnt = int(selection_summary["successful_scenarios"])
                            tot_cnt = int(selection_summary["total_scenarios"])
                        else:
                            cand_best_feas = feasibility_rate
                            cand_best_val = actor_cmax
                            cand_best_worst = worst_cmax
                            cand_best_std = std_cmax
                            succ_cnt = successful_cnt
                            tot_cnt = total_val_cnt
                        save_ok = True
                        if checkpoint_out:
                            try:
                                saved_path = self.trainer.save_checkpoint(
                                    checkpoint_out,
                                    extra_meta={
                                        **checkpoint_contract_meta,
                                        "episode": ep,
                                        "model_selection_protocol": self.model_selection_protocol,
                                        "model_selection_val_files": self.model_selection_val_files,
                                        "best_autonomous_feasibility_rate": cand_best_feas,
                                        "best_val_cmax": cand_best_val,
                                        "best_worst_val_cmax": cand_best_worst,
                                        "best_std_val_cmax": cand_best_std,
                                    },
                                )
                                if self.stage_only is not None:
                                    print(
                                        f"  >>> [Checkpoint] 刷新 Stage {self.stage_only} 验证集最优策略！{succ_cnt}/{tot_cnt} 可行，平均 Cmax={cand_best_val:.1f} min -> 已导出: {saved_path}"
                                    )
                                else:
                                    print(
                                        f"  >>> [Checkpoint] 刷新最优自主策略！完整可行率={cand_best_feas * 100:.1f}%, 平均 Actor Cmax={cand_best_val:.1f} min -> 已导出: {saved_path}"
                                    )
                            except Exception as best_err:
                                save_ok = False
                                print(f"[警告] 最优策略权重写入失败 ({best_err})，已保持上一已落盘最优指标。")
                        if save_ok:
                            best_autonomous_feasibility_rate = cand_best_feas
                            best_val_cmax = cand_best_val
                            best_worst_val_cmax = cand_best_worst
                            best_std_val_cmax = cand_best_std

                # 验证与最佳指标更新后再保存 latest checkpoint 并紧接着落盘实时日志
                if latest_checkpoint_out:
                    try:
                        self.trainer.save_checkpoint(
                            latest_checkpoint_out,
                            extra_meta={
                                **checkpoint_contract_meta,
                                "episode": ep,
                                "train_file": os.path.basename(train_file),
                                "ppo_updated": bool(ppo_updated),
                                "last_committed_ep": int(last_committed_ep),
                                "committed_rng": last_committed_rng,
                                "curriculum_stage": stage_tag,
                                "model_selection_protocol": self.model_selection_protocol,
                                "model_selection_val_files": self.model_selection_val_files,
                                "best_autonomous_feasibility_rate": best_autonomous_feasibility_rate,
                                "best_val_cmax": best_val_cmax,
                                "best_worst_val_cmax": best_worst_val_cmax,
                                "best_std_val_cmax": best_std_val_cmax,
                            },
                        )
                    except Exception as ckpt_err:
                        print(f"[提示] 最新断点落盘临时受限 ({ckpt_err})，不影响训练正常推进。")

                # 每一轮结束都执行实时中途曲线落盘
                _persist_live_log(current_ep=ep, is_paused=False)

        except KeyboardInterrupt:
            print(f"\n\n[检测到用户 Ctrl+C 按键中断] 正在优雅暂停并保护现场...")
            paused_requested = True

        # 退出循环后最终保护性落盘
        _persist_live_log(current_ep=last_executed_ep, is_paused=paused_requested)

        if writer is not None:
            writer.flush()
            writer.close()

        if paused_requested:
            print(f"\n========================================================")
            print(f"  训练已安全暂停在 Episode {last_executed_ep}！")
            if latest_checkpoint_out:
                print(f"  最新权重断点已保存至: {latest_checkpoint_out}")
            if log_out:
                print(f"  当前最新曲线日志已落盘至: {log_out}")
            print(f"  续训方法：下次启动时追加 '--resume' 参数即可无缝继续！")
            print(f"========================================================\n")
        else:
            print(f"\n=== HPPO 训练全部完成！总轮数: {total_episodes} ===")

        return {
            "total_episodes": total_episodes,
            "episodes_per_scenario": episodes_per_scenario,
            "completed_episodes": last_executed_ep,
            "status": "PAUSED" if paused_requested else "COMPLETED",
            "train_scenes_count": len(self.train_files),
            "val_scenes_count": len(self.val_files),
            "model_selection_protocol": self.model_selection_protocol,
            "model_selection_val_files": self.model_selection_val_files,
            "best_autonomous_feasibility_rate": best_autonomous_feasibility_rate,
            "best_val_cmax": best_val_cmax,
            "best_worst_val_cmax": best_worst_val_cmax if best_worst_val_cmax != float("inf") else None,
            "best_std_val_cmax": best_std_val_cmax if best_std_val_cmax != float("inf") else None,
            "reward_scale": self.reward_scale,
            "checkpoint_out": checkpoint_out,
            "latest_checkpoint_out": latest_checkpoint_out,
            "training_history": history,
            "validation_history": val_history,
        }


def main():
    parser = argparse.ArgumentParser(description="PCB 多场景动态调度 HPPO 训练驱动器")
    parser.add_argument(
        "--dataset-dir",
        default=None,
        help="活动 V20261027 三组动态场景集根目录；省略时按活动数据合同解析，其他目录会被拒绝",
    )
    parser.add_argument("--sheet", default="Sheet1", help="目标实例工作表名，如 Sheet1")
    parser.add_argument("--episodes", type=int, default=None, help="仅用于单算例调试；独立 Stage 训练始终采用每组 1800 轮循环预设配额（s1..s6 依次循环，每轮循环更新一次 PPO）")
    parser.add_argument("--episodes-per-scenario", "--episodes-per-order", dest="episodes_per_scenario", type=int, default=300, help="每个订单/算例的平均训练轮数（默认 300 轮）")
    parser.add_argument("--base-quota", type=int, default=300, help="每个算例的目标配额（默认 300 轮，6 算例共 1800 轮）")
    parser.add_argument("--step-quota", type=int, default=0, help="算例难度递增步长（循环模式默认 0）")
    parser.add_argument("--c-ent", type=float, default=FORMAL_DYNAMIC_C_ENT, help=f"{FORMAL_DYNAMIC_PROTOCOL_VERSION} 动作熵探索奖励初始系数（默认 {FORMAL_DYNAMIC_C_ENT}）")
    parser.add_argument("--eval-interval", type=int, default=10, help="验证集评估周期")
    parser.add_argument("--d-h", type=int, default=32, help="HGNN 特征维度")
    parser.add_argument("--lr", type=float, default=FORMAL_DYNAMIC_LR, help=f"{FORMAL_DYNAMIC_PROTOCOL_VERSION} Split/HGNN/Critic 学习率（默认 {FORMAL_DYNAMIC_LR}）")
    parser.add_argument("--placement-lr", type=float, default=FORMAL_DYNAMIC_PLACEMENT_LR, help=f"{FORMAL_DYNAMIC_PROTOCOL_VERSION} PlacementPolicy 学习率（默认 {FORMAL_DYNAMIC_PLACEMENT_LR}）")
    parser.add_argument("--ppo-epochs", type=int, default=4, help="PPO 每轮经验重用迭代优化 Epoch 数（默认 4）")
    parser.add_argument("--reward-scale", type=float, default=FORMAL_DYNAMIC_REWARD_SCALE, help=f"{FORMAL_DYNAMIC_PROTOCOL_VERSION} 回报保序缩放因子（默认 {FORMAL_DYNAMIC_REWARD_SCALE}）")
    parser.add_argument("--reward-mode", default="scaled_relative", choices=["scaled_relative", "normalized_relative", "relative"], help="Reward calculation mode")
    parser.add_argument("--max-kl", type=float, default=0.15, help="PPO KL Early-Stopping 阈值（默认 0.15 杜绝策略发散）")
    parser.add_argument("--target-kl", type=float, default=0.05, help="PPO Target KL divergence")
    _DEFAULT_EXP_DIR = os.path.join(_ROOT_DIR, "result")
    parser.add_argument("--checkpoint-in", help="仅保留给单算例调试；独立 Stage 禁止外部初始权重")
    parser.add_argument("--checkpoint-out", default=None, help="最优 Checkpoint 导出路径；Stage 模式默认写入 result/主算法/stageN/seed_S/")
    parser.add_argument("--latest-checkpoint-out", default=None, help="同 Stage 中断续训的最新断点路径")
    parser.add_argument("--log-out", default=None, help="实时训练报告 JSON 导出路径")
    parser.add_argument("--tensorboard-dir", default=None, help="TensorBoard 日志目录")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="计算设备 (cuda/cpu)")
    parser.add_argument(
        "--seed",
        type=int,
        choices=FORMAL_SEEDS,
        default=DEFAULT_FORMAL_SEED,
        help=f"正式随机种子（{list(FORMAL_SEEDS)}，默认 {DEFAULT_FORMAL_SEED}）",
    )
    parser.add_argument("--max-train-scenarios", type=int, default=None, help="使用的最大训练算例数量（默认全量 18 个）")
    parser.add_argument("--max-val-scenarios", type=int, default=None, help="使用的最大验证算例数量（默认全量 6 个）")
    run_scope = parser.add_mutually_exclusive_group(required=True)
    run_scope.add_argument("--scenario-file", default=None, help="指定单个活动数据集算例，仅用于调试")
    run_scope.add_argument("--stage-only", type=int, choices=[1, 2, 3], default=None, help="主实验必选：从随机初始化独立训练指定组（6算例跑1800轮，s1..s6循环，过完一整轮循环6个算例更新一次PPO，共300次PPO更新）")
    parser.add_argument("--curriculum-mode", default="curriculum", choices=["curriculum", "round_robin", "sequential", "uniform"], help="采样调度模式：'curriculum' 启用三组渐进课程学习；'round_robin' 轮流循环遍历；'sequential' 按算例顺序串行训练；'uniform' 纯随机均匀采样")
    parser.add_argument("--rollout-scenarios", type=int, default=6, help="PPO 经验累积场景数（默认 6：s1到s6完成一次循环更新一次 PPO，共 300 次更新）")
    parser.add_argument("--resume", action="store_true", help="是否从上次中断的断点和日志继续训练")
    parser.add_argument("--fresh-start", action="store_true", help="强制从第 1 轮全新开始（忽略已有断点与日志）")
    parser.add_argument(
        "--template-mode",
        default=DEFAULT_TEMPLATE_MODE,
        choices=list(VALID_TEMPLATE_MODES),
        help="拆批模板生成模式：exact_dominance（精确非支配，默认）或 unpruned（全划分对照）",
    )
    parser.add_argument(
        "--scope-mode",
        default=DEFAULT_SCOPE_MODE,
        choices=list(VALID_SCOPE_MODES),
        help="受影响域选择模式：causal_physics（基于负荷均衡与完工下界的确定性选域，默认）、zero、full_tail",
    )

    args = parser.parse_args(argv)

    if args.stage_only is not None and args.checkpoint_in:
        parser.error("独立 Stage 不允许 --checkpoint-in；仅允许通过本 Stage 自身的 --resume/自动断点恢复继续同一次训练。")

    if args.stage_only is not None:
        default_run_dir = os.path.join(
            _ROOT_DIR,
            "result",
            "主算法",
            f"stage{args.stage_only}",
            f"seed_{args.seed}",
        )
        args.checkpoint_out = args.checkpoint_out or os.path.join(default_run_dir, f"stage{args.stage_only}_best.pt")
        args.latest_checkpoint_out = args.latest_checkpoint_out or os.path.join(default_run_dir, f"stage{args.stage_only}_latest.pt")
        args.log_out = args.log_out or os.path.join(default_run_dir, f"stage{args.stage_only}_train_log.json")
        args.tensorboard_dir = args.tensorboard_dir or os.path.join(default_run_dir, "tensorboard")
    else:
        debug_run_dir = os.path.join(_DEFAULT_EXP_DIR, "debug_single_scenario")
        args.checkpoint_out = args.checkpoint_out or os.path.join(debug_run_dir, "best.pt")
        args.latest_checkpoint_out = args.latest_checkpoint_out or os.path.join(debug_run_dir, "latest.pt")
        args.log_out = args.log_out or os.path.join(debug_run_dir, "train_log.json")
        args.tensorboard_dir = args.tensorboard_dir or os.path.join(debug_run_dir, "tensorboard")

    _acquire_single_training_process_lock(default_run_dir if args.stage_only is not None else debug_run_dir)

    device = torch.device(args.device)
    gpu_info = f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" and torch.cuda.is_available() else ""
    print(f"HPPO 多场景训练计算设备: {device}{gpu_info}")

    trainer_driver = DynamicMultiScenarioTrainer(
        dataset_dir=args.dataset_dir,
        sheet_name=args.sheet,
        d_h=args.d_h,
        lr=args.lr,
        placement_lr=args.placement_lr,
        ppo_epochs=args.ppo_epochs,
        reward_scale=args.reward_scale,
        checkpoint_in=args.checkpoint_in,
        device=device,
        max_train_scenarios=args.max_train_scenarios,
        max_val_scenarios=args.max_val_scenarios,
        single_scenario_file=args.scenario_file,
        stage_only=args.stage_only,
        rollout_scenarios=args.rollout_scenarios,
        reward_mode=args.reward_mode,
        max_kl=args.max_kl,
        target_kl=args.target_kl,
        base_quota=args.base_quota,
        step_quota=args.step_quota,
        c_ent=args.c_ent,
        template_mode=args.template_mode,
        scope_mode=args.scope_mode,
        seed=args.seed,
    )

    n_scenes = len(trainer_driver.train_files)
    if args.stage_only is not None:
        # 独立阶段同样允许断点续训（例如安全暂停后继续）。续训前会在下方
        # resume 分支校验日志的选模协议与验证文件是否和当前代码一致。
        expected_stage_episodes = sum(trainer_driver.stage_quota_override or [])
        if not expected_stage_episodes:
            raise RuntimeError("独立阶段训练未生成有效的阶段配额。")
        if args.episodes is not None and args.episodes != expected_stage_episodes:
            parser.error(
                f"Stage {args.stage_only} 的固定原始配额总和为 {expected_stage_episodes}；"
                f"不能指定 --episodes {args.episodes}。"
            )
        effective_total_episodes = expected_stage_episodes
        effective_curriculum_mode = "stage_only"
    else:
        formal_default_episodes = int(trainer_driver.training_curriculum_policy["formal_total_episodes"])
        effective_total_episodes = args.episodes if args.episodes is not None else formal_default_episodes
        effective_curriculum_mode = args.curriculum_mode

    # 续训与断点检测：PyCharm 无参数运行时，若存在成对且
    # 一致的 latest checkpoint + 日志，默认续训。只有 --fresh-start
    # 可以明确允许从头开始，防止误点运行覆盖数千轮结果。
    def _to_abs(p: Optional[str]) -> Optional[str]:
        if p and not os.path.isabs(p):
            return os.path.normpath(os.path.join(_ROOT_DIR, p))
        return p

    ckpt_in = args.checkpoint_in
    log_file_abs = _to_abs(args.log_out)
    default_latest = _to_abs(args.latest_checkpoint_out)
    has_log = os.path.exists(log_file_abs)
    has_latest = os.path.exists(default_latest)
    auto_resume = not args.fresh_start and not ckpt_in and has_log and has_latest
    resume_requested = (args.resume or auto_resume) and not args.fresh_start

    if resume_requested:
        try:
            if not (has_log and has_latest):
                raise FileNotFoundError(
                    f"续训需要成对文件：log={has_log}, latest_checkpoint={has_latest}"
                )
            with open(log_file_abs, "r", encoding="utf-8") as f:
                saved_log = json.load(f)
            saved_template_mode = saved_log.get("template_mode", DEFAULT_TEMPLATE_MODE)
            if saved_template_mode != trainer_driver.template_mode:
                raise RuntimeError(
                    f"模板生成模式与日志不一致（saved={saved_template_mode!r}, active={trainer_driver.template_mode!r}）；"
                    "禁止混用不同动作空间模式的断点与日志。"
                )
            saved_scope_mode = saved_log.get("scope_mode", DEFAULT_SCOPE_MODE)
            if saved_scope_mode != trainer_driver.scope_mode:
                raise RuntimeError(
                    f"受影响域模式与日志不一致（saved={saved_scope_mode!r}, active={trainer_driver.scope_mode!r}）；"
                    "禁止混用不同受影响域模式的断点与日志。"
                )
            # 三个独立 Stage 都采用固定两场景选模；历史旧协议
            # 日志不得与当前协议混用。断点还必须属于当前 Stage。
            if trainer_driver.stage_only is not None:
                saved_protocol = saved_log.get("model_selection_protocol")
                if saved_protocol != trainer_driver.model_selection_protocol:
                    raise RuntimeError(
                        f"Stage {trainer_driver.stage_only} 日志的验证选模协议不一致"
                        f"（saved={saved_protocol!r}，当前要求={trainer_driver.model_selection_protocol!r}）。"
                    )
                if saved_log.get("stage_only") != trainer_driver.stage_only:
                    raise RuntimeError(
                        f"断点日志属于 Stage {saved_log.get('stage_only')!r}，"
                        f"不能用于独立 Stage {trainer_driver.stage_only}。"
                    )
                saved_val_files = list(saved_log.get("model_selection_val_files", []))
                if saved_val_files != trainer_driver.model_selection_val_files:
                    raise RuntimeError(
                        f"Stage {trainer_driver.stage_only} 验证文件与日志不一致："
                        f"log={saved_val_files}, active={trainer_driver.model_selection_val_files}"
                    )
            history_len = len(saved_log.get("training_history", []))
            completed_ep = int(saved_log.get("current_episode", history_len))
            if not (0 < completed_ep < effective_total_episodes):
                raise RuntimeError(
                    f"日志轮数 {completed_ep} 不在可续训区间 "
                    f"1..{effective_total_episodes - 1}"
                )
            ckpt_in = default_latest
            was_auto_resume = auto_resume and not args.resume
            payload = trainer_driver.trainer.load_checkpoint(ckpt_in, load_optimizer=True, restore_rng=True)
            checkpoint_ep = int(payload.get("episode", completed_ep))
            if checkpoint_ep < completed_ep or checkpoint_ep > completed_ep + 1:
                raise RuntimeError(
                    "断点与日志轮数不一致："
                    f"checkpoint Episode={checkpoint_ep}, log Episode={completed_ep}"
                )
            trainer_driver.checkpoint_payload = payload
            args.resume = True
            mode_label = "自动续训" if was_auto_resume else "续训"
            print(
                f"\n[{mode_label}模式] 成功加载实验断点："
                f"checkpoint Episode {checkpoint_ep}, log Episode {completed_ep}, "
                f"将从 Episode {max(checkpoint_ep, completed_ep) + 1} 继续。\n"
            )
        except Exception as exc:
            raise RuntimeError(
                f"续训断点校验失败：{exc}。程序已停止，不会覆盖现有结果；"
                "只有确认丢弃历史时才使用 --fresh-start。"
            ) from exc
    elif args.fresh_start:
        args.resume = False
        print(f"\n[启动模式] 已显式指定 --fresh-start，从 Episode 1/{effective_total_episodes} 开始。\n")
    elif has_log != has_latest:
        raise RuntimeError(
            "检测到孤立的日志或断点，为防止覆盖已有实验已停止启动。"
            "请恢复成对文件，或显式使用 --fresh-start。"
        )
    else:
        args.resume = False
        print(f"\n[启动模式] 未发现历史断点，从 Episode 1/{effective_total_episodes} 开始。\n")

    trainer_driver.train(
        total_episodes=effective_total_episodes,
        episodes_per_scenario=args.episodes_per_scenario,
        eval_interval=args.eval_interval,
        checkpoint_out=_to_abs(args.checkpoint_out),
        latest_checkpoint_out=_to_abs(args.latest_checkpoint_out),
        log_out=_to_abs(args.log_out),
        tensorboard_dir=_to_abs(args.tensorboard_dir),
        curriculum_mode=effective_curriculum_mode,
        resume=args.resume,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
