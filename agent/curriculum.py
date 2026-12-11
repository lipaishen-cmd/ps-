"""Stage quota, learning-rate schedule, and progressive curriculum sampler."""

from __future__ import annotations

import math
import os
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
for _p in (_THIS_DIR, _ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from configs.experiment_protocol import DEFAULT_FORMAL_SEED
from dataset_contract import compute_progressive_quotas, compute_stage_only_bounds

def compute_stage_only_quotas(
    stage_index: int,
    n_scenarios: int = 18,
    total_episodes: int = 5400,
    base_quota: int = 300,
    step_quota: int = 0,
    stage_count: int = 3,
) -> List[int]:
    """Extract one stage's original quotas from the full formal curriculum.

    A standalone stage is an isolated training run, not a shortened new
    curriculum. Each independent stage uses equal quotas [300]*6
    rather than recalculating six arbitrary quotas from a 3,120-episode total.
    """
    start, end = compute_stage_only_bounds(
        stage_index=stage_index,
        n_scenarios=n_scenarios,
        stage_count=stage_count,
    )
    full_quotas = compute_progressive_quotas(
        n_scenarios=n_scenarios,
        total_episodes=total_episodes,
        base_quota=base_quota,
        step_quota=step_quota,
    )
    return full_quotas[start:end]


def compute_tier_thresholds(quotas: List[int]) -> List[int]:
    """计算三个订单属性组的累积训练轮数阈值。"""
    n = len(quotas)
    if n <= 3 or n % 3 != 0:
        return [sum(quotas)]
    group_width = n // 3
    t1_sum = sum(quotas[:group_width])
    t2_sum = sum(quotas[group_width: 2 * group_width])
    t3_sum = sum(quotas[2 * group_width:])
    return [t1_sum, t1_sum + t2_sum, t1_sum + t2_sum + t3_sum]


def compute_transition_lr_multiplier(
    ep: int,
    thresholds: List[int],
    warmup_episodes: int = 100,
    min_multiplier: float = 0.30,
) -> float:
    """计算当前轮数在阶梯过渡期的学习率阻尼与平滑 Warmup 乘子。

    机制：
      在稳态运行区间，学习率倍率为 1.0；
      当刚跨越阶梯累积轮数阈值 T_k 时，
      由于算例规模与异构图拓扑跳跃，将学习率瞬时退火至 min_multiplier (0.30)，
      并在随后的 warmup_episodes (100) 轮内线性爬坡平滑恢复至 1.0，
      防止陌生的大规模图特征直接冲毁策略网络特征空间与信任域。
    """
    if ep <= 0 or not thresholds:
        return 1.0

    # 遍历前 3 个阶梯交界阈值（排除最后一个终点阈值）
    for t in thresholds[:-1]:
        if t < ep <= t + warmup_episodes:
            progress = (ep - t) / max(1, warmup_episodes)
            return float(min_multiplier + (1.0 - min_multiplier) * progress)

    return 1.0


def compute_stage_only_lr_multiplier(
    ep: int,
    total_episodes: int,
    hold_ratio: float = 0.50,
    min_mult: float = 0.25,
) -> float:
    """为单阶段训练提供前半程恒定、后半程余弦退火的学习率乘子。"""
    if ep <= 0 or total_episodes <= 0:
        return 1.0
    hold_end = int(round(float(hold_ratio) * int(total_episodes)))
    if ep <= hold_end or hold_end >= int(total_episodes):
        return 1.0
    progress = min(
        1.0,
        max(0.0, float(ep - hold_end) / float(max(1, int(total_episodes) - hold_end))),
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_mult + (1.0 - min_mult) * cosine)


class ProgressiveCurriculumSampler:
    """正式课程学习采样器：每阶段 6 个算例，每阶段 1800 轮（每算例 300 轮），三阶段总计 5400 轮，按规模升序严格循环遍历，每走完一轮循环（6个算例累积）集中更新一次 PPO"""

    def __init__(
        self,
        train_files: List[str],
        total_episodes: int = 1800,
        base_quota: int = 300,
        step_quota: int = 0,
        seed: int = DEFAULT_FORMAL_SEED,
        scenario_scale_keys: Optional[Dict[str, Tuple[int, int, str]]] = None,
        quota_override: Optional[List[int]] = None,
        stage_label: Optional[str] = None,
    ):
        supplied_files = list(train_files)
        if scenario_scale_keys is not None:
            missing_scale_keys = [path for path in supplied_files if path not in scenario_scale_keys]
            if missing_scale_keys:
                raise ValueError(
                    "按算例规模分配训练轮数时，每个训练文件必须具有规模排名键："
                    f"{missing_scale_keys}"
                )
            self.train_files = sorted(supplied_files, key=lambda path: scenario_scale_keys[path])
            self.scale_rank_keys = [scenario_scale_keys[path] for path in self.train_files]
        else:
            self.train_files = supplied_files
            self.scale_rank_keys = []
        self.n_total = len(train_files)
        self.total_episodes = int(total_episodes)
        if quota_override is None:
            self.quotas = compute_progressive_quotas(
                n_scenarios=self.n_total,
                total_episodes=self.total_episodes,
                base_quota=base_quota,
                step_quota=step_quota,
            )
        else:
            self.quotas = [int(value) for value in quota_override]
            if len(self.quotas) != self.n_total:
                raise ValueError(
                    "独立阶段配额数必须与训练场景数一致："
                    f"quotas={len(self.quotas)}, scenes={self.n_total}。"
                )
            if any(value <= 0 for value in self.quotas):
                raise ValueError("独立阶段配额必须全部为正整数。")
            if sum(self.quotas) != self.total_episodes:
                raise ValueError(
                    "独立阶段配额和必须等于总训练轮数："
                    f"sum={sum(self.quotas)}, total={self.total_episodes}。"
                )
        self.stage_label = stage_label
        self.thresholds = compute_tier_thresholds(self.quotas)
        self.scale_rank_plan = [
            {
                "rank": rank,
                "train_file": os.path.basename(path),
                "initial_orders": key[0],
                "dynamic_events": key[1],
                "scenario_id": key[2],
                "quota": self.quotas[rank],
            }
            for rank, (path, key) in enumerate(zip(self.train_files, self.scale_rank_keys))
        ]
        self.counts = [0] * self.n_total
        self.rng = random.Random(seed)

    def set_counts(self, counts: List[int]):
        """从历史断点恢复已采样的轮数统计"""
        self.counts = list(counts[:self.n_total])
        if len(self.counts) < self.n_total:
            self.counts.extend([0] * (self.n_total - len(self.counts)))

    def sample(self, ep: int, mode: str = "curriculum") -> Tuple[str, str]:
        if mode in ("stage_only", "round_robin", "cyclic"):
            idx = (ep - 1) % self.n_total
            self.counts[idx] += 1
            cur_c = self.counts[idx]
            tar_q = self.quotas[idx] if idx < len(self.quotas) else (self.total_episodes // self.n_total)
            label = self.stage_label or "阶段"
            return self.train_files[idx], f"{label}[s{idx + 1}({cur_c}/{tar_q})]"

        if mode == "sequential":
            cum = 0
            chosen_idx = self.n_total - 1
            local_ep = 1
            for i, q in enumerate(self.quotas):
                if ep <= cum + q:
                    chosen_idx = i
                    local_ep = ep - cum
                    break
                cum += q
            self.counts[chosen_idx] += 1
            stage_tag = f"顺序递增[算例{chosen_idx+1}/{self.n_total},第{local_ep}/{self.quotas[chosen_idx]}轮]"
            return self.train_files[chosen_idx], stage_tag

        # 未提供规模键时采用均匀抽样；提供规模键后，
        # B 政策在任意场景数下都必须按规模排名与配额执行。
        if mode == "uniform" or (self.n_total <= 4 and not self.scale_rank_keys):
            idx = self.rng.randint(0, self.n_total - 1)
            self.counts[idx] += 1
            return self.train_files[idx], "均匀随机"

        # 三个订单属性组的连续平滑混合课程流。
        n = self.n_total
        if len(self.thresholds) < 3 or n < 3 or n % 3 != 0:
            avail = [i for i in range(n) if self.counts[i] < self.quotas[i]] or list(range(n))
            weights = [self.quotas[i] - self.counts[i] for i in avail]
            chosen_idx = self.rng.choices(avail, weights=weights, k=1)[0] if sum(weights) > 0 else self.rng.choice(avail)
            self.counts[chosen_idx] += 1
            cur_c = self.counts[chosen_idx]
            tar_q = self.quotas[chosen_idx]
            return self.train_files[chosen_idx], f"基础阶梯[算例{chosen_idx+1}({cur_c}/{tar_q})]"

        group_width = n // 3
        t1_end = group_width
        t2_end = 2 * group_width

        # 每个组的切换使用固定半窗的连续概率混合。
        w_trans = 100
        t1 = self.thresholds[0]
        t2 = self.thresholds[1]

        def _smooth_lambda(current_ep: int, threshold: int, target_prob: float = 0.70) -> float:
            """在 [threshold - w_trans, threshold + w_trans] 窗口内平滑余弦插值爬坡"""
            if current_ep < threshold - w_trans:
                return 0.0
            if current_ep > threshold + w_trans:
                return target_prob
            u = (current_ep - (threshold - w_trans)) / (2.0 * w_trans)
            import math
            return float(target_prob * (math.sin(0.5 * math.pi * u) ** 2))

        if ep < t1 - w_trans:
            tier_name = f"组1:小规模低负荷[0..{t1_end-1}]"
            avail = [i for i in range(0, t1_end) if self.counts[i] < self.quotas[i]]
        elif ep < t2 - w_trans:
            tier_name = f"组2:中规模混合负荷[{t1_end}..{t2_end-1}]"
            new_avail = [i for i in range(t1_end, t2_end) if self.counts[i] < self.quotas[i]]
            old_avail = [i for i in range(0, t1_end) if self.counts[i] < self.quotas[i]]
            p_new = _smooth_lambda(ep, t1, target_prob=0.70)
            if new_avail and (not old_avail or self.rng.random() < p_new):
                avail = new_avail
            elif old_avail:
                avail = old_avail
            else:
                avail = new_avail or [i for i in range(t2_end) if self.counts[i] < self.quotas[i]]
        else:
            tier_name = f"组3:大规模高负荷高扰动[{t2_end}..{n-1}]"
            new_avail = [i for i in range(t2_end, n) if self.counts[i] < self.quotas[i]]
            old_avail = [i for i in range(0, t2_end) if self.counts[i] < self.quotas[i]]
            p_new = _smooth_lambda(ep, t2, target_prob=0.70)
            if new_avail and (not old_avail or self.rng.random() < p_new):
                avail = new_avail
            elif old_avail:
                avail = old_avail
            else:
                avail = new_avail or [i for i in range(n) if self.counts[i] < self.quotas[i]]

        if not avail:
            avail = [i for i in range(n) if self.counts[i] < self.quotas[i]]
        if not avail:
            avail = list(range(n))

        weights = [self.quotas[i] - self.counts[i] for i in avail]
        if sum(weights) > 0:
            chosen_idx = self.rng.choices(avail, weights=weights, k=1)[0]
        else:
            chosen_idx = self.rng.choice(avail)

        self.counts[chosen_idx] += 1
        cur_c = self.counts[chosen_idx]
        tar_q = self.quotas[chosen_idx]
        stage_tag = f"{tier_name}[算例{chosen_idx+1}({cur_c}/{tar_q})]"
        return self.train_files[chosen_idx], stage_tag


