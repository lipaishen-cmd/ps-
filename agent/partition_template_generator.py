"""
partition_template_generator.py
===============================
规范可行整数划分拆批模板生成器（规范 8.2 节、18.2 节）

功能说明：
  根据工单需求量生成满足非递增排序与机床容量约束的候选拆批模板集合 P_i。
"""

from __future__ import annotations

import functools
import math
import os
import sys
from typing import Dict, List, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ENVIRONMENT_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "environment"))
_ROOT_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
for _p in [_THIS_DIR, _ENVIRONMENT_DIR, _ROOT_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_models import Machine, Order
from eligibility_builder import ALL_MACHINES

TEMPLATE_MODE_EXACT_DOMINANCE = "exact_dominance"
TEMPLATE_MODE_UNPRUNED = "unpruned"
VALID_TEMPLATE_MODES = (
    TEMPLATE_MODE_EXACT_DOMINANCE,
    TEMPLATE_MODE_UNPRUNED,
)
DEFAULT_TEMPLATE_MODE = TEMPLATE_MODE_EXACT_DOMINANCE
PARTITION_GENERATOR_VERSION = "exact-capacity-tier-dominance-v1"


def get_order_capacity_tiers(
    order: Order,
    machines: Dict[str, Machine] = ALL_MACHINES,
) -> Tuple[int, ...]:
    """获取该订单合格机台中互异物理主轴容量的升序分档元组 (c_1, ..., c_L)。"""
    eligible_spindles = {
        int(machines[m_id].spindles)
        for m_id in order.eligible_machines
        if m_id in machines and int(machines[m_id].spindles) > 0
    }
    if not eligible_spindles:
        return ()
    return tuple(sorted(eligible_spindles))


def get_order_max_spindles(
    order: Order,
    machines: Dict[str, Machine] = ALL_MACHINES,
) -> int:
    """获取该订单合格且可用机床中的最大物理主轴容量"""
    tiers = get_order_capacity_tiers(order, machines)
    return tiers[-1] if tiers else 0


def _integer_partitions(n: int, max_val: int) -> List[Tuple[int, ...]]:
    """递归生成 n 的非增正整数划分，且单项不超过 max_val"""
    results: List[Tuple[int, ...]] = []

    def backtrack(remaining: int, current_max: int, current_p: List[int]):
        if remaining == 0:
            results.append(tuple(current_p))
            return
        limit = min(remaining, current_max)
        for val in range(limit, 0, -1):
            current_p.append(val)
            backtrack(remaining - val, val, current_p)
            current_p.pop()

    backtrack(n, max_val, [])
    return results


def _enumerate_minimal_covers(demand: int, tiers_desc: Tuple[int, ...]) -> List[Tuple[int, ...]]:
    """递归枚举满足 sum(c_l * k_l) >= demand 的候选极小容量档位槽位数向量。"""
    if len(tiers_desc) == 1:
        cap = tiers_desc[0]
        return [(math.ceil(demand / cap),)] if demand > 0 else [(0,)]

    cap = tiers_desc[0]
    rest = tiers_desc[1:]
    k_max = math.ceil(demand / cap)
    covers: List[Tuple[int, ...]] = []
    for k in range(k_max, -1, -1):
        rem = demand - k * cap
        if rem <= 0:
            covers.append((k,) + (0,) * len(rest))
        else:
            for sub_cover in _enumerate_minimal_covers(rem, rest):
                covers.append((k,) + sub_cover)
    return covers


def _greedy_pack_from_cover(
    demand: int,
    tiers_desc: Tuple[int, ...],
    cover: Tuple[int, ...],
) -> Tuple[int, ...]:
    """按从高档到低档的规范贪心满载装填映射 phi(k) 将需求 W 装入给定档位槽位。"""
    rem = int(demand)
    parts: List[int] = []
    for cap, count in zip(tiers_desc, cover):
        for _ in range(count):
            if rem <= 0:
                break
            part = cap if rem >= cap else rem
            parts.append(part)
            rem -= part
    if rem != 0:
        raise ValueError(f"Cover {cover} failed to satisfy demand={demand} under tiers={tiers_desc}.")
    return tuple(sorted(parts, reverse=True))


def _upper_tier_demand_profile(
    template: Tuple[int, ...],
    tiers_asc: Tuple[int, ...],
) -> Tuple[int, ...]:
    """计算模板 p 在各容量档位上所需最低机器等级的上尾部需求向量 u(p)。"""
    profile: List[int] = []
    for idx in range(len(tiers_asc)):
        lower_bound = 0 if idx == 0 else tiers_asc[idx - 1]
        profile.append(sum(1 for q in template if q > lower_bound))
    return tuple(profile)


@functools.lru_cache(maxsize=2048)
def _exact_nondominated_for_tiers(
    demand: int,
    tiers_asc: Tuple[int, ...],
) -> Tuple[Tuple[int, ...], ...]:
    """依据 Exact Capacity-Tier Partition Dominance 定理计算精确非支配模板集合 P_i^*。"""
    if demand <= 0 or not tiers_asc:
        return ()

    tiers_desc = tuple(reversed(tiers_asc))
    covers = _enumerate_minimal_covers(demand, tiers_desc)
    unique_candidates = sorted(
        {_greedy_pack_from_cover(demand, tiers_desc, cov) for cov in covers},
        key=lambda p: (len(p), -p[0], p),
    )

    profiles = [_upper_tier_demand_profile(tpl, tiers_asc) for tpl in unique_candidates]
    survivors_by_profile: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
    for idx, (tpl, prof) in enumerate(zip(unique_candidates, profiles)):
        dominated = any(
            j != idx
            and other_prof != prof
            and all(u_o <= u_t for u_o, u_t in zip(other_prof, prof))
            for j, other_prof in enumerate(profiles)
        )
        if not dominated and prof not in survivors_by_profile:
            survivors_by_profile[prof] = tpl

    sorted_survivors = sorted(
        survivors_by_profile.values(),
        key=lambda p: (len(p), -p[0], p),
    )
    return tuple(sorted_survivors)


def generate_exact_nondominated_templates(
    order: Order,
    machines: Dict[str, Machine] = ALL_MACHINES,
) -> List[Tuple[int, ...]]:
    """为订单生成物理等价类下无损的精确非支配拆批模板集合 P_i^*。"""
    tiers_asc = get_order_capacity_tiers(order, machines)
    if not tiers_asc or int(order.W) <= 0:
        return []
    return list(_exact_nondominated_for_tiers(int(order.W), tiers_asc))


def generate_partition_templates(
    order: Order,
    max_templates: int = 16,
    machines: Dict[str, Machine] = ALL_MACHINES,
    *,
    mode: str = DEFAULT_TEMPLATE_MODE,
) -> List[Tuple[int, ...]]:
    """
    为订单生成规范可行拆分模板集合 P_i。

    支持两种模板生成模式：
      - ``exact_dominance`` (默认): 依据 Exact Capacity-Tier Partition Dominance
        定理返回精确非支配集合 P_i^*（无人工数量截断超参，零最优性损失）；
      - ``unpruned``: 返回满足最大主轴容量约束的全部可行整数划分。
    """
    if mode not in VALID_TEMPLATE_MODES:
        raise ValueError(f"Unknown template mode {mode!r}; expected one of {VALID_TEMPLATE_MODES}.")

    if mode == TEMPLATE_MODE_EXACT_DOMINANCE:
        return generate_exact_nondominated_templates(order, machines=machines)

    max_cap = get_order_max_spindles(order, machines)
    if max_cap <= 0:
        return []
    raw_partitions = _integer_partitions(order.W, max_cap)
    return sorted(raw_partitions, key=lambda p: (len(p), -p[0], p))
