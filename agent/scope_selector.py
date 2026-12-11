"""
scope_selector.py
=================
确定性受影响域界定模块（无损因果边界缩减 + 并行机负荷均衡解析选域 + 传统窗口对照）。

核心能力：
  1. 阶段一无损因果边界缩减：
     - ``compute_post_event_lower_bound``: 冻结完工下界 + 新单单趟下界 + 并行机负荷均衡下界 L_LB^e；
     - ``compute_zero_disturbance_certificate``: 无扰动队尾追加最优充分性检验；
     - ``extract_causal_candidate_domain``: 有向负荷转移图（整批直迁 + 整单重分批）与可达机台候选集；
  2. 阶段二确定性负荷均衡解析选域 ``select_physics_deficit_scope``（零学习参数、无固定批次数超参）；
  3. 通用三域划分接口 ``finalize_scope_selection`` 与稳定补集顺序签名 ``compute_stable_signature``。
"""

from __future__ import annotations

import math
import os
import sys
from collections import deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ENVIRONMENT_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "environment"))
_ROOT_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
for _p in (_THIS_DIR, _ENVIRONMENT_DIR, _ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_models import Batch, Machine, Order, Solution
from partition_template_generator import generate_exact_nondominated_templates
from time_model import processing_time as calc_processing_time
from time_model import setup_time as calc_setup_time

SCOPE_MODE_CAUSAL_PHYSICS = "causal_physics"
SCOPE_MODE_ZERO = "zero"
SCOPE_MODE_FULL_TAIL = "full_tail"
VALID_SCOPE_MODES = (
    SCOPE_MODE_CAUSAL_PHYSICS,
    SCOPE_MODE_ZERO,
    SCOPE_MODE_FULL_TAIL,
)
DEFAULT_SCOPE_MODE = SCOPE_MODE_CAUSAL_PHYSICS
SCOPE_SELECTOR_VERSION = "deterministic-load-balance-scope-v1"

_EPS = 1e-7


@dataclass(frozen=True)
class ScopeSelectionResult:
    """受影响域选择的确定性输出，包含事件三域划分与稳定补集顺序签名。"""

    as_of: float
    k_scope: int
    frozen_uids: frozenset[int]          # F_g^e: 冻结前缀
    affected_uids: frozenset[int]        # A_g^e: 受影响域旧批次
    stable_uids: frozenset[int]          # K_g^e: 稳定补集 (U_old \ A_g^e)
    unfrozen_old_uids: frozenset[int]    # U_{old,g}^e: 全部既有未开始旧批次
    new_order_ids: Tuple[str, ...]       # 新到达订单编号
    stable_signature: Dict[int, Tuple]   # 稳定补集批次的结构签名
    scope_ratio: float                   # |A_g^e| / |U_old,g^e|
    scope_mode: str = SCOPE_MODE_CAUSAL_PHYSICS
    lower_bound_cmax: float = 0.0
    zero_disturbance_optimal: bool = False
    causal_candidate_uids: frozenset[int] = frozenset()
    ordered_causal_candidate_uids: Tuple[int, ...] = ()
    mandatory_uids: frozenset[int] = frozenset()
    completely_unfrozen_order_ids: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CausalCandidateResult:
    """阶段一零超参无损因果缩减的完整诊断与候选域输出。"""

    as_of: float
    lower_bound_cmax: float
    frozen_floor: float
    new_order_floor: float
    waterfill_floor: float
    zero_disturbance_upper: float
    zero_disturbance_optimal: bool
    machine_frozen_avail: Dict[str, float]
    machine_completion: Dict[str, float]
    seed_machines: frozenset[str]
    reachable_machines: frozenset[str]
    unfrozen_old_uids: frozenset[int]
    candidate_uids: frozenset[int]
    ordered_candidate_uids: Tuple[int, ...]
    mandatory_uids: frozenset[int]
    completely_unfrozen_order_ids: frozenset[str]
    new_order_ids: Tuple[str, ...]


def compute_stable_signature(solution: Solution, stable_uids: Iterable[int]) -> Dict[int, Tuple]:
    """计算稳定补集的结构拓扑签名: (machine_id, order_id, stack_count, rel_pos)。"""
    wanted = set(stable_uids)
    sig: Dict[int, Tuple] = {}
    for mid, queue in solution.machine_queues.items():
        stable_in_queue = [b for b in queue.batches if b.u_id in wanted]
        for rel_pos, b in enumerate(stable_in_queue):
            sig[b.u_id] = (
                mid,
                b.order_id,
                b.stack_count,
                rel_pos,
            )
    return sig


def compute_removal_setup_delta(
    queue_batches: Sequence[Batch],
    pos: int,
    machine: Optional[Machine],
) -> float:
    """计算将队列位置 ``pos`` 的批次抽离后直接释放的净换型工时 Δs_rem(b) >= 0。"""
    if machine is None or not queue_batches or not (0 <= pos < len(queue_batches)):
        return 0.0
    curr_b = queue_batches[pos]
    prev_oid = queue_batches[pos - 1].order_id if pos > 0 else None
    succ_oid = queue_batches[pos + 1].order_id if pos + 1 < len(queue_batches) else None
    is_first = (pos == 0)

    s_curr = calc_setup_time(machine, prev_oid, curr_b.order_id, is_first_batch=is_first)
    if succ_oid is None:
        return max(0.0, float(s_curr))

    s_next_before = calc_setup_time(machine, curr_b.order_id, succ_oid, is_first_batch=False)
    s_next_after = calc_setup_time(machine, prev_oid, succ_oid, is_first_batch=is_first)
    return max(0.0, float(s_curr + s_next_before - s_next_after))


def _pool_machines(
    solution: Solution,
    machines_dict: Dict[str, Machine],
) -> Dict[str, Machine]:
    return {
        mid: m
        for mid, m in machines_dict.items()
        if m.pool_type == solution.pool_type and mid in solution.machine_queues
    }


def _collect_unfrozen_state(
    solution: Solution,
    event_time: float,
    frozen_uids: FrozenSet[int],
    orders_dict: Dict[str, Order],
    pool_machines: Dict[str, Machine],
) -> Tuple[
    List[Batch],
    Dict[str, List[Batch]],
    Dict[int, Tuple[str, int]],
    Dict[str, float],
    Dict[str, float],
    Dict[str, Optional[str]],
    Set[str],
    Set[str],
]:
    """收集未冻结批次、各机冻结可用时刻、事件时刻下非侵入队尾完工时刻及订单冻结状态。"""
    t_e = float(event_time)
    unfrozen_batches: List[Batch] = []
    machine_unfrozen: Dict[str, List[Batch]] = {m: [] for m in pool_machines}
    queue_pos_map: Dict[int, Tuple[str, int]] = {}
    machine_frozen_avail: Dict[str, float] = {}
    machine_completion: Dict[str, float] = {}
    machine_last_order: Dict[str, Optional[str]] = {}
    frozen_order_ids: Set[str] = set()
    unfrozen_order_ids: Set[str] = set()

    for mid in sorted(pool_machines):
        machine = pool_machines[mid]
        queue = solution.machine_queues[mid]
        avail_frz = t_e
        curr_t = 0.0
        prev_oid: Optional[str] = None
        for pos, b in enumerate(queue.batches):
            if b.u_id in frozen_uids:
                frozen_order_ids.add(b.order_id)
                finish_t = float(b.finish_time)
                avail_frz = max(avail_frz, finish_t)
                curr_t = finish_t
                prev_oid = b.order_id
            else:
                unfrozen_batches.append(b)
                machine_unfrozen[mid].append(b)
                queue_pos_map[b.u_id] = (mid, pos)
                unfrozen_order_ids.add(b.order_id)

                order = orders_dict.get(b.order_id)
                if order is not None:
                    s_t = calc_setup_time(
                        machine=machine,
                        prev_order_id=prev_oid,
                        curr_order_id=b.order_id,
                        is_first_batch=(pos == 0),
                    )
                    p_t = calc_processing_time(order=order, machine=machine)
                    rel = float(getattr(order, "release_time", 0.0) or 0.0)
                    curr_t = max(curr_t, t_e, rel) + s_t + p_t
                else:
                    curr_t = max(curr_t, float(b.finish_time))
                prev_oid = b.order_id

        machine_frozen_avail[mid] = avail_frz
        machine_completion[mid] = max(t_e, curr_t)
        machine_last_order[mid] = prev_oid

    completely_unfrozen = unfrozen_order_ids.difference(frozen_order_ids)
    return (
        unfrozen_batches,
        machine_unfrozen,
        queue_pos_map,
        machine_frozen_avail,
        machine_completion,
        machine_last_order,
        frozen_order_ids,
        completely_unfrozen,
    )


def _waterfill_lower_bound(avail_times: Sequence[float], locked_work: float) -> float:
    """并行机连续负荷均衡闭式解: 求解满足 sum_m max(0, T - R_m) = W_lock 的填平水位 T。"""
    if not avail_times:
        return 0.0
    ordered = sorted(float(x) for x in avail_times)
    work = float(locked_work)
    if work <= 0.0:
        return ordered[0]

    k = len(ordered)
    prefix_sum = ordered[0]
    for j in range(1, k):
        next_level = ordered[j]
        # 均衡目标达到 next_level 时，前 j 台机器可共同吸收的总工时容量
        cap_j = j * next_level - prefix_sum
        if cap_j >= work - _EPS:
            return (prefix_sum + work) / float(j)
        prefix_sum += next_level
    return (prefix_sum + work) / float(k)


def compute_post_event_lower_bound(
    solution: Solution,
    event_time: float,
    frozen_uids: frozenset[int],
    new_orders: Sequence[Order],
    orders_dict: Dict[str, Order],
    machines_dict: Dict[str, Machine],
    *,
    _state: Optional[Tuple] = None,
) -> Tuple[float, float, float, float]:
    """
    计算事件后精确物理完工下界 L_LB^e = max(L_frz^e, L_new^e, L_WF^e)。

    返回: (lower_bound_cmax, frozen_floor, new_order_floor, waterfill_floor)
    """
    t_e = float(event_time)
    pool_machines = _pool_machines(solution, machines_dict)
    if not pool_machines:
        return t_e, t_e, 0.0, t_e

    if _state is None:
        _state = _collect_unfrozen_state(
            solution, t_e, frozen_uids, orders_dict, pool_machines
        )
    (
        unfrozen_batches,
        _machine_unfrozen,
        _queue_pos_map,
        machine_frozen_avail,
        _machine_completion,
        _machine_last_order,
        frozen_order_ids,
        completely_unfrozen_order_ids,
    ) = _state

    # 1. 冻结地板下界 L_frz^e
    frozen_floor = max(machine_frozen_avail.values(), default=t_e)

    # 2. 新订单最小单趟下界 L_new^e
    new_order_floor = 0.0
    new_order_ids = {o.order_id for o in new_orders}
    for o in new_orders:
        if o.pool_type != solution.pool_type:
            raise ValueError(
                f"新订单 {o.order_id} 的资源池 {o.pool_type} 与解资源池 {solution.pool_type} 不一致。"
            )
        templates = generate_exact_nondominated_templates(o, machines=pool_machines)
        if not templates:
            continue
        rel = float(getattr(o, "release_time", 0.0) or 0.0)
        best_tpl_bound = float("inf")
        for tpl in templates:
            tpl_bound = 0.0
            feasible_tpl = True
            for q in tpl:
                best_part_finish = float("inf")
                for mid in o.eligible_machines:
                    mach = pool_machines.get(mid)
                    if mach is None or mach.spindles < q:
                        continue
                    ready = max(machine_frozen_avail[mid], rel)
                    finish = ready + mach.s_setup + calc_processing_time(o, mach)
                    if finish < best_part_finish:
                        best_part_finish = finish
                if not (best_part_finish < float("inf")):
                    feasible_tpl = False
                    break
                tpl_bound = max(tpl_bound, best_part_finish)
            if feasible_tpl and tpl_bound < best_tpl_bound:
                best_tpl_bound = tpl_bound
        if best_tpl_bound < float("inf"):
            new_order_floor = max(new_order_floor, best_tpl_bound)

    # 3. 机台子集并行机负荷均衡下界 L_load^e
    # 每个需求项预计算 (锁定机台全集 M_req, 最小纯加工工时 + 必然换型工时)
    demand_items: List[Tuple[FrozenSet[str], float]] = []
    eligible_subsets: Set[FrozenSet[str]] = {frozenset(pool_machines.keys())}

    def _order_elig_set(order: Order) -> FrozenSet[str]:
        return frozenset(m for m in order.eligible_machines if m in pool_machines)

    # 3.1 新到达订单（必不在 F_g^e 中，至少支付一次 min s_m）
    for o in new_orders:
        elig = _order_elig_set(o)
        if not elig:
            continue
        eligible_subsets.add(elig)
        templates = generate_exact_nondominated_templates(o, machines=pool_machines)
        min_proc_sum = float("inf")
        for tpl in templates:
            s_val = 0.0
            ok = True
            for q in tpl:
                p_vals = [
                    calc_processing_time(o, pool_machines[mid])
                    for mid in elig
                    if pool_machines[mid].spindles >= q
                ]
                if not p_vals:
                    ok = False
                    break
                s_val += min(p_vals)
            if ok and s_val < min_proc_sum:
                min_proc_sum = s_val
        min_setup = min(pool_machines[mid].s_setup for mid in elig)
        if min_proc_sum < float("inf"):
            demand_items.append((elig, min_proc_sum + min_setup))

    # 3.2 完全未冻结旧订单（可重拆，且必不在 F_g^e 中，至少支付一次 min s_m）
    for oid in completely_unfrozen_order_ids:
        if oid in new_order_ids:
            continue
        o = orders_dict.get(oid)
        if o is None:
            continue
        elig = _order_elig_set(o)
        if not elig:
            continue
        eligible_subsets.add(elig)
        templates = generate_exact_nondominated_templates(o, machines=pool_machines)
        min_proc_sum = float("inf")
        for tpl in templates:
            s_val = 0.0
            ok = True
            for q in tpl:
                p_vals = [
                    calc_processing_time(o, pool_machines[mid])
                    for mid in elig
                    if pool_machines[mid].spindles >= q
                ]
                if not p_vals:
                    ok = False
                    break
                s_val += min(p_vals)
            if ok and s_val < min_proc_sum:
                min_proc_sum = s_val
        min_setup = min(pool_machines[mid].s_setup for mid in elig)
        if min_proc_sum < float("inf"):
            demand_items.append((elig, min_proc_sum + min_setup))

    # 3.3 部分冻结旧订单的未冻结批次（不可重拆，受限于 S_m >= stack_count）
    for b in unfrozen_batches:
        if b.order_id in completely_unfrozen_order_ids or b.order_id in new_order_ids:
            continue
        o = orders_dict.get(b.order_id)
        if o is None:
            continue
        eff_elig = frozenset(
            mid
            for mid in o.eligible_machines
            if mid in pool_machines and pool_machines[mid].spindles >= b.stack_count
        )
        if not eff_elig:
            continue
        eligible_subsets.add(eff_elig)
        min_p = min(calc_processing_time(o, pool_machines[mid]) for mid in eff_elig)
        demand_items.append((eff_elig, min_p))

    waterfill_floor = frozen_floor
    for subset in eligible_subsets:
        if not subset:
            continue
        locked_work = sum(work for req_set, work in demand_items if req_set.issubset(subset))
        avail_list = [machine_frozen_avail[mid] for mid in subset]
        wf_val = _waterfill_lower_bound(avail_list, locked_work)
        if wf_val > waterfill_floor:
            waterfill_floor = wf_val

    lower_bound = max(frozen_floor, new_order_floor, waterfill_floor)
    return lower_bound, frozen_floor, new_order_floor, waterfill_floor


def compute_zero_disturbance_certificate(
    solution: Solution,
    event_time: float,
    new_orders: Sequence[Order],
    orders_dict: Dict[str, Order],
    machines_dict: Dict[str, Machine],
    machine_completion: Dict[str, float],
    machine_last_order: Dict[str, Optional[str]],
) -> float:
    """
    计算定理 1 的非侵入式队尾追加上界 C_hat_0^e（只读，不修改 solution 也不作回退解）。
    """
    t_e = float(event_time)
    pool_machines = _pool_machines(solution, machines_dict)
    base_max = max(machine_completion.values(), default=t_e)
    if not new_orders:
        return base_max

    clocks = dict(machine_completion)
    last_oids = dict(machine_last_order)

    # 若单事件多新单，按顺序各自选最优非支配模板逐批试 append
    for o in new_orders:
        templates = generate_exact_nondominated_templates(o, machines=pool_machines)
        if not templates:
            return float("inf")
        rel = float(getattr(o, "release_time", 0.0) or 0.0)
        best_clocks: Optional[Dict[str, float]] = None
        best_last: Optional[Dict[str, Optional[str]]] = None
        best_makespan = float("inf")

        for tpl in templates:
            trial_clocks = dict(clocks)
            trial_last = dict(last_oids)
            ok = True
            for q in tpl:
                best_mid: Optional[str] = None
                best_finish = float("inf")
                for mid in o.eligible_machines:
                    mach = pool_machines.get(mid)
                    if mach is None or mach.spindles < q:
                        continue
                    prev_oid = trial_last[mid]
                    s_t = calc_setup_time(
                        machine=mach,
                        prev_order_id=prev_oid,
                        curr_order_id=o.order_id,
                        is_first_batch=(prev_oid is None),
                    )
                    p_t = calc_processing_time(o, mach)
                    finish_t = max(trial_clocks[mid], t_e, rel) + s_t + p_t
                    if finish_t < best_finish:
                        best_finish = finish_t
                        best_mid = mid
                if best_mid is None:
                    ok = False
                    break
                trial_clocks[best_mid] = best_finish
                trial_last[best_mid] = o.order_id
            if ok:
                ms = max(base_max, max(trial_clocks.values(), default=t_e))
                if ms < best_makespan:
                    best_makespan = ms
                    best_clocks = trial_clocks
                    best_last = trial_last

        if best_clocks is None or best_last is None:
            return float("inf")
        clocks = best_clocks
        last_oids = best_last
        base_max = max(base_max, best_makespan)

    return base_max


def extract_causal_candidate_domain(
    solution: Solution,
    event_time: float,
    frozen_uids: frozenset[int],
    new_orders: Sequence[Order],
    orders_dict: Dict[str, Order],
    machines_dict: Dict[str, Machine],
    mandatory_uids: Iterable[int] = (),
) -> CausalCandidateResult:
    """
    阶段一：无损因果边界缩减（无扰动最优检验 + 有向负荷转移可达集）。

    返回物理上可能影响事件后最优最大完工时间的最小传递闭包候选批次集合 C_g^e。
    """
    t_e = float(event_time)
    pool_machines = _pool_machines(solution, machines_dict)
    state = _collect_unfrozen_state(
        solution, t_e, frozen_uids, orders_dict, pool_machines
    )
    (
        unfrozen_batches,
        machine_unfrozen,
        queue_pos_map,
        machine_frozen_avail,
        machine_completion,
        machine_last_order,
        _frozen_order_ids,
        completely_unfrozen_order_ids,
    ) = state

    unfrozen_old_uids = frozenset(b.u_id for b in unfrozen_batches)
    mand_set = frozenset(int(u) for u in mandatory_uids).intersection(unfrozen_old_uids)
    new_ids = tuple(o.order_id for o in new_orders)

    lower_bound, frozen_floor, new_order_floor, waterfill_floor = compute_post_event_lower_bound(
        solution=solution,
        event_time=t_e,
        frozen_uids=frozen_uids,
        new_orders=new_orders,
        orders_dict=orders_dict,
        machines_dict=machines_dict,
        _state=state,
    )
    zero_upper = compute_zero_disturbance_certificate(
        solution=solution,
        event_time=t_e,
        new_orders=new_orders,
        orders_dict=orders_dict,
        machines_dict=machines_dict,
        machine_completion=machine_completion,
        machine_last_order=machine_last_order,
    )
    zero_optimal = (not mand_set) and (zero_upper <= lower_bound + _EPS)

    if not unfrozen_batches or zero_optimal:
        return CausalCandidateResult(
            as_of=t_e,
            lower_bound_cmax=lower_bound,
            frozen_floor=frozen_floor,
            new_order_floor=new_order_floor,
            waterfill_floor=waterfill_floor,
            zero_disturbance_upper=zero_upper,
            zero_disturbance_optimal=zero_optimal,
            machine_frozen_avail=machine_frozen_avail,
            machine_completion=machine_completion,
            seed_machines=frozenset(),
            reachable_machines=frozenset(),
            unfrozen_old_uids=unfrozen_old_uids,
            candidate_uids=frozenset(mand_set),
            ordered_candidate_uids=tuple(sorted(mand_set)),
            mandatory_uids=mand_set,
            completely_unfrozen_order_ids=frozenset(completely_unfrozen_order_ids),
            new_order_ids=new_ids,
        )

    # 构造有向负荷转移图 G_trans^e = (M_g, E_trans^e)
    seed_machines: Set[str] = set()
    for o in new_orders:
        for mid in o.eligible_machines:
            if mid in pool_machines:
                seed_machines.add(mid)
    for mid, comp_t in machine_completion.items():
        if comp_t > lower_bound + _EPS:
            seed_machines.add(mid)
    for uid in mand_set:
        if uid in queue_pos_map:
            seed_machines.add(queue_pos_map[uid][0])

    adj: Dict[str, Set[str]] = {mid: set() for mid in pool_machines}
    for mid, m_batches in machine_unfrozen.items():
        for b in m_batches:
            o = orders_dict.get(b.order_id)
            if o is None:
                continue
            can_resplit = b.order_id in completely_unfrozen_order_ids
            for target_mid in o.eligible_machines:
                if target_mid == mid or target_mid not in pool_machines:
                    continue
                if can_resplit or pool_machines[target_mid].spindles >= b.stack_count:
                    adj[mid].add(target_mid)

    # BFS 传递闭包求 M_reach^e
    reachable: Set[str] = set(seed_machines)
    bfs_q = deque(sorted(seed_machines))
    while bfs_q:
        cur = bfs_q.popleft()
        for nxt in sorted(adj.get(cur, ())):
            if nxt not in reachable:
                reachable.add(nxt)
                bfs_q.append(nxt)

    # 收集候选域旧批次，按 (machine_id, queue_pos, u_id) 确定性排序
    candidate_items: List[Tuple[str, int, int]] = []
    for mid in sorted(reachable):
        for b in machine_unfrozen.get(mid, ()):
            _, pos = queue_pos_map[b.u_id]
            candidate_items.append((mid, pos, b.u_id))
    candidate_items.sort()
    ordered_uids = tuple(item[2] for item in candidate_items)
    cand_set = frozenset(ordered_uids)

    return CausalCandidateResult(
        as_of=t_e,
        lower_bound_cmax=lower_bound,
        frozen_floor=frozen_floor,
        new_order_floor=new_order_floor,
        waterfill_floor=waterfill_floor,
        zero_disturbance_upper=zero_upper,
        zero_disturbance_optimal=False,
        machine_frozen_avail=machine_frozen_avail,
        machine_completion=machine_completion,
        seed_machines=frozenset(seed_machines),
        reachable_machines=frozenset(reachable),
        unfrozen_old_uids=unfrozen_old_uids,
        candidate_uids=cand_set,
        ordered_candidate_uids=ordered_uids,
        mandatory_uids=mand_set,
        completely_unfrozen_order_ids=frozenset(completely_unfrozen_order_ids),
        new_order_ids=new_ids,
    )


def finalize_scope_selection(
    solution: Solution,
    event_time: float,
    frozen_uids: frozenset[int],
    new_orders: Sequence[Order],
    affected_uids: Iterable[int],
    *,
    scope_mode: str = SCOPE_MODE_CAUSAL_PHYSICS,
    lower_bound_cmax: float = 0.0,
    zero_disturbance_optimal: bool = False,
    causal_candidate_uids: Optional[Iterable[int]] = None,
    ordered_causal_candidate_uids: Optional[Sequence[int]] = None,
    mandatory_uids: Optional[Iterable[int]] = None,
    completely_unfrozen_order_ids: Optional[Iterable[str]] = None,
    k_scope: Optional[int] = None,
) -> ScopeSelectionResult:
    """给定最终选中的受影响域 UID 集合，统一构造三域划分与稳定补集顺序签名。"""
    t_e = float(event_time)
    unfrozen_old_uids = frozenset(
        b.u_id
        for q in solution.machine_queues.values()
        for b in q.batches
        if b.u_id not in frozen_uids
    )
    selected = frozenset(int(u) for u in affected_uids)
    illegal = selected.difference(unfrozen_old_uids)
    if illegal:
        raise ValueError(f"受影响域包含非法/已冻结批次 UID: {sorted(illegal)}")

    stable_uids = unfrozen_old_uids.difference(selected)
    stable_sig = compute_stable_signature(solution, stable_uids)
    ratio = len(selected) / max(1, len(unfrozen_old_uids))
    new_ids = tuple(o.order_id for o in new_orders)
    cand_fset = (
        frozenset(int(u) for u in causal_candidate_uids)
        if causal_candidate_uids is not None
        else selected
    )
    ordered_cands = (
        tuple(int(u) for u in ordered_causal_candidate_uids)
        if ordered_causal_candidate_uids is not None
        else tuple(sorted(cand_fset))
    )
    mand_fset = (
        frozenset(int(u) for u in mandatory_uids)
        if mandatory_uids is not None
        else frozenset()
    )
    comp_unfrozen_fset = (
        frozenset(str(oid) for oid in completely_unfrozen_order_ids)
        if completely_unfrozen_order_ids is not None
        else frozenset()
    )
    effective_k = len(selected) if k_scope is None else int(k_scope)

    return ScopeSelectionResult(
        as_of=t_e,
        k_scope=effective_k,
        frozen_uids=frozen_uids,
        affected_uids=selected,
        stable_uids=stable_uids,
        unfrozen_old_uids=unfrozen_old_uids,
        new_order_ids=new_ids,
        stable_signature=stable_sig,
        scope_ratio=ratio,
        scope_mode=str(scope_mode),
        lower_bound_cmax=float(lower_bound_cmax),
        zero_disturbance_optimal=bool(zero_disturbance_optimal),
        causal_candidate_uids=cand_fset,
        ordered_causal_candidate_uids=ordered_cands,
        mandatory_uids=mand_fset,
        completely_unfrozen_order_ids=comp_unfrozen_fset,
    )


def select_physics_deficit_scope(
    solution: Solution,
    event_time: float,
    frozen_uids: frozenset[int],
    new_orders: Sequence[Order],
    orders_dict: Dict[str, Order],
    machines_dict: Dict[str, Machine],
    mandatory_uids: Iterable[int] = (),
) -> ScopeSelectionResult:
    """
    基于负荷均衡与完工下界的确定性受影响域界定方法（零学习参数、无固定窗口超参）。

    步骤：
      1. 执行阶段一无损因果缩减得到下界 L_LB^e、无扰动最优充分判据与可达机台集；
      2. 将新订单最小增量负荷分配至兼容机台计算插单后预计完工时刻，并在全可达机台
         既有完工时刻上求解增量均衡目标完工时间 T_eq^e；
      3. 按机台超载负荷从高到低筛选单位重排代价缓解效率最高的旧子批，施以基于工时
         的局部调整上限与整单闭合约束，沿负荷降序有向无环图自然终止。
    """
    t_e = float(event_time)
    pool_machines = _pool_machines(solution, machines_dict)
    causal = extract_causal_candidate_domain(
        solution=solution,
        event_time=t_e,
        frozen_uids=frozen_uids,
        new_orders=new_orders,
        orders_dict=orders_dict,
        machines_dict=machines_dict,
        mandatory_uids=mandatory_uids,
    )
    if causal.zero_disturbance_optimal or not causal.candidate_uids:
        return finalize_scope_selection(
            solution=solution,
            event_time=t_e,
            frozen_uids=frozen_uids,
            new_orders=new_orders,
            affected_uids=causal.mandatory_uids,
            scope_mode=SCOPE_MODE_CAUSAL_PHYSICS,
            lower_bound_cmax=causal.lower_bound_cmax,
            zero_disturbance_optimal=causal.zero_disturbance_optimal,
            causal_candidate_uids=causal.candidate_uids,
            ordered_causal_candidate_uids=causal.ordered_candidate_uids,
            mandatory_uids=causal.mandatory_uids,
            completely_unfrozen_order_ids=causal.completely_unfrozen_order_ids,
        )

    # 1. 估算新订单与必选受影响批次的可动增量工时并预测兼容机台插单后预计完工时刻
    c_before = dict(causal.machine_completion)
    projected = dict(c_before)
    # 扣除必选未冻结旧批次在原机台的负载并重新通过填平分配至其合格机台，避免重复计入原机负荷
    mandatory_set = set(causal.mandatory_uids)
    for mid, m_obj in pool_machines.items():
        q_batches = solution.machine_queues[mid].batches
        for pos, b in enumerate(q_batches):
            if b.u_id in mandatory_set and b.u_id not in frozen_uids and b.order_id in orders_dict:
                o = orders_dict[b.order_id]
                rem_w = calc_processing_time(o, m_obj) + compute_removal_setup_delta(q_batches, pos, m_obj)
                projected[mid] = max(causal.machine_frozen_avail[mid], projected[mid] - rem_w)
                elig_m = [em for em in o.eligible_machines if em in pool_machines and pool_machines[em].spindles >= b.stack_count]
                if elig_m:
                    tl = _waterfill_lower_bound([projected[em] for em in elig_m], calc_processing_time(o, pool_machines[elig_m[0]]))
                    for em in elig_m:
                        projected[em] = max(projected[em], tl)

    total_new_work = 0.0
    for o in new_orders:
        elig = [m for m in o.eligible_machines if m in pool_machines]
        if not elig:
            continue
        templates = generate_exact_nondominated_templates(o, machines=pool_machines)
        min_proc = float("inf")
        for tpl in templates:
            s_val = 0.0
            ok = True
            for q in tpl:
                p_vals = [
                    calc_processing_time(o, pool_machines[m])
                    for m in elig
                    if pool_machines[m].spindles >= q
                ]
                if not p_vals:
                    ok = False
                    break
                s_val += min(p_vals)
            if ok and s_val < min_proc:
                min_proc = s_val
        if min_proc < float("inf"):
            new_work = min_proc + min(pool_machines[m].s_setup for m in elig)
            total_new_work += new_work
            target_level = _waterfill_lower_bound([projected[m] for m in elig], new_work)
            for m in elig:
                projected[m] = max(projected[m], target_level)

    # 2. 基于全可达机台既有完工时刻与事件新增总工时求解均衡目标完工时间 T_eq^e
    reach_list = sorted(causal.reachable_machines)
    ref_level = max(
        causal.lower_bound_cmax,
        _waterfill_lower_bound([c_before[m] for m in reach_list], total_new_work),
    )

    # 3. 按预计完工时刻严格降序处理各机台局部超载缺口
    selected_uids: Set[int] = set(causal.mandatory_uids)
    machine_queue_map: Dict[str, List[Batch]] = {
        mid: [b for b in solution.machine_queues[mid].batches if b.u_id not in frozen_uids]
        for mid in reach_list
    }
    order_batches_map: Dict[str, List[int]] = {}
    uid_loc_map: Dict[int, Tuple[str, int]] = {}
    full_pos_map: Dict[int, int] = {}
    for mid, m_batches in machine_queue_map.items():
        for pos, b in enumerate(m_batches):
            order_batches_map.setdefault(b.order_id, []).append(b.u_id)
            uid_loc_map[b.u_id] = (mid, pos)
        for full_pos, b in enumerate(solution.machine_queues[mid].batches):
            full_pos_map[b.u_id] = full_pos

    for mid in sorted(reach_list, key=lambda m: (-projected[m], m)):
        raw_deficit = max(0.0, projected[mid] - ref_level)
        if raw_deficit <= _EPS:
            continue
        m_obj = pool_machines[mid]
        q_batches = machine_queue_map[mid]
        full_q_batches = solution.machine_queues[mid].batches
        if not q_batches:
            continue
        p_vals_m = [calc_processing_time(orders_dict[b.order_id], m_obj) for b in q_batches if b.order_id in orders_dict]
        mean_p_m = (sum(p_vals_m) / len(p_vals_m)) if p_vals_m else 0.0
        deficit = min(raw_deficit, max(total_new_work, 2.0 * mean_p_m))

        scored: List[Tuple[float, float, int, int, Optional[str], float, bool]] = []
        for pos, b in enumerate(q_batches):
            if b.u_id in selected_uids:
                continue
            o = orders_dict.get(b.order_id)
            if o is None:
                continue
            can_resplit = b.order_id in causal.completely_unfrozen_order_ids
            p_cur = calc_processing_time(o, m_obj)
            s_rem = compute_removal_setup_delta(full_q_batches, full_pos_map[b.u_id], m_obj)
            release_gain = p_cur + s_rem
            best_target: Optional[str] = None
            best_efficiency = 0.0
            needs_resplit = False
            for alt_m in o.eligible_machines:
                if alt_m == mid or alt_m not in pool_machines:
                    continue
                alt_obj = pool_machines[alt_m]
                if not can_resplit and alt_obj.spindles < b.stack_count:
                    continue
                gap = projected[mid] - projected[alt_m]
                if gap > _EPS:
                    eff_relief = min(release_gain, gap)
                    resplit_flag = can_resplit and (alt_obj.spindles < b.stack_count)
                    order_cost = len(order_batches_map.get(b.order_id, (b.u_id,))) if resplit_flag else 1
                    efficiency = eff_relief / float(order_cost)
                    if efficiency > best_efficiency:
                        best_efficiency = efficiency
                        best_target = alt_m
                        needs_resplit = resplit_flag
            if best_efficiency > _EPS:
                prox = abs(float(b.start_time) - t_e) if float(b.start_time) > 0 else 0.0
                scored.append((-best_efficiency, prox, b.u_id, pos, best_target, release_gain, needs_resplit))

        scored.sort()
        released = 0.0
        for _, _, uid, pos, target_m, release_gain, needs_resplit in scored:
            if uid in selected_uids:
                continue
            if projected[mid] <= ref_level + _EPS or released >= deficit - _EPS:
                break
            if needs_resplit and released > 0.0:
                sibs = [u for u in order_batches_map.get(q_batches[pos].order_id, ()) if u not in selected_uids]
                sib_work = sum(
                    calc_processing_time(
                        orders_dict[machine_queue_map[uid_loc_map[u][0]][uid_loc_map[u][1]].order_id],
                        pool_machines[uid_loc_map[u][0]],
                    )
                    for u in sibs
                    if machine_queue_map[uid_loc_map[u][0]][uid_loc_map[u][1]].order_id in orders_dict
                )
                if sib_work > 1.5 * deficit:
                    continue
            selected_uids.add(uid)
            released += release_gain
            projected[mid] = max(causal.machine_frozen_avail[mid], projected[mid] - release_gain)
            if target_m is not None:
                b = q_batches[pos]
                o = orders_dict[b.order_id]
                target_obj = pool_machines[target_m]
                n_trips = math.ceil(b.stack_count / max(1, target_obj.spindles))
                projected[target_m] += n_trips * calc_processing_time(o, target_obj) + target_obj.s_setup
            if needs_resplit:
                b = q_batches[pos]
                for sib_uid in order_batches_map.get(b.order_id, ()):
                    if sib_uid not in selected_uids:
                        selected_uids.add(sib_uid)
                        sm, spos = uid_loc_map[sib_uid]
                        sib_batch = machine_queue_map[sm][spos]
                        sib_order = orders_dict.get(sib_batch.order_id)
                        if sib_order is not None:
                            sib_gain = calc_processing_time(sib_order, pool_machines[sm])
                            projected[sm] = max(
                                causal.machine_frozen_avail[sm],
                                projected[sm] - sib_gain,
                            )
                            if sm == mid:
                                released += sib_gain

    return finalize_scope_selection(
        solution=solution,
        event_time=t_e,
        frozen_uids=frozen_uids,
        new_orders=new_orders,
        affected_uids=selected_uids,
        scope_mode=SCOPE_MODE_CAUSAL_PHYSICS,
        lower_bound_cmax=causal.lower_bound_cmax,
        zero_disturbance_optimal=False,
        causal_candidate_uids=causal.candidate_uids,
        ordered_causal_candidate_uids=causal.ordered_candidate_uids,
        mandatory_uids=causal.mandatory_uids,
        completely_unfrozen_order_ids=causal.completely_unfrozen_order_ids,
    )


