"""Offline deterministic baseline candidate builder (for baseline comparison only)."""

from __future__ import annotations

import copy
from typing import Callable, List, Optional, Tuple

from data_models import Batch, Solution, allocate_uid
from decoder import full_decode
from dynamic_event_manager import DynamicRescheduleContext, InfeasibleHeuristicError
from partition_template_generator import DEFAULT_TEMPLATE_MODE, generate_partition_templates
from solution_lifecycle import normalize_solution

def build_independent_baseline_candidate(
    manager,
    context: Optional[DynamicRescheduleContext] = None,
    max_templates: int = 16,
    template_mode: str = DEFAULT_TEMPLATE_MODE,
) -> Solution:
    """
    构造离线对比实验用的确定性基线候选；不得接入训练、状态、奖励或部署。
    1. 冻结前缀与稳定补集在物理机台队列上保持原样不变；
    2. 仅移出确定性受影响域中的旧批次；
    3. 对新到达订单采用贪心最大整批拆分确定分批模板；
    4. 全量决策域子批按 (新插单优先, 业务优先级, 释放时间, 交期, 订单ID, 批量降序, uid) 排序；
    5. 枚举各子批的全部合法插槽，按完整解码后的五元字典序
       (ΔCmax, Cmax, 当前子批完成时刻, 槽位, 机台索引) 确定性极小化放置；
    6. 调用统一物理解码器完成半主动时间递推，输出完整闭环候选解。
    """
    if context is None:
        context = manager.active_context
    if context is None:
        raise RuntimeError("尚未触发事件，无法构造独立离线基线解。")

    candidate = context.base_solution.copy()
    affected_set = set(context.affected_uids)
    frozen_set = set(context.frozen_uids)

    # 1. 仅移出受影响域旧批次；冻结前缀与稳定补集原样保留在快照队列中
    removed_batches: List[Batch] = []
    for queue in candidate.machine_queues.values():
        kept: List[Batch] = []
        for b in queue.batches:
            if b.u_id in affected_set:
                removed_batches.append(b)
            else:
                kept.append(b)
        queue.batches = kept

    # 重新解码移出受影响批次后的解，获取精确的基线完工时间
    normalize_solution(candidate)
    full_decode(
        candidate,
        context.orders,
        manager.machines_dict,
        event_time=context.event_time,
        frozen_uids=context.frozen_uids,
    )
    current_cmax = float(candidate.makespan)

    # 2. 为新到达订单通过贪心最大整批拆分选定基准分批模板
    priority_rank = {"高": 0, "中": 1, "普通": 2}
    new_orders = [context.orders[oid] for oid in context.new_order_ids if oid in context.orders]
    new_orders.sort(
        key=lambda o: (
            priority_rank.get(o.priority, 9),
            float(o.release_time) if hasattr(o, "release_time") and o.release_time is not None else 0.0,
            float(o.due_date) if hasattr(o, "due_date") and o.due_date is not None else 0.0,
            o.order_id,
        )
    )

    staged_new_batches: List[Batch] = []
    for order in new_orders:
        templates = generate_partition_templates(
            order,
            max_templates=max_templates,
            machines=manager.machines_dict,
            mode=template_mode,
        )
        available_caps = [
            manager.machines_dict[mid].spindles
            for mid in order.eligible_machines
            if mid in manager.machines_dict
        ]
        max_cap = max(available_caps, default=0)
        valid_templates = [t for t in templates if max_cap > 0 and max(t) <= max_cap]
        if not valid_templates:
            raise InfeasibleHeuristicError(
                f"订单 {order.order_id} 在可用机台主轴容量约束下没有合法的拆批模板。"
            )

        # 字典序：子批数升序, 首批容量降序, 模板内容字典序
        valid_templates.sort(key=lambda t: (len(t), -t[0], t))
        best_template = valid_templates[0]

        for stack_count in best_template:
            staged_new_batches.append(
                Batch(
                    order_id=order.order_id,
                    u_id=allocate_uid(),
                    stack_count=stack_count,
                    machine_id="",
                )
            )

    # 3. 收集受影响域旧批次
    staged_affected_batches: List[Batch] = []
    for b in removed_batches:
        staged_affected_batches.append(
            Batch(
                order_id=b.order_id,
                u_id=b.u_id,
                stack_count=b.stack_count,
                machine_id="",
            )
        )

    # 4. 全量决策域子批确定性排序
    def batch_decision_order(b: Batch):
        o = context.orders[b.order_id]
        is_new = 0 if b.order_id in context.new_order_ids else 1
        p_rank = priority_rank.get(o.priority, 9)
        rel = float(o.release_time) if hasattr(o, "release_time") and o.release_time is not None else 0.0
        due = float(o.due_date) if hasattr(o, "due_date") and o.due_date is not None else 0.0
        return (is_new, p_rank, rel, due, o.order_id, -b.stack_count, b.u_id)

    all_staged = staged_new_batches + staged_affected_batches
    all_staged.sort(key=batch_decision_order)

    # 机器有序索引映射（用于打破平局）
    machine_order = sorted(manager.machines_dict.keys())
    machine_idx_map = {m: idx for idx, m in enumerate(machine_order)}

    # 5. 逐个子批枚举全部合法插槽，并按统一五元字典序选择。
    for batch in all_staged:
        order = context.orders[batch.order_id]
        eligible_mids = [
            mid for mid in order.eligible_machines
            if mid in manager.machines_dict
            and manager.machines_dict[mid].pool_type == manager.pool_type
            and manager.machines_dict[mid].spindles >= batch.stack_count
        ]
        if not eligible_mids:
            raise InfeasibleHeuristicError(f"离线基线子批 order={batch.order_id}, uid={batch.u_id} 没有可用合格机台。")

        valid_slots: List[Tuple[str, int]] = []
        for mid in eligible_mids:
            queue = candidate.machine_queues[mid]
            frozen_positions = [
                idx for idx, queued in enumerate(queue.batches) if queued.u_id in frozen_set
            ]
            frozen_tail = max(frozen_positions, default=-1) + 1
            valid_slots.extend((mid, pos) for pos in range(frozen_tail, len(queue.batches) + 1))
        if not valid_slots:
            raise InfeasibleHeuristicError(f"离线基线子批 order={batch.order_id}, uid={batch.u_id} 没有可行机台插槽。")

        decoded_candidates: List[Tuple[Tuple[float, float, float, int, int], Solution]] = []
        for slot in valid_slots:
            target_mid, slot_l = slot
            trial = candidate.copy()
            trial_batch = copy.deepcopy(batch)
            trial_batch.machine_id = target_mid
            trial.machine_queues[target_mid].insert_at(slot_l, trial_batch)
            normalize_solution(trial)
            full_decode(
                trial,
                context.orders,
                manager.machines_dict,
                event_time=context.event_time,
                frozen_uids=context.frozen_uids,
            )
            placed = next(
                queued
                for queue in trial.machine_queues.values()
                for queued in queue.batches
                if queued.u_id == batch.u_id
            )
            score = (
                float(trial.makespan) - current_cmax,
                float(trial.makespan),
                float(placed.finish_time),
                int(slot_l),
                int(machine_idx_map.get(target_mid, 999)),
            )
            decoded_candidates.append((score, trial))

        _, candidate = min(decoded_candidates, key=lambda item: item[0])
        current_cmax = float(candidate.makespan)

    normalize_solution(candidate)
    full_decode(
        candidate,
        context.orders,
        manager.machines_dict,
        event_time=context.event_time,
        frozen_uids=context.frozen_uids,
    )
    return candidate

def run_independent_baseline(
    manager,
    context: Optional[DynamicRescheduleContext] = None,
    reference_builder: Optional[Callable[[DynamicRescheduleContext], Solution]] = None,
    max_templates: int = 16,
    template_mode: str = DEFAULT_TEMPLATE_MODE,
) -> Solution:
    """仅供离线对比实验显式调用；主算法禁止调用。"""
    if context is None:
        context = manager.active_context
    if context is None:
        raise RuntimeError("尚未触发事件，无法运行独立离线基线。")
    if reference_builder is not None:
        candidate = reference_builder(context)
        tx = manager.begin_transaction(context)
        errors = tx.validate(candidate)
        tx.rollback()
        if errors:
            raise ValueError("独立确定性基线未通过冻结签名或物理约束校验：" + "；".join(errors))
        reference = candidate.copy()
        normalize_solution(reference)
        return reference

    success = False
    last_errors: List[str] = []
    try:
        candidate = build_independent_baseline_candidate(
            manager,
            context,
            max_templates=max_templates,
            template_mode=template_mode,
        )
        tx = manager.begin_transaction(context)
        errors = tx.validate(candidate)
        tx.rollback()
        if not errors:
            success = True
        else:
            last_errors = errors
    except Exception as exc:
        last_errors = [str(exc)]

    if not success:
        raise ValueError("独立确定性基线未找到可行后继排程：" + "；".join(last_errors))

    reference = candidate.copy()
    normalize_solution(reference)
    return reference


