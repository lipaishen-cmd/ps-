"""解结构生命周期管理、规范化映射、物理约束验证与原子事务。"""

from __future__ import annotations

import copy
import os
import sys
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

# 动态引入第 1 层与同层模块
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ENVIRONMENT_DIR = _THIS_DIR
_ROOT_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
for _p in [_ENVIRONMENT_DIR, _ROOT_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_models import (
    POOL_B,
    POOL_D,
    Batch,
    Machine,
    MachineQueue,
    Order,
    Solution,
)
from eligibility_builder import ALL_MACHINES, POOL_B_MACHINES, POOL_D_MACHINES
from time_model import processing_time, setup_time


def create_empty_solution(pool_type: str) -> Solution:
    """
    为指定资源池创建一个初始空解对象（初始化所有合法机床的空队列）。

    参数
    ----
    pool_type : str — POOL_D 或 POOL_B

    返回
    ----
    Solution 对象，各机器队列均为空。
    """
    if pool_type == POOL_D:
        machine_ids = POOL_D_MACHINES
    elif pool_type == POOL_B:
        machine_ids = POOL_B_MACHINES
    else:
        raise ValueError(f"未知资源池类型 '{pool_type}'，合法值为 POOL_D 或 POOL_B")

    queues: Dict[str, MachineQueue] = {}
    for mid in sorted(machine_ids):
        m = ALL_MACHINES[mid]
        queues[mid] = MachineQueue(
            machine_id=mid,
            pool_type=pool_type,
            spindles=m.spindles,
            batches=[],
            prefix_cache=[],
        )

    return Solution(
        pool_type=pool_type,
        machine_queues=queues,
        active_batches={},
        makespan=0.0,
        total_setup_time=0.0,
        spindle_utilization=0.0,
    )


def clone_solution(solution: Solution) -> Solution:
    """
    深拷贝解对象（创建完全隔离的独立内存副本，规范 9.14 节）。
    """
    return copy.deepcopy(solution)


def normalize_solution(solution: Solution) -> None:
    """
    双向规范化映射 Φ（规范 8.4 节）：
      1. 确保机器队列字典按机器编号升序排布；
      2. 重新同步解内的 active_batches 索引映射；
      3. 确保批次内部引用的 machine_id 与其所在队列一致。
    """
    # 1. 字典序排列机器队列
    sorted_queues: Dict[str, MachineQueue] = {}
    for mid in sorted(solution.machine_queues.keys()):
        sorted_queues[mid] = solution.machine_queues[mid]
    solution.machine_queues = sorted_queues

    # 2. 重新构建活跃批次索引并核对 machine_id
    active: Dict[int, Batch] = {}
    for mid, queue in solution.machine_queues.items():
        for b in queue.batches:
            b.machine_id = mid  # 强制同步归属机器
            active[b.u_id] = b
    solution.active_batches = active


def validate_solution(
    solution: Solution,
    orders_dict: Dict[str, Order],
    machines_dict: Optional[Dict[str, Machine]] = None,
    raise_exception: bool = True,
    verify_time_recurrence: bool = True,
    event_time: float = 0.0,
    frozen_uids: Optional[Iterable[int]] = None,
    release_times: Optional[Dict[str, float]] = None,
    require_decoded: bool = False,
) -> Tuple[bool, List[str]]:
    """只读校验解是否满足需求守恒、机器资格、主轴容量、u_id 唯一性与时序约束。"""
    if machines_dict is None:
        machines_dict = ALL_MACHINES

    errors: List[str] = []
    pool_type = solution.pool_type
    frozen_set: Optional[FrozenSet[int]] = (
        frozenset(int(uid) for uid in frozen_uids) if frozen_uids is not None else None
    )

    any_decoded = any(
        b.finish_time > 0.0 for q in solution.machine_queues.values() for b in q.batches
    )
    must_be_decoded = require_decoded or (verify_time_recurrence and any_decoded)

    # 1. 收集各订单在解中的实际叠板单元数与批次编号
    seen_uids: Set[int] = set()
    order_stack_sum: Dict[str, int] = {oid: 0 for oid in orders_dict.keys()}

    for mid, queue in solution.machine_queues.items():
        machine = machines_dict.get(mid)
        if machine is None:
            errors.append(f"解中包含未知机器 ID: '{mid}'")
            continue

        # A5-1: 检查机器与解所属资源池是否一致
        if machine.pool_type != pool_type:
            errors.append(
                f"TC-10 FAIL: 机器 {mid}（池={machine.pool_type}）出现在 {pool_type} 解中！"
            )

        prev_finish = 0.0
        for b_idx, b in enumerate(queue.batches):
            # A4: u_id 唯一性断言（TC-06）
            if b.u_id in seen_uids:
                errors.append(
                    f"TC-06 FAIL: 批次编号 u_id={b.u_id} 在解中重复出现！机器={mid}, 索引={b_idx}"
                )
            seen_uids.add(b.u_id)

            # 校验订单存在性
            order = orders_dict.get(b.order_id)
            if order is None:
                errors.append(
                    f"批次 u_id={b.u_id} 对应的订单 '{b.order_id}' 不在当前资源池订单字典中"
                )
                continue

            # A2: 机器资格合法性断言（TC-04）与 machine_id 一致性
            if b.machine_id != mid:
                errors.append(
                    f"队列归属冲突: 批次 u_id={b.u_id} 在机器 {mid} 队列中，但 batch.machine_id={b.machine_id!r}。"
                )
            if mid not in order.eligible_machines:
                errors.append(
                    f"TC-04 FAIL: 批次 u_id={b.u_id} (订单={b.order_id}) 被指派到不合格机器 {mid}！"
                    f"合格机器为 {order.eligible_machines}"
                )

            # A3: 主轴容量与整数性合法性断言（TC-05），须在需求累加前检查类型
            if isinstance(b.stack_count, bool) or not isinstance(b.stack_count, int) or b.stack_count <= 0:
                errors.append(
                    f"批次 u_id={b.u_id} 的叠板单元数 stack_count={b.stack_count} 必须为正整数 (类型={type(b.stack_count).__name__})"
                )
            else:
                order_stack_sum[b.order_id] += b.stack_count
                if b.stack_count > machine.spindles:
                    errors.append(
                        f"TC-05 FAIL: 批次 u_id={b.u_id} (订单={b.order_id}) 叠板数 {b.stack_count} "
                        f"超过机器 {mid} 的物理主轴数 {machine.spindles}！"
                    )

            # A5-2: 时序递增性与工时模型递推验证
            if b.finish_time <= 0.0:
                if must_be_decoded:
                    errors.append(
                        f"时序缺失违规: 机器 {mid} 活跃批次 u_id={b.u_id} 未解码 (finish_time={b.finish_time})，"
                        "已解码候选解中所有活跃批次必须具有有效开工完工时间。"
                    )
                continue

            if b.finish_time > 0.0:
                if b.start_time < 0.0:
                    errors.append(
                        f"时序异常: 批次 u_id={b.u_id} 开工时间 start_time={b.start_time:.2f} 不能为负。"
                    )
                if b.start_time < prev_finish - 1e-6:
                    errors.append(
                        f"时序冲突: 机器 {mid} 批次 u_id={b.u_id} 开工时间 {b.start_time:.2f} "
                        f"早于前一批次完工时间 {prev_finish:.2f}"
                    )
                if b.finish_time < b.start_time:
                    errors.append(
                        f"时序异常: 批次 u_id={b.u_id} 完工时间小于开工时间"
                    )
                # 独立逐批校验工时模型 p_im 与换型开工递推 (式 6, 7, 16)
                if verify_time_recurrence and order is not None:
                    p_expected = processing_time(order=order, machine=machine)
                    # 校验已解码批次的加工时间与工时模型计算结果一致
                    if abs(b.processing_time - p_expected) > 1e-4:
                        errors.append(
                            f"工时递推偏差: 机器 {mid} 批次 u_id={b.u_id} "
                            f"记录加工时间 {b.processing_time:.4f} 与工时公式计算值 {p_expected:.4f} 不符"
                        )
                    if abs(b.finish_time - (b.start_time + p_expected)) > 1e-4:
                        errors.append(
                            f"完工递推偏差: 机器 {mid} 批次 u_id={b.u_id} "
                            f"完工时间 {b.finish_time:.4f} != 开工 {b.start_time:.4f} + 工时 {p_expected:.4f}"
                        )
                    prev_oid = queue.batches[b_idx - 1].order_id if b_idx > 0 else None
                    s_expected = setup_time(
                        machine=machine,
                        prev_order_id=prev_oid,
                        curr_order_id=b.order_id,
                        is_first_batch=(b_idx == 0),
                    )
                    # 闭合式 (16) 递推验证：仅针对非冻结批次；与 decoder.py 一致，auto-freeze 须满足 prev_finish <= t_e
                    is_frozen = (
                        (frozen_set is not None and b.u_id in frozen_set)
                        or (
                            frozen_set is None
                            and event_time > 0.0
                            and b.finish_time > 0.0
                            and b.start_time >= prev_finish - 1e-6
                            and (
                                b.finish_time <= float(event_time) + 1e-9
                                or b.start_time <= float(event_time) + 1e-9
                                or (
                                    prev_finish <= float(event_time) + 1e-9
                                    and b.finish_time > b.start_time + 1e-9
                                    and (b.start_time - s_expected) <= float(event_time) + 1e-9
                                )
                            )
                        )
                    )
                    if not is_frozen:
                        rel = 0.0
                        if release_times is not None and b.order_id in release_times:
                            rel = float(release_times[b.order_id])
                        elif hasattr(order, "release_time") and order.release_time is not None:
                            rel = float(order.release_time)
                        earliest_ready = max(prev_finish, float(event_time), rel)
                        expected_start = earliest_ready + s_expected
                        if abs(b.start_time - expected_start) > 1e-4:
                            errors.append(
                                f"换型与开工递推偏差 (式 16): 机器 {mid} 批次 u_id={b.u_id} "
                                f"开工时间 {b.start_time:.4f} != max(prev={prev_finish:.4f}, event={float(event_time):.4f}, rel={rel:.4f}) + 换型 {s_expected:.4f} = {expected_start:.4f}"
                            )
                prev_finish = b.finish_time

    # A1: 订单需求精确守恒断言（TC-03）
    for oid, order in orders_dict.items():
        actual_sum = order_stack_sum.get(oid, 0)
        expected_sum = order.W
        if actual_sum != expected_sum:
            errors.append(
                f"TC-03 FAIL: 订单 '{oid}' 需求守恒不成立！"
                f"实际批次叠板单元之和={actual_sum}, 理论需求 W_i={expected_sum} (差值={actual_sum - expected_sum})"
            )

    is_valid = (len(errors) == 0)
    if not is_valid and raise_exception:
        msg = f"解状态验证失败（共 {len(errors)} 项违规）：\n" + "\n".join(f"  * {e}" for e in errors)
        raise ValueError(msg)

    return is_valid, errors
