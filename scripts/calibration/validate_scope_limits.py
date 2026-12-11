"""确定性受影响域无损因果缩减与负荷均衡选域结构诊断。"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
_ENVIRONMENT_DIR = os.path.join(_PROJECT_ROOT, "environment")
_AGENT_DIR = os.path.join(_PROJECT_ROOT, "agent")

for p in (_PROJECT_ROOT, _ENVIRONMENT_DIR, _AGENT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from data_models import Batch, Machine, Order, Solution, MACHINE_CONFIGS, POOL_D
from decoder import full_decode
from dynamic_validator import load_dynamic_orders_and_events
from scope_selector import (
    DEFAULT_SCOPE_MODE,
    SCOPE_SELECTOR_VERSION,
    extract_causal_candidate_domain,
    select_physics_deficit_scope,
)
from solution_lifecycle import create_empty_solution


def construct_initial_schedule(
    orders: List[Order],
    machines_dict: Dict[str, Machine],
    pool_type: str,
) -> Solution:
    """构建确定性初始基准排程（基于需求守恒与容量约束）。"""
    sol = create_empty_solution(pool_type)
    orders_dict = {o.order_id: o for o in orders}
    m_keys = [m for m in machines_dict if "D" in m]
    m_idx = 0
    u_counter = 1

    for o in orders:
        if o.process_type != "钻孔":
            continue
        rem = o.W
        while rem > 0:
            b_size = min(2, rem)
            target_m = m_keys[m_idx % len(m_keys)]
            b = Batch(
                order_id=o.order_id,
                u_id=u_counter,
                stack_count=b_size,
                machine_id=target_m,
            )
            sol.machine_queues[target_m].batches.append(b)
            u_counter += 1
            rem -= b_size
            m_idx += 1

    ms = full_decode(sol, orders_dict=orders_dict)
    sol.makespan = ms
    return sol


def calibrate_scope_parameters() -> Dict:
    print("=" * 85)
    print("【结构诊断 1】无损因果边界缩减与负荷均衡确定性受影响域界定")
    print("=" * 85)

    scenario_path = os.path.join(
        _PROJECT_ROOT, "data", "dynamic_scenarios", "stage1", "val", "scenario_val_000.xlsx"
    )
    init_orders, dyn_events = load_dynamic_orders_and_events(scenario_path, "Sheet1")
    pool_type = POOL_D
    machines_dict = {
        cfg["machine_id"]: Machine(**cfg)
        for cfg in MACHINE_CONFIGS
        if cfg["pool_type"] == pool_type
    }
    orders_dict = {o.order_id: o for o in init_orders}
    for e in dyn_events:
        orders_dict[e.order.order_id] = e.order

    base_sol = construct_initial_schedule(init_orders, machines_dict, pool_type)
    total_batches = sum(len(q.batches) for q in base_sol.machine_queues.values())
    print(
        f"输入实例: scenario_val_000.xlsx | 初始订单数: {len(init_orders)} | "
        f"批次总数: {total_batches} | 初始完工时间: {base_sol.makespan:.2f} min"
    )

    event_diagnostics: List[Dict] = []
    print(
        f"\n{'事件ID':>12} | {'t_e(min)':>9} | {'|U_old|':>7} | {'|C_g^e|':>7} | "
        f"{'压缩比':>8} | {'无扰动最优':>10} | {'选域规模':>9} | {'时延(ms)':>9}"
    )
    print("-" * 92)

    for ev in dyn_events:
        t_e = float(ev.actual_arrival_time)
        frozen_uids = frozenset(
            b.u_id
            for q in base_sol.machine_queues.values()
            for b in q.batches
            if float(b.start_time) < t_e
        )
        t0 = time.perf_counter()
        causal = extract_causal_candidate_domain(
            solution=base_sol,
            event_time=t_e,
            frozen_uids=frozen_uids,
            new_orders=[ev.order],
            orders_dict=orders_dict,
            machines_dict=machines_dict,
        )
        sel_res = select_physics_deficit_scope(
            solution=base_sol,
            event_time=t_e,
            frozen_uids=frozen_uids,
            new_orders=[ev.order],
            orders_dict=orders_dict,
            machines_dict=machines_dict,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n_unfrozen = len(causal.unfrozen_old_uids)
        n_cand = len(causal.candidate_uids)
        comp_ratio = n_cand / max(1, n_unfrozen)
        event_diagnostics.append(
            {
                "event_id": ev.event_id,
                "event_time_min": round(t_e, 3),
                "new_order_id": ev.order.order_id,
                "unfrozen_old_count": n_unfrozen,
                "causal_candidate_count": n_cand,
                "compression_ratio": round(comp_ratio, 4),
                "lower_bound_cmax": round(float(causal.lower_bound_cmax), 3),
                "zero_disturbance_optimal": bool(causal.zero_disturbance_optimal),
                "affected_count": len(sel_res.affected_uids),
                "latency_ms": round(elapsed_ms, 3),
            }
        )
        print(
            f"{ev.event_id:>12} | {t_e:>9.2f} | {n_unfrozen:>7} | {n_cand:>7} | "
            f"{comp_ratio*100:>7.1f}% | {str(causal.zero_disturbance_optimal):>10} | "
            f"{len(sel_res.affected_uids):>9} | {elapsed_ms:>9.3f}"
        )

    print("\n" + "=" * 85)
    print("【确定性选域结构诊断结果】")
    print(f"  1. 当前主选域模式: {DEFAULT_SCOPE_MODE} ({SCOPE_SELECTOR_VERSION})")
    print("  2. 本脚本只验证因果缩减规模、零扰动判定与延迟，不替代冻结检查点下的正式测试集评测。")
    print("=" * 85)

    out_dir = os.path.join(_PROJECT_ROOT, "result", "参数标定")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "标定结果_确定性受影响域界定诊断.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "target": "Deterministic Load-Balance Affected-Domain Selection",
                "scope_mode": DEFAULT_SCOPE_MODE,
                "scope_selector_version": SCOPE_SELECTOR_VERSION,
                "event_diagnostics": event_diagnostics,
                "status": "STRUCTURAL_DIAGNOSTIC_ONLY",
                "performance_sensitivity_completed": False,
                "limitations": "Structural verification on scenario_val_000 only; full policy performance requires formal multi-seed evaluation.",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"标定数据已完整记录至: {out_file}\n")
    return {
        "ok": True,
        "status": "STRUCTURAL_DIAGNOSTIC_ONLY",
        "scope_mode": DEFAULT_SCOPE_MODE,
        "scope_selector_version": SCOPE_SELECTOR_VERSION,
    }


if __name__ == "__main__":
    calibrate_scope_parameters()
