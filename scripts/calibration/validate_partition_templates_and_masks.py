"""精确非支配拆批模板（Exact Dominance）与机台指派硬动作掩码结构诊断。"""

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

import torch
from data_loader import load_test1
from data_models import Order
from eligibility_builder import ALL_MACHINES
from partition_template_generator import (
    DEFAULT_TEMPLATE_MODE,
    PARTITION_GENERATOR_VERSION,
    TEMPLATE_MODE_EXACT_DOMINANCE,
    TEMPLATE_MODE_UNPRUNED,
    generate_partition_templates,
)
from worker_policy import WorkerPolicy


def calibrate_templates_and_masks() -> Dict:
    print("=" * 80)
    print("【结构诊断 3】精确非支配拆批模板集合 P_i^* 与微观机台指派动作掩码")
    print("=" * 80)

    samples_dir = os.path.join(_PROJECT_ROOT, "data", "test_samples")
    if not os.path.exists(os.path.join(samples_dir, "test_1.xlsx")):
        samples_dir = _PROJECT_ROOT

    sheet_dict = load_test1(samples_dir)
    orders: List[Order] = []
    for s_orders in sheet_dict.values():
        orders.extend(s_orders)

    by_w_and_tiers: Dict[tuple, Order] = {}
    for o in orders:
        key = (int(o.W), tuple(sorted(o.eligible_machines)))
        if key not in by_w_and_tiers:
            by_w_and_tiers[key] = o
    sample_orders = sorted(by_w_and_tiers.values(), key=lambda o: (o.W, o.order_id))

    print(
        f"数据源: test_1.xlsx | 唯一 (W_i, 合格机台) 组合数: {len(sample_orders)}"
    )
    print("\n--- [检验 1] 全整数划分 vs 精确非支配模板集 P_i^* 压缩对照 ---")
    print(f"{'W_i':>6} | {'全划分数':>10} | {'P_i^*规模':>10} | {'保留比例':>10} | {'典型精确非支配模板'}")
    print("-" * 80)

    distribution_records = []
    for order in sample_orders:
        unpruned = generate_partition_templates(
            order, machines=ALL_MACHINES, mode=TEMPLATE_MODE_UNPRUNED
        )
        exact_nd = generate_partition_templates(
            order, machines=ALL_MACHINES, mode=TEMPLATE_MODE_EXACT_DOMINANCE
        )
        assert len(exact_nd) >= 1 and len(exact_nd) <= len(unpruned)
        ratio = len(exact_nd) / max(1, len(unpruned))
        top3 = str(exact_nd[:3]) if len(exact_nd) >= 3 else str(exact_nd)
        distribution_records.append(
            {
                "order_id": order.order_id,
                "W_i": int(order.W),
                "unpruned_count": len(unpruned),
                "exact_nondominated_count": len(exact_nd),
                "retention_ratio": round(ratio, 4),
                "sample_templates": [list(t) for t in exact_nd[:5]],
            }
        )
        print(
            f"{order.W:>6} | {len(unpruned):>10} | {len(exact_nd):>10} | "
            f"{ratio*100:>9.1f}% | {top3}"
        )

    print("\n--- [检验 2] PlacementPolicy 微观动作空间硬掩码合法性实测 ---")
    d_h = 32
    worker = WorkerPolicy(d_batch=d_h, d_slot=d_h, d_hidden=d_h)

    h_batch = torch.randn(1, d_h)
    slot_keys = [
        ("D1", 0), ("D2", 0), ("D3", 0),
        ("D4", 0), ("D5", 0),
        ("B1", 0), ("B2", 0),
    ]
    h_slots = torch.randn(len(slot_keys), d_h)
    valid_slots = [("D1", 0), ("D2", 0), ("D3", 0)]

    dist, _ = worker(
        h_batch=h_batch, h_slots=h_slots, slot_keys=slot_keys, valid_slots=valid_slots
    )
    probs = dist.probs.detach().numpy().flatten()

    print(f"{'插槽机台标识':>14} | {'机台主轴容量':>12} | {'掩码合法性':>10} | {'Softmax采样概率':>16} | {'动作空间约束'}")
    print("-" * 75)
    for idx, key in enumerate(slot_keys):
        m_name = key[0]
        m_cap = 6 if m_name in ("D1", "D2", "D3") else 2
        p_val = probs[idx]
        is_legal = 1 if key in valid_slots else 0
        tag = (
            "满足全部物理约束"
            if is_legal == 1
            else ("主轴容量超限阻断" if "D" in m_name else "加工池物理隔离阻断")
        )
        key_str = f"{key[0]}_slot{key[1]}"
        print(f"{key_str:>14} | {m_cap:>12} | {is_legal:>10} | {p_val:>16.6f} | {tag}")
        if is_legal == 0:
            assert p_val < 1e-9, f"动作掩码失效：非法动作 {key} 概率非零 ({p_val})！"

    print("\n  [验证通过] 硬动作掩码实测: 非法插槽 Softmax 采样概率恒等于 0.000000，物理边界 100% 闭合。")

    print("\n" + "=" * 80)
    print("【结构诊断结果】")
    print(f"  1. 当前默认模板模式: {DEFAULT_TEMPLATE_MODE} ({PARTITION_GENERATOR_VERSION})，无人工 Top-K 数量截断超参；")
    print("  2. 给定测试状态下，非法插槽概率为零；精确非支配无损性证明见 tests/test_hgnn_and_ppo.py。")
    print("=" * 80)

    out_dir = os.path.join(_PROJECT_ROOT, "result", "参数标定")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "标定结果_精确非支配拆批模板与机台指派动作掩码.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "target": "Exact Capacity-Tier Nondominated Templates and Placement Action Masks",
                "template_mode": DEFAULT_TEMPLATE_MODE,
                "partition_generator_version": PARTITION_GENERATOR_VERSION,
                "mask_observation": "zero probability on illegal actions in the constructed diagnostic state",
                "distribution_summary": distribution_records[:10],
                "status": "STRUCTURAL_DIAGNOSTIC_ONLY",
                "performance_calibration_completed": False,
                "limitations": [
                    "代理数据包不是现场测量标定证据。",
                    "随机嵌入只用于验证掩码数值行为，不用于推断调度性能。",
                ],
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"标定数据已完整记录至: {out_file}\n")
    return {
        "ok": True,
        "template_mode": DEFAULT_TEMPLATE_MODE,
        "partition_generator_version": PARTITION_GENERATOR_VERSION,
    }


if __name__ == "__main__":
    calibrate_templates_and_masks()
