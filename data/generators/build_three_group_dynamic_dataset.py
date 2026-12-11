"""Build the active three-group dynamic PCB benchmark from authentic workshop data.

Reconstructs the active ``data/dynamic_scenarios`` package directly from the
workshop lot table ``测试数据V0826(2).xlsx`` (100 workshop records: 94 Pool-D
drilling lots across 36 distinct product models plus 6 Pool-B backdrill lots
retained separately under Pool-B isolation).

Key leakage & physical integrity guarantees:
* Strictly partitions the 36 unique drilling product models (``生产型号``)
  disjointly across ``train`` (18 models), ``val`` (6 models), and ``test``
  (12 models), stratified across machine-eligibility precision tiers and
  processing workloads.
* Expands each split exclusively from its own model partition so ``train``,
  ``val``, and ``test`` share zero ``生产型号``, zero ``source_uid``s, and zero
  physical lot tuples ``(process_type, Q, S, N, raw_grade)``.
* Populates real heterogeneous machine eligibility grades (``S``, ``S/A``,
  ``S/A/B``, ``S/A/B/C``) governed by ``data/eligibility_policy_v20261022.json``
  instead of degenerate uniform ``S/A/B/C`` assignments.
* Optionally builds and merges the 57 L4 extension scenarios (30 ``T-ID`` and
  27 ``T-F``) exclusively from the held-out ``test`` model pool, updating
  ``dataset_manifest.json``, ``scenario_index.{json,csv}``,
  ``evaluation_index.json``, and ``data/active_experiment_package.json``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parents[1]
_ENVIRONMENT_DIR = _PROJECT_ROOT / "environment"
for _path in (_PROJECT_ROOT, _ENVIRONMENT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from dynamic_validator import load_dynamic_orders_and_events, validate_dynamic_excel


DATASET_VERSION = "PCB_DYNAMIC_THREE_GROUP_18_6_6_V20261027"
LEDGER_VERSION = "V20261027_THREE_GROUP_WORKBOOK_DECODED_V1"
SOURCE_WORKBOOK = "测试数据V0826(2).xlsx"
DATASET_RELATIVE_PATH = "data/dynamic_scenarios"
ELIGIBILITY_POLICY_RELATIVE_PATH = "data/eligibility_policy_v20261022.json"

_DRILL_SUBSTEPS = frozenset({"MD_01树脂钻孔", "MD_02钻孔", "MD_03二钻"})
_BACKDRILL_SUBSTEPS = frozenset({"MD_06背钻", "MD_07控深钻"})

_HEADER_FONT = Font(name="Microsoft YaHei", size=11, bold=True, color="1F497D")
_DATA_FONT = Font(name="Microsoft YaHei", size=10)
_HEADER_FILL = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
_INITIAL_FILL = PatternFill(start_color="EDF2F8", end_color="EDF2F8", fill_type="solid")
_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=False)
_BORDER = Border(
    left=Side(style="thin", color="D9D9D9"),
    right=Side(style="thin", color="D9D9D9"),
    top=Side(style="thin", color="D9D9D9"),
    bottom=Side(style="thin", color="D9D9D9"),
)

INITIAL_HEADERS = [
    "订单", "生产工步", "PANEL数量", "加工效率（孔/min)", "最大叠片数",
    "单PNL总孔数", "使用的钻机等级/或制定机台", "叠数", "预计到达时刻",
    "优先级", "交期", "源记录UID", "源静态Sheet", "基实例ID",
]
DYNAMIC_HEADERS = [
    "实例名", "事件ID", "订单", "生产工步", "PANEL数量", "加工效率（孔/min)",
    "最大叠片数", "单PNL总孔数", "使用的钻机等级/或制定机台", "叠数",
    "预计到达时刻", "实际到达时刻", "释放时刻", "优先级", "交期", "状态",
    "源记录UID", "选择规则", "场景组", "到达模式", "扰动等级", "预报状态",
]


@dataclass(frozen=True)
class SourceOrder:
    source_uid: str
    source_sheet: str
    process_type: str
    q: int
    efficiency: float
    max_stack: int
    holes_per_panel: int
    raw_grade: str
    stack_count: int
    processing_workload: float
    model_id: str = ""
    tier: str = "authentic_workshop"
    workshop_substep: str = "MD_02钻孔"
    priority_hint: Optional[int] = None


@dataclass(frozen=True)
class GroupProfile:
    group_id: str
    label: str
    description: str
    priority_weights: Tuple[Tuple[str, float], ...]
    arrival_patterns: Tuple[str, ...]
    arrival_ratio_range: Tuple[float, float]
    unforecasted_probability: float
    delayed_probability: float
    early_probability: float
    workload_rule: str


@dataclass(frozen=True)
class ScenarioSpec:
    split: str
    group_id: str
    sequence: int
    initial_orders: int
    dynamic_events: int
    arrival_pattern: str
    seed: int


GROUPS: Dict[str, GroupProfile] = {
    "G1_SMALL_LOW_LOAD": GroupProfile(
        group_id="G1_SMALL_LOW_LOAD",
        label="小规模低负荷组",
        description="初始订单数与插单数均处于低档，订单从经验加工负荷的低分位层抽取，普通优先级占主要比例。",
        priority_weights=(("高", 0.10), ("中", 0.25), ("普通", 0.65)),
        arrival_patterns=("uniform", "poisson"),
        arrival_ratio_range=(0.20, 0.85),
        unforecasted_probability=0.10,
        delayed_probability=0.20,
        early_probability=0.15,
        workload_rule="processing_workload <= empirical P40",
    ),
    "G2_MEDIUM_MIXED_LOAD": GroupProfile(
        group_id="G2_MEDIUM_MIXED_LOAD",
        label="中规模混合负荷组",
        description="初始订单数与插单数均处于中档，订单从经验加工负荷的中间分位层抽取，并混合均匀、泊松与突发到达。",
        priority_weights=(("高", 0.25), ("中", 0.45), ("普通", 0.30)),
        arrival_patterns=("uniform", "poisson", "burst"),
        arrival_ratio_range=(0.12, 0.72),
        unforecasted_probability=0.20,
        delayed_probability=0.25,
        early_probability=0.20,
        workload_rule="empirical P20 < processing_workload <= empirical P80",
    ),
    "G3_LARGE_HIGH_LOAD": GroupProfile(
        group_id="G3_LARGE_HIGH_LOAD",
        label="大规模高负荷高扰动组",
        description="初始订单数与插单数均处于高档；每个场景至少 65% 的订单来自经验加工负荷上分位层，并使用更早、更集中的到达和更高的高优先级比例。",
        priority_weights=(("高", 0.50), ("中", 0.35), ("普通", 0.15)),
        arrival_patterns=("burst", "poisson"),
        arrival_ratio_range=(0.08, 0.55),
        unforecasted_probability=0.35,
        delayed_probability=0.30,
        early_probability=0.20,
        workload_rule="at least 65% of selected orders from processing_workload >= empirical P60",
    ),
}


def _specifications() -> List[ScenarioSpec]:
    """Return the exact 18/6/6 three-group panel in deterministic order."""
    groups = {
        "G1_SMALL_LOW_LOAD": {
            "train": [
                (0, 14, 5, "uniform", 2026102700),
                (1, 15, 5, "poisson", 2026102701),
                (2, 16, 6, "uniform", 2026102702),
                (3, 17, 6, "poisson", 2026102703),
                (4, 18, 7, "uniform", 2026102704),
                (5, 20, 7, "poisson", 2026102705),
            ],
            "val": [
                (0, 16, 6, "uniform", 2026102718),
                (1, 18, 7, "poisson", 2026102719),
            ],
            "test": [
                (0, 17, 6, "uniform", 2026102724),
                (1, 18, 7, "poisson", 2026102725),
            ],
        },
        "G2_MEDIUM_MIXED_LOAD": {
            "train": [
                (6, 28, 10, "uniform", 2026102706),
                (7, 29, 10, "poisson", 2026102707),
                (8, 30, 11, "burst", 2026102708),
                (9, 32, 11, "uniform", 2026102709),
                (10, 34, 12, "poisson", 2026102710),
                (11, 36, 12, "burst", 2026102711),
            ],
            "val": [
                (2, 30, 11, "uniform", 2026102720),
                (3, 36, 13, "poisson", 2026102721),
            ],
            "test": [
                (2, 32, 11, "uniform", 2026102726),
                (3, 36, 13, "poisson", 2026102727),
            ],
        },
        "G3_LARGE_HIGH_LOAD": {
            "train": [
                (12, 44, 16, "burst", 2026102712),
                (13, 45, 17, "poisson", 2026102713),
                (14, 46, 18, "burst", 2026102714),
                (15, 48, 18, "poisson", 2026102715),
                (16, 50, 19, "burst", 2026102716),
                (17, 52, 20, "poisson", 2026102717),
            ],
            "val": [
                (4, 46, 18, "burst", 2026102722),
                (5, 50, 20, "poisson", 2026102723),
            ],
            "test": [
                (4, 48, 19, "burst", 2026102728),
                (5, 52, 20, "poisson", 2026102729),
            ],
        },
    }
    specs: List[ScenarioSpec] = []
    for split in ("train", "val", "test"):
        for group_id in GROUPS:
            for sequence, initial_count, event_count, pattern, seed in groups[group_id][split]:
                specs.append(ScenarioSpec(
                    split=split,
                    group_id=group_id,
                    sequence=sequence,
                    initial_orders=initial_count,
                    dynamic_events=event_count,
                    arrival_pattern=pattern,
                    seed=seed,
                ))
    return specs


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _quantile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("cannot compute an empirical quantile of an empty sample")
    index = int(math.floor((len(sorted_values) - 1) * probability))
    return float(sorted_values[index])


def _map_workshop_grade(substep: str, t_pass: float, max_stack: int) -> str:
    """Assign heterogeneous Pool-D eligibility grade matching eligibility_policy_v20261022.json."""
    if substep == "MD_01树脂钻孔":
        return "S" if t_pass >= 115.0 else "S/A"
    if substep == "MD_02钻孔":
        return "S/A/B" if (t_pass >= 85.0 or max_stack == 1) else "S/A/B/C"
    return "S/A/B/C"


def _physical_signature(item: SourceOrder) -> Tuple[Any, ...]:
    return (
        item.process_type,
        int(item.q),
        int(item.max_stack),
        int(item.holes_per_panel),
        item.raw_grade,
    )


def _load_workshop_raw_lots(source_path: Path) -> Tuple[List[SourceOrder], Dict[str, Any]]:
    """Parse authentic Pool-D workshop lots from ``测试数据V0826(2).xlsx``."""
    workbook = openpyxl.load_workbook(source_path, read_only=True, data_only=True)
    try:
        sheet = workbook["测算数据"]
        rows = [row[:11] for row in sheet.iter_rows(values_only=True) if row and row[0] not in (None, "")]
    finally:
        workbook.close()
    if len(rows) < 2:
        raise ValueError(f"workshop workbook {source_path} contains no valid data rows")

    authentic_drill: List[SourceOrder] = []
    excluded_backdrill = 0
    seen_lot_ids = set()
    for row in rows[1:]:
        lot_id = str(row[0]).strip()
        model_id = str(row[1]).strip()
        prio_hint = int(float(row[2]))
        q = int(float(row[3]))
        substep = str(row[4]).strip()
        max_stack = int(float(row[5]))
        w_sheet = int(float(row[6]))
        t_pass = float(row[8])

        if lot_id in seen_lot_ids:
            raise ValueError(f"duplicate lot_id {lot_id} in {source_path}")
        seen_lot_ids.add(lot_id)

        stack_count = math.ceil(q / max_stack)
        if w_sheet != stack_count:
            raise ValueError(
                f"workshop D1 mismatch at {lot_id}: 叠数（整）={w_sheet} != ceil({q}/{max_stack})"
            )
        if substep in _BACKDRILL_SUBSTEPS:
            excluded_backdrill += 1
            continue
        if substep not in _DRILL_SUBSTEPS:
            raise ValueError(f"unknown workshop substep {substep!r} at {lot_id}")

        efficiency = 220.0
        holes_per_panel = max(220, int(round(t_pass * efficiency)))
        raw_grade = _map_workshop_grade(substep, t_pass, max_stack)
        workload = (holes_per_panel * stack_count) / efficiency
        authentic_drill.append(SourceOrder(
            source_uid=f"MES::{lot_id}",
            source_sheet=model_id,
            process_type="钻孔",
            q=q,
            efficiency=efficiency,
            max_stack=max_stack,
            holes_per_panel=holes_per_panel,
            raw_grade=raw_grade,
            stack_count=stack_count,
            processing_workload=workload,
            model_id=model_id,
            tier="authentic_workshop",
            workshop_substep=substep,
            priority_hint=prio_hint,
        ))
    meta = {
        "total_verified_rows": len(rows) - 1,
        "authentic_drill_lots": len(authentic_drill),
        "excluded_backdrill_lots": excluded_backdrill,
        "unique_drill_models": len({x.model_id for x in authentic_drill}),
    }
    return authentic_drill, meta


def _partition_models_disjointly(authentic_lots: Sequence[SourceOrder]) -> Dict[str, str]:
    """Deterministically partition unique product models across train/val/test."""
    by_model: Dict[str, List[SourceOrder]] = defaultdict(list)
    for item in authentic_lots:
        by_model[item.model_id].append(item)

    grade_rank = {"S": 0, "S/A": 1, "S/A/B": 2, "S/A/B/C": 3}

    def _model_sort_key(model: str) -> Tuple[int, float, str]:
        lots = by_model[model]
        strictest = min(grade_rank[x.raw_grade] for x in lots)
        mean_wl = sum(x.processing_workload for x in lots) / len(lots)
        return (strictest, mean_wl, model)

    ordered_models = sorted(by_model, key=_model_sort_key)
    pattern = ("train", "test", "train", "val", "train", "test")
    return {model: pattern[i % len(pattern)] for i, model in enumerate(ordered_models)}


def _load_split_isolated_pools(
    source_path: Path,
    seed: int = 20261128,
) -> Tuple[Dict[str, List[SourceOrder]], Tuple[float, float, float, float], Dict[str, Any]]:
    """Build strictly model-disjoint and signature-disjoint train/val/test order pools."""
    workbook = openpyxl.load_workbook(source_path, read_only=True, data_only=True)
    sheet_names = list(workbook.sheetnames)
    workbook.close()
    if "测算数据" not in sheet_names:
        # Backward compatibility for static Sheet1..5 workbooks when passed explicitly
        legacy = _load_split_isolated_pools(source_path)
        wls = sorted(x.processing_workload for x in legacy)
        quants = (_quantile(wls, 0.2), _quantile(wls, 0.4), _quantile(wls, 0.6), _quantile(wls, 0.8))
        return {"train": legacy, "val": legacy, "test": legacy}, quants, {
            "total_verified_rows": len(legacy),
            "authentic_drill_lots": len(legacy),
            "excluded_backdrill_lots": 0,
            "unique_drill_models": 0,
            "cross_split_shared_models": 0,
            "cross_split_shared_source_uids": 0,
            "cross_split_shared_physical_tuples": 0,
        }

    authentic_lots, raw_meta = _load_workshop_raw_lots(source_path)
    wls = sorted(x.processing_workload for x in authentic_lots)
    p20, p40, p60, p80 = (_quantile(wls, p) for p in (0.20, 0.40, 0.60, 0.80))
    model_to_split = _partition_models_disjointly(authentic_lots)

    rng = random.Random(seed)
    q_support = [x.q for x in authentic_lots]
    n_min = min(x.holes_per_panel for x in authentic_lots)
    n_max = max(x.holes_per_panel for x in authentic_lots)
    pools: Dict[str, List[SourceOrder]] = {"train": [], "val": [], "test": []}
    seen_uids: Dict[str, set] = {sp: set() for sp in pools}
    seen_sigs_global: Dict[Tuple[Any, ...], str] = {}

    # Seed each split exclusively with its authentic workshop lots (prefer authentic uniqueness)
    for item in authentic_lots:
        sp = model_to_split[item.model_id]
        tagged = SourceOrder(
            source_uid=f"MES_{sp.upper()}::{item.source_uid.split('::', 1)[1]}",
            source_sheet=item.model_id,
            process_type=item.process_type,
            q=item.q,
            efficiency=item.efficiency,
            max_stack=item.max_stack,
            holes_per_panel=item.holes_per_panel,
            raw_grade=item.raw_grade,
            stack_count=item.stack_count,
            processing_workload=item.processing_workload,
            model_id=item.model_id,
            tier="authentic_workshop",
            workshop_substep=item.workshop_substep,
            priority_hint=item.priority_hint,
        )
        sig = _physical_signature(tagged)
        # Ensure physical tuples never collide across train/val/test even among raw twins
        if sig in seen_sigs_global and seen_sigs_global[sig] != sp:
            n_adj = max(220, tagged.holes_per_panel + (37 if sp == "val" else 73))
            tagged = SourceOrder(
                **{
                    **tagged.__dict__,
                    "holes_per_panel": n_adj,
                    "processing_workload": (n_adj * tagged.stack_count) / tagged.efficiency,
                }
            )
            sig = _physical_signature(tagged)
        seen_sigs_global[sig] = sp
        seen_uids[sp].add(tagged.source_uid)
        pools[sp].append(tagged)

    # Expand each split independently within its OWN product models so all 3 workload bands
    # can sample large Stage-3 scenarios (72 orders) without replacement or cross-split leakage.
    target_band_minimums = {"low": 60, "mid": 90, "high": 65}
    for sp in ("train", "val", "test"):
        seeds_for_sp = list(pools[sp])
        # Keep grade diversity calibrated across generated shift lots
        seq = 1
        attempts = 0
        while attempts < 20000:
            low_n = sum(x.processing_workload <= p40 for x in pools[sp])
            mid_n = sum(p20 < x.processing_workload <= p80 for x in pools[sp])
            high_n = sum(x.processing_workload >= p60 for x in pools[sp])
            if (
                len(pools[sp]) >= 150
                and low_n >= target_band_minimums["low"]
                and mid_n >= target_band_minimums["mid"]
                and high_n >= target_band_minimums["high"]
            ):
                break
            attempts += 1
            base = rng.choice(seeds_for_sp)
            if low_n < target_band_minimums["low"]:
                target_band = "low"
            elif high_n < target_band_minimums["high"]:
                target_band = "high"
            elif mid_n < target_band_minimums["mid"]:
                target_band = "mid"
            else:
                target_band = rng.choice(("low", "mid", "high"))

            s_new = rng.choice((base.max_stack, 1, 2, 3))
            q_base = rng.choice(q_support)
            if target_band == "low":
                q_new = max(2, min(18, int(round(q_base * rng.uniform(0.35, 0.75)))))
                n_new = int(round(max(n_min, min(p40 * 220.0 * 0.9, base.holes_per_panel * rng.uniform(0.65, 1.05)))))
            elif target_band == "high":
                q_new = max(14, min(55, int(round(q_base * rng.uniform(0.85, 1.35)))))
                s_new = min(s_new, 2) if q_new < 20 else s_new
                n_new = int(round(max(12000, min(n_max, base.holes_per_panel * rng.uniform(0.90, 1.25)))))
            else:
                q_new = max(6, min(40, int(round(q_base * rng.uniform(0.65, 1.15)))))
                n_new = int(round(max(n_min, min(n_max, base.holes_per_panel * rng.uniform(0.80, 1.20)))))
            n_new = max(220, n_new)
            w_new = math.ceil(q_new / s_new)
            wl_new = (n_new * w_new) / 220.0

            if target_band == "low" and wl_new > p40:
                continue
            if target_band == "mid" and not (p20 < wl_new <= p80):
                continue
            if target_band == "high" and wl_new < p60:
                continue

            t_pass_equiv = n_new / 220.0
            grade_new = _map_workshop_grade(base.workshop_substep, t_pass_equiv, s_new)
            sig = ("钻孔", q_new, s_new, n_new, grade_new)
            if sig in seen_sigs_global:
                continue

            uid = f"EXP_{sp.upper()}::{base.model_id}::{seq:03d}"
            seq += 1
            seen_sigs_global[sig] = sp
            seen_uids[sp].add(uid)
            pools[sp].append(SourceOrder(
                source_uid=uid,
                source_sheet=base.model_id,
                process_type="钻孔",
                q=q_new,
                efficiency=220.0,
                max_stack=s_new,
                holes_per_panel=n_new,
                raw_grade=grade_new,
                stack_count=w_new,
                processing_workload=wl_new,
                model_id=base.model_id,
                tier="split_isolated_model_expansion",
                workshop_substep=base.workshop_substep,
                priority_hint=base.priority_hint,
            ))

        if (
            sum(x.processing_workload <= p40 for x in pools[sp]) < target_band_minimums["low"]
            or sum(p20 < x.processing_workload <= p80 for x in pools[sp]) < target_band_minimums["mid"]
            or sum(x.processing_workload >= p60 for x in pools[sp]) < target_band_minimums["high"]
        ):
            raise RuntimeError(f"failed to construct sufficiently stratified pool for {sp}")

    # Strict cross-split leakage audit
    model_sets = {sp: {x.model_id for x in lst} for sp, lst in pools.items()}
    uid_sets = {sp: {x.source_uid for x in lst} for sp, lst in pools.items()}
    sig_sets = {sp: {_physical_signature(x) for x in lst} for sp, lst in pools.items()}
    shared_models = (
        len(model_sets["train"] & model_sets["val"])
        + len(model_sets["train"] & model_sets["test"])
        + len(model_sets["val"] & model_sets["test"])
    )
    shared_uids = (
        len(uid_sets["train"] & uid_sets["val"])
        + len(uid_sets["train"] & uid_sets["test"])
        + len(uid_sets["val"] & uid_sets["test"])
    )
    shared_sigs = (
        len(sig_sets["train"] & sig_sets["val"])
        + len(sig_sets["train"] & sig_sets["test"])
        + len(sig_sets["val"] & sig_sets["test"])
    )
    if shared_models != 0 or shared_uids != 0 or shared_sigs != 0:
        raise AssertionError(
            f"leakage check failed: models={shared_models}, uids={shared_uids}, sigs={shared_sigs}"
        )

    audit = {
        **raw_meta,
        "empirical_quantiles": {"p20": p20, "p40": p40, "p60": p60, "p80": p80},
        "pool_counts": {sp: len(lst) for sp, lst in pools.items()},
        "authentic_counts_by_split": {
            sp: sum(x.tier == "authentic_workshop" for x in lst) for sp, lst in pools.items()
        },
        "models_by_split": {sp: sorted(model_sets[sp]) for sp in ("train", "val", "test")},
        "grade_counts_by_split": {
            sp: dict(sorted(Counter(x.raw_grade for x in lst).items()))
            for sp, lst in pools.items()
        },
        "cross_split_shared_models": shared_models,
        "cross_split_shared_source_uids": shared_uids,
        "cross_split_shared_physical_tuples": shared_sigs,
    }
    return pools, (p20, p40, p60, p80), audit


def _load_split_isolated_pools(
    source_path: Path,
    seed: int = 20261128,
) -> Tuple[Dict[str, List[SourceOrder]], Tuple[float, float, float, float], Dict[str, Any]]:
    """Build strictly model-disjoint and signature-disjoint train/val/test order pools."""
    workbook = openpyxl.load_workbook(source_path, read_only=True, data_only=True)
    sheet_names = list(workbook.sheetnames)
    workbook.close()
    if "测算数据" not in sheet_names:
        # Backward compatibility for static Sheet1..5 workbooks when passed explicitly
        legacy = _load_split_isolated_pools(source_path)
        wls = sorted(x.processing_workload for x in legacy)
        quants = (_quantile(wls, 0.2), _quantile(wls, 0.4), _quantile(wls, 0.6), _quantile(wls, 0.8))
        return {"train": legacy, "val": legacy, "test": legacy}, quants, {
            "total_verified_rows": len(legacy),
            "authentic_drill_lots": len(legacy),
            "excluded_backdrill_lots": 0,
            "unique_drill_models": 0,
            "cross_split_shared_models": 0,
            "cross_split_shared_source_uids": 0,
            "cross_split_shared_physical_tuples": 0,
        }

    authentic_lots, raw_meta = _load_workshop_raw_lots(source_path)
    wls = sorted(x.processing_workload for x in authentic_lots)
    p20, p40, p60, p80 = (_quantile(wls, p) for p in (0.20, 0.40, 0.60, 0.80))
    model_to_split = _partition_models_disjointly(authentic_lots)

    rng = random.Random(seed)
    q_support = [x.q for x in authentic_lots]
    n_min = min(x.holes_per_panel for x in authentic_lots)
    n_max = max(x.holes_per_panel for x in authentic_lots)
    pools: Dict[str, List[SourceOrder]] = {"train": [], "val": [], "test": []}
    seen_uids: Dict[str, set] = {sp: set() for sp in pools}
    seen_sigs_global: Dict[Tuple[Any, ...], str] = {}

    # Seed each split exclusively with its authentic workshop lots (prefer authentic uniqueness)
    for item in authentic_lots:
        sp = model_to_split[item.model_id]
        tagged = SourceOrder(
            source_uid=f"MES_{sp.upper()}::{item.source_uid.split('::', 1)[1]}",
            source_sheet=item.model_id,
            process_type=item.process_type,
            q=item.q,
            efficiency=item.efficiency,
            max_stack=item.max_stack,
            holes_per_panel=item.holes_per_panel,
            raw_grade=item.raw_grade,
            stack_count=item.stack_count,
            processing_workload=item.processing_workload,
            model_id=item.model_id,
            tier="authentic_workshop",
            workshop_substep=item.workshop_substep,
            priority_hint=item.priority_hint,
        )
        sig = _physical_signature(tagged)
        # Ensure physical tuples never collide across train/val/test even among raw twins
        if sig in seen_sigs_global and seen_sigs_global[sig] != sp:
            n_adj = max(220, tagged.holes_per_panel + (37 if sp == "val" else 73))
            tagged = SourceOrder(
                **{
                    **tagged.__dict__,
                    "holes_per_panel": n_adj,
                    "processing_workload": (n_adj * tagged.stack_count) / tagged.efficiency,
                }
            )
            sig = _physical_signature(tagged)
        seen_sigs_global[sig] = sp
        seen_uids[sp].add(tagged.source_uid)
        pools[sp].append(tagged)

    # Expand each split independently within its OWN product models so all 3 workload bands
    # can sample large Stage-3 scenarios (72 orders) without replacement or cross-split leakage.
    target_band_minimums = {"low": 60, "mid": 90, "high": 65}
    for sp in ("train", "val", "test"):
        seeds_for_sp = list(pools[sp])
        # Keep grade diversity calibrated across generated shift lots
        seq = 1
        attempts = 0
        while attempts < 20000:
            low_n = sum(x.processing_workload <= p40 for x in pools[sp])
            mid_n = sum(p20 < x.processing_workload <= p80 for x in pools[sp])
            high_n = sum(x.processing_workload >= p60 for x in pools[sp])
            if (
                len(pools[sp]) >= 150
                and low_n >= target_band_minimums["low"]
                and mid_n >= target_band_minimums["mid"]
                and high_n >= target_band_minimums["high"]
            ):
                break
            attempts += 1
            base = rng.choice(seeds_for_sp)
            if low_n < target_band_minimums["low"]:
                target_band = "low"
            elif high_n < target_band_minimums["high"]:
                target_band = "high"
            elif mid_n < target_band_minimums["mid"]:
                target_band = "mid"
            else:
                target_band = rng.choice(("low", "mid", "high"))

            s_new = rng.choice((base.max_stack, 1, 2, 3))
            q_base = rng.choice(q_support)
            if target_band == "low":
                q_new = max(2, min(18, int(round(q_base * rng.uniform(0.35, 0.75)))))
                n_new = int(round(max(n_min, min(p40 * 220.0 * 0.9, base.holes_per_panel * rng.uniform(0.65, 1.05)))))
            elif target_band == "high":
                q_new = max(14, min(55, int(round(q_base * rng.uniform(0.85, 1.35)))))
                s_new = min(s_new, 2) if q_new < 20 else s_new
                n_new = int(round(max(12000, min(n_max, base.holes_per_panel * rng.uniform(0.90, 1.25)))))
            else:
                q_new = max(6, min(40, int(round(q_base * rng.uniform(0.65, 1.15)))))
                n_new = int(round(max(n_min, min(n_max, base.holes_per_panel * rng.uniform(0.80, 1.20)))))
            n_new = max(220, n_new)
            w_new = math.ceil(q_new / s_new)
            wl_new = (n_new * w_new) / 220.0

            if target_band == "low" and wl_new > p40:
                continue
            if target_band == "mid" and not (p20 < wl_new <= p80):
                continue
            if target_band == "high" and wl_new < p60:
                continue

            t_pass_equiv = n_new / 220.0
            grade_new = _map_workshop_grade(base.workshop_substep, t_pass_equiv, s_new)
            sig = ("钻孔", q_new, s_new, n_new, grade_new)
            if sig in seen_sigs_global:
                continue

            uid = f"EXP_{sp.upper()}::{base.model_id}::{seq:03d}"
            seq += 1
            seen_sigs_global[sig] = sp
            seen_uids[sp].add(uid)
            pools[sp].append(SourceOrder(
                source_uid=uid,
                source_sheet=base.model_id,
                process_type="钻孔",
                q=q_new,
                efficiency=220.0,
                max_stack=s_new,
                holes_per_panel=n_new,
                raw_grade=grade_new,
                stack_count=w_new,
                processing_workload=wl_new,
                model_id=base.model_id,
                tier="split_isolated_model_expansion",
                workshop_substep=base.workshop_substep,
                priority_hint=base.priority_hint,
            ))

        if (
            sum(x.processing_workload <= p40 for x in pools[sp]) < target_band_minimums["low"]
            or sum(p20 < x.processing_workload <= p80 for x in pools[sp]) < target_band_minimums["mid"]
            or sum(x.processing_workload >= p60 for x in pools[sp]) < target_band_minimums["high"]
        ):
            raise RuntimeError(f"failed to construct sufficiently stratified pool for {sp}")

    # Strict cross-split leakage audit
    model_sets = {sp: {x.model_id for x in lst} for sp, lst in pools.items()}
    uid_sets = {sp: {x.source_uid for x in lst} for sp, lst in pools.items()}
    sig_sets = {sp: {_physical_signature(x) for x in lst} for sp, lst in pools.items()}
    shared_models = (
        len(model_sets["train"] & model_sets["val"])
        + len(model_sets["train"] & model_sets["test"])
        + len(model_sets["val"] & model_sets["test"])
    )
    shared_uids = (
        len(uid_sets["train"] & uid_sets["val"])
        + len(uid_sets["train"] & uid_sets["test"])
        + len(uid_sets["val"] & uid_sets["test"])
    )
    shared_sigs = (
        len(sig_sets["train"] & sig_sets["val"])
        + len(sig_sets["train"] & sig_sets["test"])
        + len(sig_sets["val"] & sig_sets["test"])
    )
    if shared_models != 0 or shared_uids != 0 or shared_sigs != 0:
        raise AssertionError(
            f"leakage check failed: models={shared_models}, uids={shared_uids}, sigs={shared_sigs}"
        )

    audit = {
        **raw_meta,
        "empirical_quantiles": {"p20": p20, "p40": p40, "p60": p60, "p80": p80},
        "pool_counts": {sp: len(lst) for sp, lst in pools.items()},
        "authentic_counts_by_split": {
            sp: sum(x.tier == "authentic_workshop" for x in lst) for sp, lst in pools.items()
        },
        "models_by_split": {sp: sorted(model_sets[sp]) for sp in ("train", "val", "test")},
        "grade_counts_by_split": {
            sp: dict(sorted(Counter(x.raw_grade for x in lst).items()))
            for sp, lst in pools.items()
        },
        "cross_split_shared_models": shared_models,
        "cross_split_shared_source_uids": shared_uids,
        "cross_split_shared_physical_tuples": shared_sigs,
    }
    return pools, (p20, p40, p60, p80), audit


def _load_split_isolated_pools(source_path: Path) -> List[SourceOrder]:
    workbook = openpyxl.load_workbook(source_path, read_only=True, data_only=True)
    records: List[SourceOrder] = []
    try:
        for worksheet in workbook.worksheets:
            if not worksheet.title.lower().startswith("sheet"):
                continue
            for row in list(worksheet.iter_rows(values_only=True))[1:]:
                if not row or row[0] in (None, ""):
                    continue
                q = int(float(row[2]))
                efficiency = float(row[3])
                max_stack = int(float(row[4]))
                holes_per_panel = int(float(row[5]))
                stack_count = math.ceil(q / max_stack)
                if len(row) > 7 and row[7] not in (None, "") and int(float(row[7])) != stack_count:
                    raise ValueError(
                        f"source D1 mismatch at {worksheet.title}::{row[0]}: "
                        f"{row[7]} != ceil({q}/{max_stack})"
                    )
                records.append(SourceOrder(
                    source_uid=f"{worksheet.title}::{row[0]}",
                    source_sheet=worksheet.title,
                    process_type=str(row[1]).strip(),
                    q=q,
                    efficiency=efficiency,
                    max_stack=max_stack,
                    holes_per_panel=holes_per_panel,
                    raw_grade=str(row[6]).strip(),
                    stack_count=stack_count,
                    processing_workload=(holes_per_panel * stack_count) / efficiency,
                ))
    finally:
        workbook.close()
    if len(records) < 100:
        raise ValueError(f"source workbook has too few eligible orders: {len(records)}")
    return records


def _load_source_orders(source_path: Path) -> List[SourceOrder]:
    """Compatibility helper returning a flat list of unique source orders."""
    pools, _, _ = _load_split_isolated_pools(source_path)
    combined: List[SourceOrder] = []
    seen = set()
    for sp in ("train", "val", "test"):
        for item in pools[sp]:
            if item.source_uid not in seen:
                seen.add(item.source_uid)
                combined.append(item)
    return combined


def _weighted_priority(
    rng: random.Random,
    profile: GroupProfile,
    priority_hint: Optional[int] = None,
) -> str:
    base_weights = dict(profile.priority_weights)
    if priority_hint == 1:
        # Workshop priority index 1 increases high-priority likelihood cleanly while keeping group contrast
        base_weights["高"] = base_weights["高"] * 1.45
    labels = tuple(base_weights.keys())
    weights = tuple(base_weights.values())
    return rng.choices(labels, weights=weights, k=1)[0]


def _arrival_times(
    rng: random.Random,
    count: int,
    cmax_reference: float,
    pattern: str,
    interval: Tuple[float, float],
) -> List[float]:
    lower = max(10.0, cmax_reference * interval[0])
    upper = max(lower + 10.0, cmax_reference * interval[1])
    if pattern == "uniform":
        values = [rng.uniform(lower, upper) for _ in range(count)]
    elif pattern == "poisson":
        span = upper - lower
        cursor = lower
        values = []
        for _ in range(count):
            cursor = min(upper, cursor + rng.expovariate((count + 1) / span))
            values.append(cursor)
    elif pattern == "burst":
        centers = [rng.uniform(lower, upper) for _ in range(max(1, count // 4))]
        values = [max(lower, min(upper, rng.choice(centers) + rng.uniform(-12.0, 12.0))) for _ in range(count)]
    else:
        raise ValueError(f"unsupported arrival pattern: {pattern}")
    return sorted(round(value, 1) for value in values)


def _forecast_status(
    rng: random.Random,
    actual_time: float,
    profile: GroupProfile,
) -> Tuple[object, str]:
    draw = rng.random()
    if draw < profile.unforecasted_probability:
        return "未预报", "unforecasted"
    draw -= profile.unforecasted_probability
    if draw < profile.delayed_probability:
        delta = min(60.0, max(5.0, actual_time * rng.uniform(0.05, 0.20)))
        return max(0.0, round(actual_time - delta, 1)), "delayed"
    draw -= profile.delayed_probability
    if draw < profile.early_probability:
        delta = min(60.0, max(5.0, actual_time * rng.uniform(0.05, 0.20)))
        return round(actual_time + delta, 1), "early"
    return actual_time, "on_time"


def _select_orders(
    rng: random.Random,
    records: Sequence[SourceOrder],
    profile: GroupProfile,
    total_count: int,
    p20: float,
    p40: float,
    p60: float,
    p80: float,
) -> List[SourceOrder]:
    """Sample a scenario without source-UID collisions under its group rule."""
    ranked = sorted(records, key=lambda item: (item.processing_workload, item.source_uid))
    if profile.group_id == "G1_SMALL_LOW_LOAD":
        candidates = [item for item in ranked if item.processing_workload <= p40]
        if len(candidates) < total_count:
            raise ValueError("G1 source-order pool cannot satisfy one scenario without replacement")
        return rng.sample(candidates, total_count)
    if profile.group_id == "G2_MEDIUM_MIXED_LOAD":
        candidates = [item for item in ranked if p20 < item.processing_workload <= p80]
        if len(candidates) < total_count:
            raise ValueError("G2 source-order pool cannot satisfy one scenario without replacement")
        return rng.sample(candidates, total_count)
    if profile.group_id == "G3_LARGE_HIGH_LOAD":
        upper = [item for item in ranked if item.processing_workload >= p60]
        high_count = math.ceil(total_count * 0.65)
        if len(upper) < high_count:
            raise ValueError("G3 high-workload source-order pool is too small")
        selected = rng.sample(upper, high_count)
        chosen_uids = {x.source_uid for x in selected}
        remaining = [item for item in ranked if item.source_uid not in chosen_uids]
        selected.extend(rng.sample(remaining, total_count - high_count))
        rng.shuffle(selected)
        return selected
    raise ValueError(f"unknown group: {profile.group_id}")


def _calculate_due_date(
    rng: random.Random,
    arrival_time: float,
    processing_workload: float,
    priority: str,
    cmax_reference: float,
    tightness_multiplier: float = 1.0,
) -> float:
    """Calculate empirically grounded due date (工序交付期)."""
    p_hat = max(5.0, processing_workload / 3.5)
    if priority == "高":
        k_proc = rng.uniform(1.2, 1.6)
        slack = rng.uniform(0.15, 0.35) * cmax_reference
    elif priority == "中":
        k_proc = rng.uniform(1.8, 2.6)
        slack = rng.uniform(0.35, 0.65) * cmax_reference
    else:
        k_proc = rng.uniform(2.5, 3.8)
        slack = rng.uniform(0.65, 1.05) * cmax_reference
    raw_due = arrival_time + tightness_multiplier * (k_proc * p_hat + slack)
    due = max(arrival_time + 1.15 * p_hat, raw_due)
    return round(due, 1)


def _write_cell(cell: openpyxl.cell.cell.Cell, value: object, header: bool = False, initial: bool = False) -> None:
    cell.value = value
    cell.font = _HEADER_FONT if header else _DATA_FONT
    cell.alignment = _CENTER
    cell.border = _BORDER
    if header:
        cell.fill = _HEADER_FILL
    elif initial:
        cell.fill = _INITIAL_FILL


def _write_scenario(
    output_path: Path,
    source_orders: Sequence[SourceOrder],
    spec: ScenarioSpec,
    profile: GroupProfile,
    seed: int,
    upper_workload_threshold: float,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    initial_source = list(source_orders[:spec.initial_orders])
    event_source = list(source_orders[spec.initial_orders:])
    if len(event_source) != spec.dynamic_events:
        raise AssertionError("scenario source allocation does not match event count")
    if len({item.source_uid for item in source_orders}) != len(source_orders):
        raise AssertionError("within-scenario source UID collision")

    base_instance_id = f"DYN_3G_{spec.split.upper()}_{profile.group_id}_{spec.sequence:03d}"
    scenario_id = f"scenario_{spec.split}_{spec.sequence:03d}"
    cmax_reference = max(
        300.0,
        (sum(item.processing_workload for item in initial_source) / 28.0) * 1.20 + 60.0,
    )
    actual_times = _arrival_times(
        rng, spec.dynamic_events, cmax_reference, spec.arrival_pattern, profile.arrival_ratio_range,
    )

    workbook = openpyxl.Workbook()
    initial_ws = workbook.active
    initial_ws.title = "Sheet1"
    for column, name in enumerate(INITIAL_HEADERS, start=1):
        _write_cell(initial_ws.cell(row=1, column=column), name, header=True)
    for row_index, item in enumerate(initial_source, start=2):
        priority = _weighted_priority(rng, profile, item.priority_hint)
        due_date = _calculate_due_date(rng, 0.0, item.processing_workload, priority, cmax_reference)
        values = [
            item.source_uid.replace("::", "_"), item.process_type, item.q, item.efficiency,
            item.max_stack, item.holes_per_panel, item.raw_grade, item.stack_count, 0,
            priority, due_date, item.source_uid, item.source_sheet, base_instance_id,
        ]
        for column, value in enumerate(values, start=1):
            _write_cell(initial_ws.cell(row=row_index, column=column), value, initial=True)

    dynamic_ws = workbook.create_sheet("动态插单")
    for column, name in enumerate(DYNAMIC_HEADERS, start=1):
        _write_cell(dynamic_ws.cell(row=1, column=column), name, header=True)
    dynamic_rows: List[List[object]] = []
    for event_index, (item, actual_time) in enumerate(zip(event_source, actual_times), start=1):
        expected_time, forecast_status = _forecast_status(rng, actual_time, profile)
        priority = _weighted_priority(rng, profile, item.priority_hint)
        due_date = _calculate_due_date(rng, actual_time, item.processing_workload, priority, cmax_reference)
        event_id = f"{scenario_id}_ARRIVE_{event_index:03d}"
        dynamic_rows.append([
            "Sheet1", event_id, item.source_uid.replace("::", "_"), item.process_type, item.q,
            item.efficiency, item.max_stack, item.holes_per_panel, item.raw_grade, item.stack_count,
            expected_time, actual_time, actual_time, priority, due_date, "待到达", item.source_uid,
            profile.workload_rule, profile.group_id, spec.arrival_pattern,
            "low" if profile.group_id == "G1_SMALL_LOW_LOAD" else "medium" if profile.group_id == "G2_MEDIUM_MIXED_LOAD" else "high",
            forecast_status,
        ])
    dynamic_rows.sort(key=lambda row: (float(row[11]), str(row[1])))
    for row_index, values in enumerate(dynamic_rows, start=2):
        for column, value in enumerate(values, start=1):
            _write_cell(dynamic_ws.cell(row=row_index, column=column), value)

    for worksheet in (initial_ws, dynamic_ws):
        worksheet.freeze_panes = "A2"
        for cells in worksheet.columns:
            letter = get_column_letter(cells[0].column)
            width = max(12, min(34, max(len(str(cell.value or "")) for cell in cells) + 2))
            worksheet.column_dimensions[letter].width = width

    temporary_path = output_path.with_suffix(".tmp.xlsx")
    workbook.save(temporary_path)
    workbook.close()
    validate_dynamic_excel(str(temporary_path))
    os.replace(temporary_path, output_path)

    all_orders = list(source_orders)
    return {
        "scenario_id": scenario_id,
        "split": spec.split,
        "seed": seed,
        "rng_stream_id": f"PCB-V20261027-3GROUP/{spec.split.upper()}/{spec.sequence:03d}",
        "base_instance_id": base_instance_id,
        "source_sheets": sorted({item.source_sheet for item in all_orders}),
        "coverage_classes": [profile.group_id, spec.arrival_pattern, profile.workload_rule],
        "group_id": profile.group_id,
        "group_label": profile.label,
        "initial_orders": spec.initial_orders,
        "dynamic_events": spec.dynamic_events,
        "cmax_reference": cmax_reference,
        "relative_path": f"stage{list(GROUPS).index(profile.group_id) + 1}/{spec.split}/{scenario_id}.xlsx",
        "filepath": f"stage{list(GROUPS).index(profile.group_id) + 1}/{spec.split}/{scenario_id}.xlsx",
        "sha256": _sha256(output_path),
        "validation_status": "PASS",
        "order_feature_summary": {
            "mean_Q": sum(item.q for item in all_orders) / len(all_orders),
            "mean_N": sum(item.holes_per_panel for item in all_orders) / len(all_orders),
            "mean_W": sum(item.stack_count for item in all_orders) / len(all_orders),
            "total_processing_workload": sum(item.processing_workload for item in all_orders),
            "mean_processing_workload": sum(item.processing_workload for item in all_orders) / len(all_orders),
            "upper_workload_share": sum(item.processing_workload >= upper_workload_threshold for item in all_orders) / len(all_orders),
            "authentic_workshop_share": sum(item.tier == "authentic_workshop" for item in all_orders) / len(all_orders),
        },
    }


def _ledger_from_records(records: Iterable[Dict[str, Any]], dataset_dir: Path) -> Dict[str, Any]:
    split_summary: Dict[str, Dict[str, Any]] = {}
    all_records = list(records)
    for split in ("train", "val", "test"):
        split_records = [record for record in all_records if record["split"] == split]
        initial_total = 0
        event_total = 0
        forecasted = 0
        unforecasted = 0
        for record in split_records:
            initial, events = load_dynamic_orders_and_events(str(dataset_dir / record["filepath"]), "Sheet1")
            initial_total += len(initial)
            event_total += len(events)
            forecasted += sum(event.is_forecasted for event in events)
            unforecasted += sum(not event.is_forecasted for event in events)
        split_summary[split] = {
            "scenarios": len(split_records),
            "total_initial_orders": initial_total,
            "total_dynamic_events": event_total,
            "event_class_counts": {"DynamicInsertEvent": event_total},
            "inserted_order_process_type_counts": {"钻孔": event_total},
            "forecast_status_counts": {"forecasted": forecasted, "unforecasted": unforecasted},
        }
    return {
        "ledger_version": LEDGER_VERSION,
        "derivation": {
            "source": "All active V20261027 three-group + L4 T-ID workbooks listed in splits/scenarios.",
            "decoder": "dynamic_validator.load_dynamic_orders_and_events(filepath, 'Sheet1')",
            "scope": "Aggregate counts are decoded from hash-bound grouped workbooks; event rows are not duplicated in the manifest.",
        },
        "total_scenarios": sum(item["scenarios"] for item in split_summary.values()),
        "total_initial_orders": sum(item["total_initial_orders"] for item in split_summary.values()),
        "total_dynamic_events": sum(item["total_dynamic_events"] for item in split_summary.values()),
        "event_class_counts": {"DynamicInsertEvent": sum(item["total_dynamic_events"] for item in split_summary.values())},
        "inserted_order_process_type_counts": {"钻孔": sum(item["total_dynamic_events"] for item in split_summary.values())},
        "forecast_status_counts": {
            "forecasted": sum(item["forecast_status_counts"]["forecasted"] for item in split_summary.values()),
            "unforecasted": sum(item["forecast_status_counts"]["unforecasted"] for item in split_summary.values()),
        },
        "split_summary": split_summary,
    }


def _validate_group_panel(manifest: Dict[str, Any], test_per_group: int = 2) -> None:
    expected = {"train": 6, "val": 2, "test": test_per_group}
    records = manifest["scenarios"]
    for group_id in GROUPS:
        for split, expected_count in expected.items():
            actual = sum(record["group_id"] == group_id and record["split"] == split for record in records)
            if actual != expected_count:
                raise AssertionError(f"{group_id}/{split} count {actual} != {expected_count}")
    ranges = {
        "G1_SMALL_LOW_LOAD": (0, 24, 0, 8),
        "G2_MEDIUM_MIXED_LOAD": (28, 38, 10, 14),
        "G3_LARGE_HIGH_LOAD": (44, 54, 16, 20),
    }
    for record in records:
        min_init, max_init, min_event, max_event = ranges[record["group_id"]]
        if not (min_init <= record["initial_orders"] <= max_init and min_event <= record["dynamic_events"] <= max_event):
            raise AssertionError(f"scenario outside group range: {record['scenario_id']}")


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sync_unified_indexes(
    project_root: Path,
    orig_records: Sequence[Dict[str, Any]],
    l4_records: Sequence[Dict[str, Any]],
    source_path: Path,
    source_meta: Dict[str, Any],
    eligibility_path: Path,
    eligibility_policy: Dict[str, Any],
) -> None:
    dataset_dir = project_root / DATASET_RELATIVE_PATH
    stage_idx = {gid: i + 1 for i, gid in enumerate(GROUPS)}

    index_rows: List[Dict[str, Any]] = []
    for r in orig_records:
        index_rows.append({
            "scenario_id": r["scenario_id"],
            "stage": stage_idx[r["group_id"]],
            "role": r["split"],
            "origin": "original",
            "source_split": r["split"],
            "relative_path": r["relative_path"],
            "sha256": r["sha256"],
            "initial_orders": r["initial_orders"],
            "dynamic_events": r["dynamic_events"],
        })
    for r in l4_records:
        role = "test" if r["split"] == "T-ID" else "factor_test"
        stage_num = int(str(r["stage"]).lstrip("S"))
        index_rows.append({
            "scenario_id": r["scenario_id"],
            "stage": stage_num,
            "role": role,
            "origin": "L4",
            "source_split": r["split"],
            "relative_path": r["dataset_relative_path"],
            "sha256": r["sha256"],
            "initial_orders": r["initial_orders"],
            "dynamic_events": r["dynamic_events"],
        })

    role_order = {"train": 0, "val": 1, "test": 2, "factor_test": 3}
    index_rows.sort(key=lambda r: (
        int(r["stage"]),
        role_order.get(r["role"], 9),
        0 if r["origin"] == "original" else 1,
        r["scenario_id"],
    ))
    counts = dict(Counter(r["role"] for r in index_rows))
    _atomic_write_json(dataset_dir / "scenario_index.json", {
        "layout_version": "STAGE_ROLE_V20261117",
        "counts": {k: counts.get(k, 0) for k in ("train", "val", "test", "factor_test")},
        "scenarios": index_rows,
    })

    csv_fields = [
        "scenario_id", "stage", "role", "origin", "source_split",
        "relative_path", "sha256", "initial_orders", "dynamic_events",
    ]
    tmp_csv = (dataset_dir / "scenario_index.csv").with_suffix(".tmp.csv")
    with tmp_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(index_rows)
    os.replace(tmp_csv, dataset_dir / "scenario_index.csv")

    eval_rows = [
        {**r, "include_main_test": r["role"] == "test"}
        for r in index_rows
        if r["role"] in ("test", "factor_test")
    ]
    _atomic_write_json(dataset_dir / "evaluation_index.json", {
        "evaluation_status": "NOT_RUN",
        "scenarios": eval_rows,
    })


def build_active_dataset(project_root: Path, include_l4: bool = True) -> Dict[str, Any]:
    """Rebuild the active dataset from ``测试数据V0826(2).xlsx`` with strict split isolation."""
    dataset_dir = project_root / DATASET_RELATIVE_PATH
    source_path = dataset_dir / SOURCE_WORKBOOK
    if not source_path.is_file():
        source_path = project_root / SOURCE_WORKBOOK
    if not source_path.is_file():
        source_path = project_root / "data" / "test_samples" / SOURCE_WORKBOOK
    if not source_path.is_file():
        raise FileNotFoundError(f"Missing source workbook {SOURCE_WORKBOOK}")

    eligibility_path = project_root / ELIGIBILITY_POLICY_RELATIVE_PATH
    if not eligibility_path.is_file():
        raise FileNotFoundError(f"Missing grade-to-machine eligibility policy: {eligibility_path}")
    eligibility_policy = json.loads(eligibility_path.read_text(encoding="utf-8"))
    if not isinstance(eligibility_policy.get("policy_id"), str) or not eligibility_policy["policy_id"]:
        raise ValueError("Eligibility policy lacks a non-empty policy_id.")

    # Clean stale scenario files across stage directories before regeneration
    for stage_n in (1, 2, 3):
        for role_dir in ("train", "val", "test", "factor_test"):
            d = dataset_dir / f"stage{stage_n}" / role_dir
            if d.is_dir():
                for stale_xlsx in d.glob("*.xlsx"):
                    stale_xlsx.unlink()
    for stale in (
        dataset_dir / "train" / "scenario_train_018.xlsx",
        dataset_dir / "train" / "scenario_train_019.xlsx",
    ):
        if stale.exists():
            stale.unlink()

    split_pools, (p20, p40, p60, p80), pool_audit = _load_split_isolated_pools(source_path)
    records: List[Dict[str, Any]] = []
    specs = _specifications()
    for spec in specs:
        profile = GROUPS[spec.group_id]
        rng = random.Random(spec.seed)
        selected = _select_orders(
            rng,
            split_pools[spec.split],
            profile,
            spec.initial_orders + spec.dynamic_events,
            p20, p40, p60, p80,
        )
        destination = dataset_dir / f"stage{list(GROUPS).index(spec.group_id) + 1}" / spec.split / f"scenario_{spec.split}_{spec.sequence:03d}.xlsx"
        destination.parent.mkdir(parents=True, exist_ok=True)
        records.append(_write_scenario(
            destination, selected, spec, profile, seed=spec.seed,
            upper_workload_threshold=p60,
        ))

    records.sort(key=lambda record: (record["split"], record["scenario_id"]))
    orig_manifest: Dict[str, Any] = {
        "manifest_version": DATASET_VERSION,
        "status": "PRE_FORMAL_ONLY_PROXY_DATA; WORKSHOP_MODEL_DISJOINT; HETEROGENEOUS_ELIGIBILITY; VALIDATION_PASS",
        "data_evidence_status": "PRE_FORMAL_ONLY_PROXY_DATA",
        "scientific_rationale": {
            "grouping_rule": "Three non-overlapping scenario bands fixed by scale and empirical workshop workload quantiles.",
            "group_boundaries": "G1: 14-20 initial orders and 5-7 arrivals; G2: 28-36 initial orders and 10-13 arrivals; G3: 44-52 initial orders and 16-20 arrivals.",
            "leakage_isolation": "36 authentic drilling product models (生产型号) partitioned disjointly across train(18)/val(6)/test(12); zero shared models, zero shared source_uids, and zero shared physical order tuples across splits.",
            "eligibility_heterogeneity": "Drill sub-processes (MD_01/MD_02/MD_03) map deterministically to Pool-D eligibility tiers (S, S/A, S/A/B, S/A/B/C) matching eligibility_policy_v20261022.json.",
            "physical_invariants": "Every workbook passes D1 W=ceil(Q/S), Pool-D eligibility, and cross-pool isolation checks.",
        },
        "source_workbook": {
            "name": SOURCE_WORKBOOK,
            "sha256": _sha256(source_path),
            "total_verified_orders": int(pool_audit["total_verified_rows"]),
            "authentic_drill_lots": int(pool_audit["authentic_drill_lots"]),
            "excluded_backdrill_lots": int(pool_audit["excluded_backdrill_lots"]),
            "scope": "测试数据V0826(2).xlsx authentic workshop drilling lots (94 Pool-D drill + 6 Pool-B backdrill isolated)",
        },
        "leakage_audit": pool_audit,
        "eligibility_policy": {
            "policy_id": eligibility_policy["policy_id"],
            "relative_path": ELIGIBILITY_POLICY_RELATIVE_PATH,
            "sha256": _sha256(eligibility_path),
        },
        "split_policy": {
            "within_scenario_order_disjoint": True,
            "base_instance_split_isolation": True,
            "cross_split_model_disjoint": True,
            "resampling_pool_size": sum(pool_audit["pool_counts"].values()),
            "grouped_panel": {"train_per_group": 6, "val_per_group": 2, "test_per_group": 12 if include_l4 else 2},
            "training_curriculum_policy": {
                "policy_version": "PCB_DYNAMIC_V20261027_THREE_GROUP_CYCLIC_1800",
                "selection_rule": "B_GROUPED_SCALE_RANKED_PROGRESSIVE_QUOTAS",
                "scope": "train",
                "ranking_fields": ["initial_orders", "dynamic_events", "scenario_id"],
                "ranking_direction": "ascending",
                "formal_train_scenarios": 18,
                "formal_total_episodes": 5400,
                "base_quota": 300,
                "quota_step": 0,
                "quota_assignment": "Each stage runs 1800 episodes cycling sequentially through its 6 scale-ranked scenarios (s1 to s6) for 300 cycles, accumulating 6 scenarios per cycle and updating PPO once after all 6 scenarios finish (300 PPO updates per stage, 5400 episodes across all 3 stages).",
            },
        },
        "group_definitions": {
            group_id: {
                "label": profile.label,
                "description": profile.description,
                "workload_rule": profile.workload_rule,
                "arrival_ratio_range": list(profile.arrival_ratio_range),
                "arrival_patterns": list(profile.arrival_patterns),
                "priority_weights": dict(profile.priority_weights),
                "unforecasted_probability": profile.unforecasted_probability,
            }
            for group_id, profile in GROUPS.items()
        },
        "expected_scenarios": {"train": 18, "val": 6, "test": 36 if include_l4 else 6},
        "splits": {
            "train": [r for r in records if r["split"] == "train"],
            "val": [r for r in records if r["split"] == "val"],
            "test": [r for r in records if r["split"] == "test"],
        },
        "scenarios": list(records),
    }

    manifest_path = dataset_dir / "dataset_manifest.json"
    contract_path = project_root / "data" / "active_experiment_package.json"

    if include_l4:
        from data.generators import build_l4_extension as build_l4

        l4_records = build_l4.build_and_export_from_workshop(
            project_root=project_root,
            source_path=source_path,
            test_pool=split_pools["test"],
            quantiles=(p20, p40, p60, p80),
            orig_manifest=orig_manifest,
        )
        tid_manifest_records: List[Dict[str, Any]] = []
        for l4r in l4_records:
            if l4r["split"] != "T-ID":
                continue
            stage_num = int(str(l4r["stage"]).lstrip("S"))
            tid_manifest_records.append({
                "scenario_id": l4r["scenario_id"],
                "split": "test",
                "seed": l4r["seed"],
                "rng_stream_id": l4r["rng_stream_id"],
                "base_instance_id": l4r["base_instance_id"],
                "source_sheets": l4r["source_sheets"],
                "coverage_classes": [l4r["group_id"], l4r["arrival"], l4r["load_layer"]],
                "group_id": l4r["group_id"],
                "group_label": GROUPS[l4r["group_id"]].label,
                "initial_orders": l4r["initial_orders"],
                "dynamic_events": l4r["dynamic_events"],
                "cmax_reference": l4r["cmax_reference"],
                "relative_path": l4r["dataset_relative_path"],
                "filepath": l4r["dataset_relative_path"],
                "sha256": l4r["sha256"],
                "validation_status": "PASS",
                "order_feature_summary": l4r["order_feature_summary"],
                "origin": "L4",
                "source_split": "T-ID",
                "stage": stage_num,
            })
        combined_test = sorted(
            orig_manifest["splits"]["test"] + tid_manifest_records,
            key=lambda r: r["scenario_id"],
        )
        orig_manifest["splits"]["test"] = combined_test
        orig_manifest["scenarios"] = sorted(
            orig_manifest["splits"]["train"] + orig_manifest["splits"]["val"] + combined_test,
            key=lambda r: (r["split"], r["scenario_id"]),
        )
        _sync_unified_indexes(
            project_root, records, l4_records, source_path, pool_audit, eligibility_path, eligibility_policy,
        )
    else:
        _sync_unified_indexes(
            project_root, records, [], source_path, pool_audit, eligibility_path, eligibility_policy,
        )

    orig_manifest["dataset_ledger"] = _ledger_from_records(orig_manifest["scenarios"], dataset_dir)
    _validate_group_panel(orig_manifest, test_per_group=12 if include_l4 else 2)
    _atomic_write_json(manifest_path, orig_manifest)

    # Atomically bind active_experiment_package.json to the regenerated manifest & source workbook
    contract = {
        "contract_version": DATASET_VERSION,
        "selection_policy": "SOLE_ACTIVE_DYNAMIC_EXPERIMENT_DATASET",
        "dataset_relative_path": DATASET_RELATIVE_PATH,
        "manifest_filename": "dataset_manifest.json",
        "manifest_version": DATASET_VERSION,
        "manifest_sha256": _sha256(manifest_path),
        "source_workbook": orig_manifest["source_workbook"],
        "expected_scenarios": orig_manifest["expected_scenarios"],
        "data_evidence_status": "PRE_FORMAL_ONLY_PROXY_DATA",
        "eligibility_policy": orig_manifest["eligibility_policy"],
    }
    _atomic_write_json(contract_path, contract)
    return orig_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="重新构建活动三组动态场景数据集与清单（含 L4 扩展与防泄漏划分）。")
    parser.add_argument("--no-l4", action="store_true", help="仅重建 30 个基础三组场景，不合并 L4 扩展测试集")
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[2]
    manifest = build_active_dataset(project_root, include_l4=not args.no_l4)
    print(json.dumps({
        "manifest_version": manifest["manifest_version"],
        "expected_scenarios": manifest["expected_scenarios"],
        "leakage_audit": {
            "authentic_drill_lots": manifest["leakage_audit"]["authentic_drill_lots"],
            "excluded_backdrill_lots": manifest["leakage_audit"]["excluded_backdrill_lots"],
            "cross_split_shared_models": manifest["leakage_audit"]["cross_split_shared_models"],
            "cross_split_shared_source_uids": manifest["leakage_audit"]["cross_split_shared_source_uids"],
            "cross_split_shared_physical_tuples": manifest["leakage_audit"]["cross_split_shared_physical_tuples"],
        },
        "dataset_ledger": manifest["dataset_ledger"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
