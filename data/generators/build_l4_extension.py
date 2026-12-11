"""Generate L4 T-ID & T-F cell payloads from held-out TEST workshop lots and validate."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import openpyxl
from openpyxl.utils import get_column_letter

PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parents[1]
_GEN_DIR = str(PROJECT / "data" / "generators")
if _GEN_DIR not in sys.path:
    sys.path.insert(0, _GEN_DIR)
import build_three_group_dynamic_dataset as g  # type: ignore


VERSION = "PCB_L4_TEST_EXTENSION_V20261117"
SEED_BASE = 202611170000


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def derived_seed(base: int, label: str) -> int:
    return int(digest([base, label])[:15], 16)


def physical_fingerprint(sheets: Sequence[Dict[str, Any]]) -> str:
    """Retain all physical attributes, priorities, due dates, arrivals, and grades."""
    initial = [row[:13] for row in sheets[0]["rows"][1:]]
    dynamic = [[*row[2:17]] for row in sheets[1]["rows"][1:]]
    return digest([initial, dynamic])


def _escalate_priority(priority: str) -> str:
    if priority == "普通":
        return "中"
    return "高"


def build_rows(
    selected: Sequence[g.SourceOrder],
    spec: g.ScenarioSpec,
    profile: g.GroupProfile,
    seed: int,
    sid: str,
    base_id: str,
    paired: bool,
) -> Tuple[List[Dict[str, Any]], float]:
    initial = list(selected[: spec.initial_orders])
    incoming = list(selected[spec.initial_orders :])
    reference = max(300.0, sum(x.processing_workload for x in initial) / 28.0 * 1.20 + 60.0)
    rng = random.Random(seed)
    lower = max(10.0, reference * profile.arrival_ratio_range[0])
    times = g._arrival_times(
        random.Random(derived_seed(seed, f"arrivals-{spec.arrival_pattern}")) if paired else rng,
        len(incoming),
        reference,
        spec.arrival_pattern,
        profile.arrival_ratio_range,
    )

    initial_rows: List[List[Any]] = [list(g.INITIAL_HEADERS)]
    dynamic_rows: List[List[Any]] = [list(g.DYNAMIC_HEADERS)]
    for i, item in enumerate(initial):
        prng = random.Random(derived_seed(seed, f"priority-initial-{i}")) if paired else rng
        priority = g._weighted_priority(prng, profile, item.priority_hint)
        drng = random.Random(derived_seed(seed, f"due-initial-{i}")) if paired else rng
        due = g._calculate_due_date(drng, 0.0, item.processing_workload, priority, reference)
        initial_rows.append([
            item.source_uid.replace("::", "_"), item.process_type, item.q, item.efficiency,
            item.max_stack, item.holes_per_panel, item.raw_grade, item.stack_count, 0,
            priority, due, item.source_uid, item.source_sheet, base_id,
        ])

    # For paired T-F experiments, pick unforecasted events via a nested rank permutation
    # so sets[u=0.10] < sets[u=0.20] < sets[u=0.35] strictly, and apply physical surprise-rush
    # dynamics (earlier arrival compression, escalated priority, tighter due allowance).
    unforecasted_flags: List[bool] = [False] * len(incoming)
    if paired:
        perm_rng = random.Random(derived_seed(seed, "unforecast-order"))
        order_idx = list(range(len(incoming)))
        perm_rng.shuffle(order_idx)
        n_unf = min(len(incoming), max(1, math.ceil(len(incoming) * profile.unforecasted_probability)))
        for pos in order_idx[:n_unf]:
            unforecasted_flags[pos] = True

    for i, (item, nom_actual) in enumerate(zip(incoming, times)):
        frng = random.Random(derived_seed(seed, f"forecast-{i}")) if paired else rng
        prng = random.Random(derived_seed(seed, f"priority-dynamic-{i}")) if paired else rng
        drng = random.Random(derived_seed(seed, f"due-dynamic-{i}")) if paired else rng

        priority = g._weighted_priority(prng, profile, item.priority_hint)
        actual = float(nom_actual)

        if paired:
            if unforecasted_flags[i]:
                expected: Any = "未预报"
                status = "unforecasted"
                priority = _escalate_priority(priority)
                # Surprise rush insertion pulls arrival earlier into active queue congestion
                actual = round(max(10.0, lower + 0.55 * max(0.0, nom_actual - lower)), 1)
                due = g._calculate_due_date(
                    drng, actual, item.processing_workload, priority, reference, tightness_multiplier=0.78
                )
            else:
                expected, status = g._forecast_status(
                    frng, actual, replace(profile, unforecasted_probability=0.0)
                )
                due = g._calculate_due_date(drng, actual, item.processing_workload, priority, reference)
        else:
            expected, status = g._forecast_status(frng, actual, profile)
            due = g._calculate_due_date(drng, actual, item.processing_workload, priority, reference)

        dynamic_rows.append([
            "Sheet1", f"{sid}_ARRIVE_{i + 1:03}", item.source_uid.replace("::", "_"),
            item.process_type, item.q, item.efficiency, item.max_stack, item.holes_per_panel,
            item.raw_grade, item.stack_count, expected, actual, actual, priority, due, "待到达",
            item.source_uid, profile.workload_rule, profile.group_id, spec.arrival_pattern,
            ["low", "medium", "high"][list(g.GROUPS).index(profile.group_id)], status,
        ])

    # Keep chronological event order after rush-arrival shifts
    body_sorted = sorted(dynamic_rows[1:], key=lambda row: (float(row[11]), str(row[1])))
    for seq_i, row in enumerate(body_sorted, start=1):
        row[1] = f"{sid}_ARRIVE_{seq_i:03}"
    dynamic_rows = [dynamic_rows[0], *body_sorted]
    return [{"name": "Sheet1", "rows": initial_rows}, {"name": "动态插单", "rows": dynamic_rows}], reference


def _write_l4_workbook(output_path: Path, sheets: Sequence[Dict[str, Any]]) -> None:
    workbook = openpyxl.Workbook()
    ws0 = workbook.active
    ws0.title = sheets[0]["name"]
    for r_idx, row in enumerate(sheets[0]["rows"], start=1):
        for c_idx, val in enumerate(row, start=1):
            g._write_cell(ws0.cell(row=r_idx, column=c_idx), val, header=(r_idx == 1), initial=(r_idx > 1))

    ws1 = workbook.create_sheet(sheets[1]["name"])
    for r_idx, row in enumerate(sheets[1]["rows"], start=1):
        for c_idx, val in enumerate(row, start=1):
            g._write_cell(ws1.cell(row=r_idx, column=c_idx), val, header=(r_idx == 1))

    for ws in (ws0, ws1):
        ws.freeze_panes = "A2"
        for cells in ws.columns:
            letter = get_column_letter(cells[0].column)
            width = max(12, min(34, max(len(str(c.value or "")) for c in cells) + 2))
            ws.column_dimensions[letter].width = width

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".tmp.xlsx")
    workbook.save(tmp)
    workbook.close()
    res = g.validate_dynamic_excel(str(tmp))
    if res.get("errors") or res.get("status") != "PASS":
        raise AssertionError(f"L4 workbook validation failed ({output_path}): {res}")
    os.replace(tmp, output_path)


def build_and_export_from_workshop(
    project_root: Path,
    source_path: Path,
    test_pool: Sequence[g.SourceOrder],
    quantiles: Tuple[float, float, float, float],
    orig_manifest: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Build and validate all 57 L4 scenarios strictly from the held-out TEST pool."""
    dataset_dir = project_root / g.DATASET_RELATIVE_PATH
    specs = g._specifications()
    p20, p40, p60, p80 = quantiles

    source_copy = PACKAGE / "source" / source_path.name
    source_copy.parent.mkdir(parents=True, exist_ok=True)
    if source_copy.resolve() != source_path.resolve():
        shutil.copy2(source_path, source_copy)

    test_lookup = {o.source_uid: o for o in test_pool}
    records: List[Dict[str, Any]] = []
    payloads: List[Dict[str, Any]] = []

    for stage, (gid, default_profile) in enumerate(g.GROUPS.items(), 1):
        templates = [s for s in specs if s.group_id == gid and s.split == "train"]
        template_indices = [0, 1, 2, 3, 4, 5, 0, 1, 4, 5] if stage != 2 else [0, 1, 2, 3, 4, 5, 0, 1, 2, 3]
        designs = []
        for i, index in enumerate(template_indices, 1):
            designs.append(("T-ID", i, templates[index], default_profile, SEED_BASE + stage * 1000 + i, None))
        for pi, pattern in enumerate(("uniform", "poisson", "burst")):
            for qi, probability in enumerate((0.10, 0.20, 0.35)):
                spec = replace(templates[3], arrival_pattern=pattern)
                profile = replace(default_profile, unforecasted_probability=probability)
                designs.append((
                    "T-F", pi * 3 + qi + 1, spec, profile, SEED_BASE + stage * 1000 + 100,
                    f"L4_S{stage}_FACTOR_BASE_001",
                ))

        for split, index, spec, profile, seed, matched_base in designs:
            paired = split == "T-F"
            sid = (
                f"l4_tid_s{stage}_{index:03}"
                if not paired
                else f"l4_tf_s{stage}_{spec.arrival_pattern}_u{round(profile.unforecasted_probability * 100):02}"
            )
            base_id = matched_base or f"L4_S{stage}_ID_BASE_{index:03}"
            selected = g._select_orders(
                random.Random(seed),
                test_pool,
                profile,
                spec.initial_orders + spec.dynamic_events,
                p20, p40, p60, p80,
            )
            sheets, reference = build_rows(selected, spec, profile, seed, sid, base_id, paired)
            role_dir = "test" if not paired else "factor_test"
            dataset_rel = f"stage{stage}/{role_dir}/{sid}.xlsx"
            out_path = dataset_dir / dataset_rel
            _write_l4_workbook(out_path, sheets)

            initial_loaded, events_loaded = g.load_dynamic_orders_and_events(str(out_path), "Sheet1")
            if len(initial_loaded) != spec.initial_orders or len(events_loaded) != spec.dynamic_events:
                raise AssertionError(f"cardinality mismatch for {sid}")
            n_unforecasted = sum(not e.is_forecasted for e in events_loaded)
            arrival_id = spec.arrival_pattern in default_profile.arrival_patterns
            probability_id = profile.unforecasted_probability == default_profile.unforecasted_probability

            record = {
                "scenario_id": sid,
                "stage": f"S{stage}",
                "split": split,
                "group_id": gid,
                "base_instance_id": base_id,
                "seed": seed,
                "rng_stream_id": f"{VERSION}/{base_id}",
                "initial_orders": spec.initial_orders,
                "dynamic_events": spec.dynamic_events,
                "arrival": spec.arrival_pattern,
                "unforecast_probability": profile.unforecasted_probability,
                "unforecast_count": n_unforecasted,
                "actual_unforecast_ratio": n_unforecasted / spec.dynamic_events,
                "load_layer": profile.workload_rule,
                "id_or_ood": "ID" if arrival_id and probability_id else "OOD",
                "ood_arrival": not arrival_id,
                "ood_probability": not probability_id,
                "relative_path": dataset_rel,
                "dataset_relative_path": dataset_rel,
                "sha256": g._sha256(out_path),
                "cmax_reference": reference,
                "source_sheets": sorted({o.source_sheet for o in selected}),
                "source_uids": [o.source_uid for o in selected],
                "total_processing_workload": sum(o.processing_workload for o in selected),
                "upper_workload_share": sum(o.processing_workload >= p60 for o in selected) / len(selected),
                "semantic_sha256": physical_fingerprint(sheets),
                "validation_status": "PASS",
                "loader_status": "PASS",
                "order_feature_summary": {
                    "mean_Q": sum(o.q for o in selected) / len(selected),
                    "mean_N": sum(o.holes_per_panel for o in selected) / len(selected),
                    "mean_W": sum(o.stack_count for o in selected) / len(selected),
                    "total_processing_workload": sum(o.processing_workload for o in selected),
                    "mean_processing_workload": sum(o.processing_workload for o in selected) / len(selected),
                    "upper_workload_share": sum(o.processing_workload >= p60 for o in selected) / len(selected),
                    "authentic_workshop_share": sum(o.tier == "authentic_workshop" for o in selected) / len(selected),
                },
            }
            records.append(record)
            payloads.append({"scenario_id": sid, "relative_path": dataset_rel, "sheets": sheets})

    assert len(records) == 57
    # Verify factor cells are strictly distinct (no inert unforecasted flag cells)
    duplicates = {
        h: [r["scenario_id"] for r in records if r["semantic_sha256"] == h]
        for h, n in Counter(r["semantic_sha256"] for r in records).items()
        if n > 1
    }
    assert not duplicates, f"Semantically identical factor/test cells found: {duplicates}"

    # Verify monotonicity of unforecasted sets and initial matching across T-F treatments
    by_sid = {p["scenario_id"]: p for p in payloads}
    for stage_s in ("S1", "S2", "S3"):
        group = [r for r in records if r["stage"] == stage_s and r["split"] == "T-F"]
        assert len(group) == 9 and len({r["base_instance_id"] for r in group}) == 1
        assert len({tuple(r["source_uids"]) for r in group}) == 1
        init_sheets = [by_sid[r["scenario_id"]]["sheets"][0]["rows"] for r in group]
        assert all(x == init_sheets[0] for x in init_sheets)
        for pattern in ("uniform", "poisson", "burst"):
            variants = sorted([r for r in group if r["arrival"] == pattern], key=lambda r: r["unforecast_probability"])
            event_rows = [by_sid[r["scenario_id"]]["sheets"][1]["rows"][1:] for r in variants]
            sets = [{row[16] for row in rows_i if row[21] == "unforecasted"} for rows_i in event_rows]
            assert sets[0] < sets[1] < sets[2], f"T-F monotonicity broken for {stage_s}/{pattern}: {[len(s) for s in sets]}"
        for r in records:
            # Verify TEST-only origin and deterministic replay
            for uid in r["source_uids"]:
                assert uid in test_lookup, f"L4 leaked non-test source_uid {uid}"
            profile = replace(g.GROUPS[r["group_id"]], unforecasted_probability=r["unforecast_probability"])
            spec = g.ScenarioSpec(
                r["split"], r["group_id"], 0, r["initial_orders"], r["dynamic_events"], r["arrival"], r["seed"]
            )
            selected = [test_lookup[uid] for uid in r["source_uids"]]
            replay, _ = build_rows(selected, spec, profile, r["seed"], r["scenario_id"], r["base_instance_id"], r["split"] == "T-F")
            assert replay == by_sid[r["scenario_id"]]["sheets"], f"Deterministic replay mismatch for {r['scenario_id']}"

    manifest = {
        "version": VERSION,
        "status": "DATA_VALIDATED_EVALUATION_NOT_RUN",
        "data_evidence_status": orig_manifest["data_evidence_status"],
        "expected_new": {"T-ID": 30, "T-F": 27},
        "original_test_count": 6,
        "combined_id_test_count": 36,
        "combined_all_test_count": 63,
        "source_workbook": {
            "relative_path": f"source/{source_path.name}",
            "sha256": g._sha256(source_copy),
            "orders": len(test_pool),
            "test_pool_only": True,
        },
        "original_manifest": {
            "relative_path": "../dynamic_scenarios/dataset_manifest.json",
            "sha256": None,
        },
        "eligibility_policy": orig_manifest["eligibility_policy"],
        "generator_sha256": g._sha256(Path(g.__file__)),
        "builder_sha256": g._sha256(Path(__file__)),
        "empirical_workload_quantiles": dict(zip(("p20", "p40", "p60", "p80"), quantiles)),
        "evaluation_status": "NOT_RUN",
        "original_test_scenarios": orig_manifest["splits"]["test"],
        "scenarios": records,
    }
    save(PACKAGE / "protocol_prepared.json", manifest)
    save(PACKAGE / "dataset_manifest.json", manifest)
    save(PACKAGE / "tools" / "", payloads)

    report = {
        "status": "PASS",
        "workbooks_validated": 57,
        "loader_pass": 57,
        "deterministic_regeneration_pass": 57,
        "semantically_identical_factor_cells": [],
        "cross_split_leakage": 0,
        "per_stage": {s: dict(Counter(r["split"] for r in records if r["stage"] == s)) for s in ("S1", "S2", "S3")},
        "factor_id_ood": dict(Counter(r["id_or_ood"] for r in records if r["split"] == "T-F")),
    }
    save(PACKAGE / "audit" / "validation_report.json", report)

    columns = [
        "scenario_id", "stage", "split", "base_instance_id", "seed", "arrival",
        "unforecast_probability", "actual_unforecast_ratio", "unforecast_count",
        "initial_orders", "dynamic_events", "id_or_ood", "ood_arrival", "ood_probability",
        "load_layer", "relative_path", "sha256", "semantic_sha256",
    ]
    tmp_csv = (PACKAGE / "scenarios.csv").with_suffix(".tmp.csv")
    with tmp_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp_csv, PACKAGE / "scenarios.csv")

    eval_rows = []
    for r in orig_manifest["splits"]["test"]:
        stage_s = "S" + str(list(g.GROUPS).index(r["group_id"]) + 1)
        eval_rows.append({
            "scenario_id": r["scenario_id"],
            "stage": stage_s,
            "split": "T0",
            "relative_path": "../../dynamic_scenarios/" + r["relative_path"],
            "sha256": r["sha256"],
            "include_main_test": True,
        })
    for r in records:
        eval_rows.append({
            "scenario_id": r["scenario_id"],
            "stage": r["stage"],
            "split": r["split"],
            "relative_path": "../../dynamic_scenarios/" + r["dataset_relative_path"],
            "sha256": r["sha256"],
            "include_main_test": r["split"] == "T-ID",
        })
    save(PACKAGE / "evaluation_index.json", {"evaluation_status": "NOT_RUN", "scenarios": eval_rows})
    return records
