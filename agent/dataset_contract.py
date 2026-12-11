"""Dataset contract, manifest/ledger integrity, and stage validation selection protocol."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_ENVIRONMENT_DIR = os.path.join(_ROOT_DIR, "environment")
_ACTIVE_DATASET_POINTER = os.path.join(_ROOT_DIR, "data", "active_experiment_package.json")
for _p in (_THIS_DIR, _ENVIRONMENT_DIR, _ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

STAGE_VALIDATION_FILENAMES: Dict[int, Tuple[str, ...]] = {
    1: (
        "scenario_val_000.xlsx",
        "scenario_val_001.xlsx",
    ),
    2: (
        "scenario_val_002.xlsx",
        "scenario_val_003.xlsx",
    ),
    3: (
        "scenario_val_004.xlsx",
        "scenario_val_005.xlsx",
    ),
}
_CHECKPOINT_SELECTION_EPS = 1e-6


def resolve_trainer_identity(trainer: Any) -> Tuple[str, str]:
    """Return the concrete trainer identity used by logs and checkpoints.

    Class-level identifiers take precedence; ``checkpoint_contract`` supplies
    the same identifiers when a trainer does not define those attributes.
    """
    trainer_contract = dict(getattr(trainer, "checkpoint_contract", {}) or {})
    method_id = str(
        getattr(
            trainer,
            "method_id",
            trainer_contract.get("method_id", "AD-HG-DAPPO"),
        )
    )
    code_id = str(
        getattr(
            trainer,
            "code_id",
            trainer_contract.get("code_id", "dual_actor_hppo"),
        )
    )
    return method_id, code_id


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_validation_protocol(stage_index: int) -> str:
    """Return the versioned checkpoint-selection protocol for one Stage."""
    stage = int(stage_index)
    filenames = STAGE_VALIDATION_FILENAMES.get(stage)
    if filenames is None:
        raise ValueError(f"阶段编号必须为 1..3，收到 {stage_index!r}。")
    suffix = "".join(os.path.splitext(filename)[0].rsplit("_", 1)[-1][-1] for filename in filenames)
    return f"stage{stage}_val{suffix}_feasibility_then_mean_cmax_v1"


def summarize_stage_validation_selection(
    stage_index: int,
    details: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build one auditable two-scenario Stage checkpoint score.

    Candidates are ranked by highest autonomous feasibility rate across the
    fixed validation set, then lowest mean Cmax.
    """
    stage = int(stage_index)
    expected = list(STAGE_VALIDATION_FILENAMES.get(stage, ()))
    if not expected:
        raise ValueError(f"阶段编号必须为 1..3，收到 {stage_index!r}。")
    detail_by_file: Dict[str, Dict[str, Any]] = {}
    for detail in details:
        filename = os.path.basename(str(detail.get("file", "")))
        if filename in detail_by_file:
            raise ValueError(f"Stage {stage} 验证结果存在重复场景: {filename}")
        detail_by_file[filename] = detail

    missing_files = [filename for filename in expected if filename not in detail_by_file]
    unexpected_files = sorted(filename for filename in detail_by_file if filename not in expected)
    per_file: List[Dict[str, Any]] = []
    cmax_values: List[float] = []
    successful_scenarios = 0
    for filename in expected:
        detail = detail_by_file.get(filename)
        success = bool(detail and detail.get("autonomous_success"))
        raw_cmax = float(detail.get("raw_actor_cmax", float("inf"))) if detail else float("inf")
        finite_cmax = math.isfinite(raw_cmax)
        if success and finite_cmax:
            successful_scenarios += 1
            cmax_values.append(raw_cmax)
        per_file.append(
            {
                "file": filename,
                "autonomous_success": success,
                "raw_actor_cmax": raw_cmax,
                "failed_event_count": int(detail.get("failed_event_count", 0)) if detail else None,
            }
        )

    total_scenarios = len(expected)
    feasibility_rate = successful_scenarios / max(1, total_scenarios)
    eligible = (
        not missing_files
        and not unexpected_files
        and successful_scenarios > 0
        and len(cmax_values) == successful_scenarios
    )
    if eligible:
        mean_cmax = sum(cmax_values) / len(cmax_values)
        worst_cmax = max(cmax_values)
        var_cmax = sum((x - mean_cmax) ** 2 for x in cmax_values) / len(cmax_values)
        std_cmax = math.sqrt(var_cmax)
    else:
        mean_cmax = None
        worst_cmax = None
        var_cmax = None
        std_cmax = None
    return {
        "protocol": stage_validation_protocol(stage),
        "stage": stage,
        "validation_files": expected,
        "eligible": eligible,
        "successful_scenarios": successful_scenarios,
        "total_scenarios": total_scenarios,
        "feasibility_rate": feasibility_rate,
        "mean_cmax": mean_cmax,
        "worst_cmax": worst_cmax,
        "var_cmax": var_cmax,
        "std_cmax": std_cmax,
        "missing_files": missing_files,
        "unexpected_files": unexpected_files,
        "per_file": per_file,
    }


def _is_validation_metrics_better(
    *,
    eligible: bool,
    cand_feasibility_rate: float,
    cand_mean_cmax: float,
    best_feasibility_rate: float,
    best_mean_cmax: float,
    cand_worst_cmax: float = float("inf"),
    cand_std_cmax: float = float("inf"),
    best_worst_cmax: float = float("inf"),
    best_std_cmax: float = float("inf"),
) -> bool:
    """Rank candidates by feasibility rate, then lower validation mean Cmax."""
    if not eligible:
        return False
    if best_feasibility_rate >= 0.0:
        if cand_feasibility_rate > best_feasibility_rate + 1e-4:
            return True
        if cand_feasibility_rate < best_feasibility_rate - 1e-4:
            return False
    return cand_mean_cmax < best_mean_cmax - _CHECKPOINT_SELECTION_EPS


def is_stage_validation_candidate_better(
    candidate: Dict[str, Any],
    best_mean_cmax: float,
    best_worst_cmax: float = float("inf"),
    best_feasibility_rate: float = -1.0,
    best_std_cmax: float = float("inf"),
) -> bool:
    """Apply the feasibility -> mean Cmax Stage checkpoint ordering."""
    if not candidate.get("eligible"):
        return False
    cand_feas = float(
        candidate.get("feasibility_rate", 1.0 if candidate.get("eligible") else 0.0)
    )
    cand_mean = float(candidate["mean_cmax"])
    return _is_validation_metrics_better(
        eligible=True,
        cand_feasibility_rate=cand_feas,
        cand_mean_cmax=cand_mean,
        best_feasibility_rate=best_feasibility_rate,
        best_mean_cmax=best_mean_cmax,
    )




from data_models import POOL_B, POOL_D, Order  # type: ignore
from dynamic_validator import load_dynamic_orders_and_events, validate_dynamic_excel  # type: ignore
from dynamic_event_manager import (  # type: ignore
    DynamicEventManager,
    INITIAL_SOLUTION_BUILDER_VERSION,
    INITIAL_SOLUTION_DISPATCH_RULE,
)
from eligibility_builder import eligibility_policy_descriptor  # type: ignore
from hppo_trainer import (  # type: ignore
    FORMAL_DYNAMIC_C_ENT,
    FORMAL_DYNAMIC_LR,
    FORMAL_DYNAMIC_PLACEMENT_LR,
    FORMAL_DYNAMIC_PROTOCOL_VERSION,
    FORMAL_DYNAMIC_REWARD_SCALE,
    HPPOTrainer,
)


_SCENARIO_RECORD_REQUIRED_FIELDS = {
    "scenario_id",
    "split",
    "seed",
    "rng_stream_id",
    "base_instance_id",
    "source_sheets",
    "coverage_classes",
    "initial_orders",
    "dynamic_events",
    "cmax_reference",
    "relative_path",
    "filepath",
    "sha256",
    "validation_status",
}
_CURRICULUM_POLICY_REQUIRED_FIELDS = {
    "policy_version",
    "selection_rule",
    "scope",
    "ranking_fields",
    "ranking_direction",
    "formal_train_scenarios",
    "formal_total_episodes",
    "base_quota",
    "quota_step",
    "quota_assignment",
}
_SCALE_RANKING_FIELDS = ["initial_orders", "dynamic_events", "scenario_id"]
_DATASET_LEDGER_VERSION = "V20261027_THREE_GROUP_WORKBOOK_DECODED_V1"
_DATASET_LEDGER_REQUIRED_FIELDS = {
    "ledger_version",
    "derivation",
    "total_scenarios",
    "total_initial_orders",
    "total_dynamic_events",
    "event_class_counts",
    "inserted_order_process_type_counts",
    "forecast_status_counts",
    "split_summary",
}
_DATASET_LEDGER_SPLIT_FIELDS = {
    "scenarios",
    "total_initial_orders",
    "total_dynamic_events",
    "event_class_counts",
    "inserted_order_process_type_counts",
    "forecast_status_counts",
}


def _scenario_scale_rank_key(record: Dict[str, Any]) -> Tuple[int, int, str]:
    """Return the deterministic small-to-large key used by curriculum B."""
    scenario_id = record.get("scenario_id")
    if not isinstance(scenario_id, str) or not scenario_id:
        raise ValueError("课程学习场景缺少合法 scenario_id。")

    counts: List[int] = []
    for field in _SCALE_RANKING_FIELDS[:2]:
        value = record.get(field)
        if isinstance(value, bool):
            raise ValueError(f"课程学习场景 {scenario_id} 的 {field} 不能为布尔值。")
        try:
            count = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"课程学习场景 {scenario_id} 的 {field} 必须为正整数。") from exc
        if count <= 0:
            raise ValueError(f"课程学习场景 {scenario_id} 的 {field} 必须为正整数。")
        counts.append(count)
    return counts[0], counts[1], scenario_id


def validate_scale_ranked_curriculum_policy(
    manifest: Dict[str, Any],
    expected_scenarios: Dict[str, int],
) -> Dict[str, Any]:
    """Validate the formal B policy: scale rank, then progressive quota."""
    split_policy = manifest.get("split_policy")
    if not isinstance(split_policy, dict):
        raise ValueError("活动数据 Manifest 缺少 split_policy。")
    policy = split_policy.get("training_curriculum_policy")
    if not isinstance(policy, dict):
        raise ValueError("活动数据 Manifest 缺少按算例规模分配轮数的 training_curriculum_policy。")
    missing = sorted(_CURRICULUM_POLICY_REQUIRED_FIELDS - set(policy))
    if missing:
        raise ValueError(f"活动数据 Manifest 的课程学习政策缺少字段：{missing}。")
    if policy["selection_rule"] != "B_GROUPED_SCALE_RANKED_PROGRESSIVE_QUOTAS":
        raise ValueError("活动数据 Manifest 的课程学习政策必须采用 B_GROUPED_SCALE_RANKED_PROGRESSIVE_QUOTAS。")
    if policy["scope"] != "train":
        raise ValueError("活动数据 Manifest 的课程学习政策只能作用于 train 划分。")
    if policy["ranking_fields"] != _SCALE_RANKING_FIELDS or policy["ranking_direction"] != "ascending":
        raise ValueError(
            "活动数据 Manifest 的课程学习排序必须为 "
            "initial_orders → dynamic_events → scenario_id 的升序。"
        )
    if policy["formal_train_scenarios"] != expected_scenarios.get("train"):
        raise ValueError("活动数据 Manifest 的课程学习训练场景数与活动合同不一致。")
    if policy["formal_total_episodes"] != 5400 or policy["base_quota"] != 300 or policy["quota_step"] != 0:
        raise ValueError("活动数据 Manifest 的正式课程学习预算必须为 18 场景、5400 轮（每组 1800 轮循环）、300 起点、0 步长。")
    return dict(policy)


def _resolve_dataset_record_path(dataset_dir: str, record: Dict[str, Any]) -> str:
    """Resolve one manifest record and reject paths outside the active root."""
    relative_path = record.get("filepath")
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError("活动数据 Manifest 含无 filepath 的场景记录。")
    if record.get("relative_path") != relative_path:
        raise ValueError(
            f"场景 {record.get('scenario_id')!r} 的 relative_path 与 filepath 不一致。"
        )
    scenario_path = os.path.abspath(os.path.join(dataset_dir, relative_path))
    if os.path.commonpath([os.path.normcase(dataset_dir), os.path.normcase(scenario_path)]) != os.path.normcase(dataset_dir):
        raise ValueError(f"活动数据 Manifest 的场景路径越出数据集根目录：{relative_path}")
    if not os.path.isfile(scenario_path):
        raise FileNotFoundError(f"活动数据 Manifest 引用的场景不存在：{scenario_path}")
    return scenario_path


def validate_dataset_manifest_integrity(
    manifest: Dict[str, Any],
    dataset_dir: str,
    expected_scenarios: Dict[str, int],
) -> Dict[str, int]:
    """Verify manifest views, workbook hashes, and decoded scenario cardinalities.

    ``splits`` and ``scenarios`` are two views of the same immutable workbook
    records.  The trainer must not select a file unless both views are exactly
    identical and its declared SHA-256, initial-order count, and dynamic-event
    count agree with the current V20261027 workbook.
    """
    split_index = manifest.get("splits")
    scenario_records = manifest.get("scenarios")
    if not isinstance(split_index, dict) or not isinstance(scenario_records, list):
        raise ValueError("活动数据 Manifest 必须同时包含 splits 索引和 scenarios 列表。")
    expected_split_names = set(expected_scenarios)
    if set(split_index) != expected_split_names:
        raise ValueError(
            "活动数据 Manifest 的 splits 必须且只能包含活动划分："
            f"{sorted(expected_split_names)}。"
        )

    scenarios_by_split: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for record in scenario_records:
        if not isinstance(record, dict):
            raise ValueError("活动数据 Manifest 的 scenarios 含非对象记录。")
        split = record.get("split")
        scenario_id = record.get("scenario_id")
        if not isinstance(split, str) or not isinstance(scenario_id, str) or not scenario_id:
            raise ValueError("活动数据 Manifest 的 scenarios 含缺少 split 或 scenario_id 的记录。")
        per_split = scenarios_by_split.setdefault(split, {})
        if scenario_id in per_split:
            raise ValueError(f"活动数据 Manifest 的 scenarios 含重复场景：{split}/{scenario_id}。")
        per_split[scenario_id] = record
    if set(scenarios_by_split) != expected_split_names:
        raise ValueError(
            "活动数据 Manifest 的 scenarios 必须且只能包含活动划分："
            f"{sorted(expected_split_names)}。"
        )

    checked_by_split: Dict[str, int] = {}
    for split, expected_count in expected_scenarios.items():
        records = split_index.get(split)
        if not isinstance(records, list) or len(records) != expected_count:
            actual_count = len(records) if isinstance(records, list) else 0
            raise ValueError(
                f"活动数据 Manifest 的 {split} 场景数错误："
                f"期望 {expected_count}，实际 {actual_count}。"
            )

        split_records: Dict[str, Dict[str, Any]] = {}
        for record in records:
            if not isinstance(record, dict):
                raise ValueError(f"活动数据 Manifest 的 {split} 含非对象场景记录。")
            missing = sorted(_SCENARIO_RECORD_REQUIRED_FIELDS - set(record))
            if missing:
                raise ValueError(f"活动数据 Manifest 的 {split} 场景缺少字段：{missing}。")
            scenario_id = record.get("scenario_id")
            if record.get("split") != split or not isinstance(scenario_id, str) or not scenario_id:
                raise ValueError(f"活动数据 Manifest 的 {split} 含 split/scenario_id 不一致的记录。")
            if scenario_id in split_records:
                raise ValueError(f"活动数据 Manifest 的 {split} 含重复场景：{scenario_id}。")
            split_records[scenario_id] = record

        scenario_view = scenarios_by_split.get(split, {})
        if set(split_records) != set(scenario_view):
            raise ValueError(f"活动数据 Manifest 的 {split} 在 splits 与 scenarios 两个视图中不一致。")

        for scenario_id, record in split_records.items():
            if record != scenario_view[scenario_id]:
                raise ValueError(
                    f"活动数据 Manifest 的 {split}/{scenario_id} 在 splits 与 scenarios 两个视图中不一致。"
                )
            if record["validation_status"] != "PASS":
                raise ValueError(f"活动数据 Manifest 的 {split}/{scenario_id} 未通过动态数据结构校验。")

            scenario_path = _resolve_dataset_record_path(dataset_dir, record)
            actual_hash = _sha256_file(scenario_path)
            if actual_hash != record["sha256"]:
                raise ValueError(
                    f"活动数据 Manifest 的 {split}/{scenario_id} SHA-256 不匹配："
                    f"声明 {record['sha256']}，实际 {actual_hash}。"
                )

            initial_orders, dynamic_events = load_dynamic_orders_and_events(scenario_path, "Sheet1")
            if len(initial_orders) != record["initial_orders"]:
                raise ValueError(
                    f"活动数据 Manifest 的 {split}/{scenario_id} 初始订单数不匹配："
                    f"声明 {record['initial_orders']}，实际 {len(initial_orders)}。"
                )
            if len(dynamic_events) != record["dynamic_events"]:
                raise ValueError(
                    f"活动数据 Manifest 的 {split}/{scenario_id} 动态事件数不匹配："
                    f"声明 {record['dynamic_events']}，实际 {len(dynamic_events)}。"
                )
        checked_by_split[split] = len(split_records)

    return checked_by_split


def _increment_count(counts: Dict[str, int], key: str) -> None:
    """Increment one ledger category without silently coercing its identifier."""
    if not isinstance(key, str) or not key:
        raise ValueError("V20261027 数据总账含空的事件分类标识。")
    counts[key] = counts.get(key, 0) + 1


def build_decoded_dataset_ledger(
    manifest: Dict[str, Any],
    dataset_dir: str,
    expected_scenarios: Dict[str, int],
) -> Dict[str, Any]:
    """Decode aggregate V20261027 facts from the hash-bound scenario workbooks.

    The formal Manifest deliberately stores compact scenario metadata rather
    than duplicating every event row.  This builder therefore establishes the
    aggregate ledger from the same authoritative loader that the trainer uses,
    after ``validate_dataset_manifest_integrity`` has verified each workbook
    hash and per-scenario cardinality.
    """
    split_summary: Dict[str, Dict[str, Any]] = {}
    total_scenarios = 0
    total_initial_orders = 0
    total_dynamic_events = 0
    event_class_counts: Dict[str, int] = {}
    inserted_order_process_type_counts: Dict[str, int] = {}
    forecast_status_counts: Dict[str, int] = {}

    for split, expected_count in expected_scenarios.items():
        records = manifest.get("splits", {}).get(split)
        if not isinstance(records, list) or len(records) != expected_count:
            raise ValueError(f"无法从活动 Manifest 建立 {split} 的数据总账。")

        split_initial_orders = 0
        split_dynamic_events = 0
        split_event_class_counts: Dict[str, int] = {}
        split_process_counts: Dict[str, int] = {}
        split_forecast_counts: Dict[str, int] = {}
        for record in records:
            scenario_path = _resolve_dataset_record_path(dataset_dir, record)
            initial_orders, dynamic_events = load_dynamic_orders_and_events(scenario_path, "Sheet1")
            split_initial_orders += len(initial_orders)
            split_dynamic_events += len(dynamic_events)
            for event in dynamic_events:
                _increment_count(split_event_class_counts, type(event).__name__)
                _increment_count(split_process_counts, event.order.process_type)
                _increment_count(
                    split_forecast_counts,
                    "forecasted" if event.is_forecasted else "unforecasted",
                )

        split_summary[split] = {
            "scenarios": len(records),
            "total_initial_orders": split_initial_orders,
            "total_dynamic_events": split_dynamic_events,
            "event_class_counts": dict(sorted(split_event_class_counts.items())),
            "inserted_order_process_type_counts": dict(sorted(split_process_counts.items())),
            "forecast_status_counts": dict(sorted(split_forecast_counts.items())),
        }
        total_scenarios += len(records)
        total_initial_orders += split_initial_orders
        total_dynamic_events += split_dynamic_events
        for key, value in split_event_class_counts.items():
            event_class_counts[key] = event_class_counts.get(key, 0) + value
        for key, value in split_process_counts.items():
            inserted_order_process_type_counts[key] = inserted_order_process_type_counts.get(key, 0) + value
        for key, value in split_forecast_counts.items():
            forecast_status_counts[key] = forecast_status_counts.get(key, 0) + value

    return {
        "total_scenarios": total_scenarios,
        "total_initial_orders": total_initial_orders,
        "total_dynamic_events": total_dynamic_events,
        "event_class_counts": dict(sorted(event_class_counts.items())),
        "inserted_order_process_type_counts": dict(sorted(inserted_order_process_type_counts.items())),
        "forecast_status_counts": dict(sorted(forecast_status_counts.items())),
        "split_summary": split_summary,
    }


def validate_dataset_ledger_integrity(
    manifest: Dict[str, Any],
    dataset_dir: str,
    expected_scenarios: Dict[str, int],
) -> Dict[str, Any]:
    """Reject a declared V20261027 aggregate ledger that differs from workbooks."""
    ledger = manifest.get("dataset_ledger")
    if not isinstance(ledger, dict):
        raise ValueError("活动数据 Manifest 缺少 V20261027 dataset_ledger。")
    missing = sorted(_DATASET_LEDGER_REQUIRED_FIELDS - set(ledger))
    if missing:
        raise ValueError(f"活动数据 Manifest 的 dataset_ledger 缺少字段：{missing}。")
    if ledger.get("ledger_version") != _DATASET_LEDGER_VERSION:
        raise ValueError("活动数据 Manifest 的 dataset_ledger 版本不受当前 V20261027 合同支持。")
    derivation = ledger.get("derivation")
    if not isinstance(derivation, dict) or not all(
        isinstance(derivation.get(field), str) and derivation[field]
        for field in ("source", "decoder", "scope")
    ):
        raise ValueError("活动数据 Manifest 的 dataset_ledger 缺少可审计的派生说明。")

    decoded = build_decoded_dataset_ledger(manifest, dataset_dir, expected_scenarios)
    for field, observed in decoded.items():
        declared = ledger.get(field)
        if declared != observed:
            raise ValueError(
                "活动数据 Manifest 的 dataset_ledger 与哈希校验后的工作簿不一致："
                f"{field} 声明 {declared!r}，实际 {observed!r}。"
            )
    return decoded


def load_active_dataset_contract() -> Dict[str, Any]:
    """Load and validate the sole active dynamic-experiment dataset contract.

    The project has one active dynamic dataset only.  Historical packages may
    remain on disk for audit and rollback, but they are intentionally not
    selectable by this trainer.
    """
    if not os.path.isfile(_ACTIVE_DATASET_POINTER):
        raise FileNotFoundError(
            "缺少活动动态实验数据合同："
            f"{_ACTIVE_DATASET_POINTER}"
        )

    with open(_ACTIVE_DATASET_POINTER, "r", encoding="utf-8") as f:
        contract = json.load(f)

    required = {
        "contract_version",
        "selection_policy",
        "dataset_relative_path",
        "manifest_filename",
        "manifest_version",
        "manifest_sha256",
        "source_workbook",
        "expected_scenarios",
        "data_evidence_status",
        "eligibility_policy",
    }
    missing = sorted(required - set(contract))
    if missing:
        raise ValueError(f"活动动态实验数据合同缺少字段：{missing}")
    if contract["selection_policy"] != "SOLE_ACTIVE_DYNAMIC_EXPERIMENT_DATASET":
        raise ValueError(
            "活动动态实验数据合同必须声明唯一选择政策 "
            "SOLE_ACTIVE_DYNAMIC_EXPERIMENT_DATASET。"
        )
    if contract["contract_version"] != contract["manifest_version"]:
        raise ValueError(
            "活动动态实验数据合同版本与其 Manifest 版本不一致："
            f"{contract['contract_version']} != {contract['manifest_version']}"
        )
    if contract["data_evidence_status"] != "PRE_FORMAL_ONLY_PROXY_DATA":
        raise ValueError(
            "活动动态实验数据合同必须声明 PRE_FORMAL_ONLY_PROXY_DATA，"
            "不得把代理动态场景表述为现场 MES 实测事件。"
        )
    policy_ref = contract["eligibility_policy"]
    if not isinstance(policy_ref, dict):
        raise ValueError("活动动态实验数据合同的 eligibility_policy 必须为对象。")
    policy_required = {"policy_id", "relative_path", "sha256"}
    policy_missing = sorted(policy_required - set(policy_ref))
    if policy_missing:
        raise ValueError(f"活动动态实验数据合同的 eligibility_policy 缺少字段：{policy_missing}")
    policy_path = os.path.abspath(os.path.join(_ROOT_DIR, policy_ref["relative_path"]))
    if os.path.commonpath([_ROOT_DIR, policy_path]) != _ROOT_DIR:
        raise ValueError(f"资格策略文件越出项目根目录：{policy_path}")
    if not os.path.isfile(policy_path):
        raise FileNotFoundError(f"未找到活动资格策略文件：{policy_path}")
    if _sha256_file(policy_path) != policy_ref["sha256"]:
        raise ValueError("活动资格策略文件 SHA-256 与活动合同不一致。")
    with open(policy_path, "r", encoding="utf-8") as f:
        frozen_policy = json.load(f)
    if frozen_policy != eligibility_policy_descriptor():
        raise ValueError(
            "活动资格策略文件与 eligibility_builder 的运行时资格语义不一致；"
            "请同步冻结映射并更新合同哈希。"
        )
    if frozen_policy.get("policy_id") != policy_ref["policy_id"]:
        raise ValueError("活动资格策略 ID 与活动合同不一致。")

    dataset_dir = os.path.abspath(os.path.join(_ROOT_DIR, contract["dataset_relative_path"]))
    if os.path.commonpath([_ROOT_DIR, dataset_dir]) != _ROOT_DIR:
        raise ValueError(f"活动数据目录越出项目根目录：{dataset_dir}")
    manifest_path = os.path.join(dataset_dir, contract["manifest_filename"])
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"未找到活动数据 Manifest：{manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    actual_manifest_sha256 = _sha256_file(manifest_path)
    if contract["manifest_sha256"] != actual_manifest_sha256:
        raise ValueError(
            "活动动态实验数据合同的 Manifest SHA-256 不一致："
            f"声明 {contract['manifest_sha256']}，实际 {actual_manifest_sha256}。"
        )
    if manifest.get("manifest_version") != contract["manifest_version"]:
        raise ValueError(
            "活动数据 Manifest 版本与活动合同不一致："
            f"{manifest.get('manifest_version')!r} != {contract['manifest_version']!r}"
        )
    if manifest.get("source_workbook", {}).get("sha256") != contract["source_workbook"].get("sha256"):
        raise ValueError("活动数据 Manifest 的源工作簿 SHA-256 与活动合同不一致。")
    if manifest.get("expected_scenarios") != contract["expected_scenarios"]:
        raise ValueError("活动数据 Manifest 的 train/val/test 划分与活动合同不一致。")
    if manifest.get("data_evidence_status") != contract["data_evidence_status"]:
        raise ValueError("活动数据 Manifest 的数据证据状态与活动合同不一致。")
    if manifest.get("eligibility_policy") != policy_ref:
        raise ValueError("活动数据 Manifest 的资格策略绑定与活动合同不一致。")

    curriculum_policy = validate_scale_ranked_curriculum_policy(
        manifest,
        contract["expected_scenarios"],
    )
    checked_by_split = validate_dataset_manifest_integrity(
        manifest,
        dataset_dir,
        contract["expected_scenarios"],
    )
    decoded_ledger = validate_dataset_ledger_integrity(
        manifest,
        dataset_dir,
        contract["expected_scenarios"],
    )

    resolved = dict(contract)
    resolved["resolved_dataset_dir"] = dataset_dir
    resolved["resolved_manifest_path"] = manifest_path
    resolved["resolved_eligibility_policy_path"] = policy_path
    resolved["eligibility_policy_descriptor"] = frozen_policy
    resolved["manifest"] = manifest
    resolved["training_curriculum_policy"] = curriculum_policy
    resolved["verified_scenarios"] = checked_by_split
    resolved["verified_dataset_ledger"] = decoded_ledger
    return resolved


def compute_progressive_quotas(
    n_scenarios: int,
    total_episodes: int = 1800,
    base_quota: int = 300,
    step_quota: int = 0,
) -> List[int]:
    """计算各训练算例依次严格循环的训练轮数配额。

    在 N=18 个算例时，严格匹配三组数据集的训练设计：
      每个阶段 6 个算例，每算例 300 轮（共 1800 轮），三阶段总和 5400 轮。
    在 N=6 个算例时，对应单个独立阶段，配额为 [300, 300, 300, 300, 300, 300]，总和 1800 轮。
    """
    if n_scenarios <= 0:
        return []
    if n_scenarios == 1:
        return [int(total_episodes)]

    if n_scenarios == 6 and (total_episodes == 1800 or total_episodes is None):
        return [300, 300, 300, 300, 300, 300]

    if n_scenarios == 18 and (total_episodes == 5400 or total_episodes is None):
        return [300] * 18

    ideal = [base_quota + step_quota * i for i in range(n_scenarios)]
    if sum(ideal) == total_episodes:
        return ideal

    target_sum = int(total_episodes)
    per_sc = target_sum // n_scenarios
    quotas = [per_sc] * n_scenarios
    diff = target_sum - sum(quotas)
    if diff != 0:
        quotas[-1] += diff
    return quotas


def compute_stage_only_bounds(
    stage_index: int,
    n_scenarios: int = 18,
    stage_count: int = 3,
) -> Tuple[int, int]:
    """Return the zero-based half-open scenario interval for one formal stage.

    The 18 formal training scenarios are sorted by the manifest scale rank and
    split into three contiguous groups of six. Keeping the boundary in one
    helper prevents a stage-only run from silently selecting the first group
    when the requested target is a later group.
    """
    if stage_count <= 0 or n_scenarios <= 0 or n_scenarios % stage_count != 0:
        raise ValueError(
            "独立阶段训练要求训练场景数能被阶段数整除："
            f"n_scenarios={n_scenarios}, stage_count={stage_count}。"
        )
    if not 1 <= int(stage_index) <= stage_count:
        raise ValueError(
            f"阶段编号必须在 1..{stage_count} 内，收到 {stage_index!r}。"
        )
    width = n_scenarios // stage_count
    start = (int(stage_index) - 1) * width
    return start, start + width


