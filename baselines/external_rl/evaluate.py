"""Register explicit PCB method IDs, then use the shared result-only evaluator."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from baselines import unified_evaluator as shared
from baselines.external_rl import METHODS


def _validate_external_evidence(paths) -> None:
    for raw_path in paths:
        path = Path(raw_path)
        if path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
        else:
            rows = list(shared._json_rows(json.loads(path.read_text(encoding="utf-8")), path))
        for row in rows:
            if row.get("method_id", "").upper() in METHODS.values():
                if row.get("evidence_status") != "ADAPTED_METHOD_NOT_PAPER_REPLICATION":
                    raise ValueError("External RL result missing full-evaluation evidence status; smoke is forbidden")


def main(argv=None) -> int:
    shared.register_methods(extra_methods=tuple(METHODS.values()))
    parser = shared.argparse.ArgumentParser(description=shared.__doc__)
    parser.add_argument("--input", action="append", required=True, help="评估结果 CSV 或 JSON（可重复传入）")
    parser.add_argument("--reference", required=True, help="主比较基准方法名")
    parser.add_argument("--required-seeds", default="1,2,3", help="逗号分隔的必需种子列表")
    parser.add_argument("--output", default=None, help="汇总 JSON 输出路径")
    args = parser.parse_args(argv)
    _validate_external_evidence(args.input)
    records = shared.load_records(args.input)
    required_seeds = [int(item.strip()) for item in str(args.required_seeds).split(",") if item.strip()]
    summary = shared.evaluate(
        records,
        reference_method=args.reference,
        required_seeds=required_seeds,
        extra_methods=tuple(METHODS.values()),
    )
    rendered = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
