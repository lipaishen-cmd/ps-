"""Batch runner for ALL calibrated IG experiments across Stage 1, Stage 2, and Stage 3.

- Stage 1: 12 test scenarios with '1x'/'10x'/'both' calibrated budget (3 restarts each)
- Stage 2: 12 test scenarios with '1x'/'10x'/'both' calibrated budget (3 restarts each)
- Stage 3: 12 test scenarios with '1x'/'10x'/'both' calibrated budget (3 restarts each)
- Automatically merges all results into combined CSV files upon completion.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.iterated_greedy.run_ig import main as run_ig_main, write_csv


def merge_csvs(csv_paths: list[Path], output_path: Path):
    all_rows = []
    for p in csv_paths:
        if p.is_file():
            with p.open(encoding="utf-8-sig", newline="") as stream:
                all_rows.extend(list(csv.DictReader(stream)))
    if all_rows:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_csv(output_path, all_rows)
        print(f"Merged {len(all_rows)} rows into {output_path}", flush=True)


def run_all_ig(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--budget", choices=["1x", "10x", "both"], default="1x")
    p.add_argument("--main-timing-stage1", required=True, help="Stage 1 main_event_times.csv from calibrate_main.py")
    p.add_argument("--main-timing-stage2", required=True, help="Stage 2 main_event_times.csv from calibrate_main.py")
    p.add_argument("--main-timing-stage3", required=True, help="Stage 3 main_event_times.csv from calibrate_main.py")
    args = p.parse_args(argv)

    start_time = time.perf_counter()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_out = ROOT / "result/对比算法/ig" / f"all_{args.budget}_experiments_{timestamp}"
    base_out.mkdir(parents=True, exist_ok=False)

    s1_out = base_out / f"stage1_{args.budget}"
    s2_out = base_out / f"stage2_{args.budget}"
    s3_out = base_out / f"stage3_{args.budget}"

    stages_plan = [
        (f"Stage 1 ({args.budget})", ["--stage", "1", "--split", "test", "--budget", args.budget, "--main-timing", args.main_timing_stage1, "--output", str(s1_out)]),
        (f"Stage 2 ({args.budget})", ["--stage", "2", "--split", "test", "--budget", args.budget, "--main-timing", args.main_timing_stage2, "--output", str(s2_out)]),
        (f"Stage 3 ({args.budget})", ["--stage", "3", "--split", "test", "--budget", args.budget, "--main-timing", args.main_timing_stage3, "--output", str(s3_out)]),
    ]

    for label, stage_argv in stages_plan:
        print(f"\n=======================================================", flush=True)
        print(f" [START] Running {label} IG experiments...", flush=True)
        print(f" Arguments: {' '.join(stage_argv)}", flush=True)
        print(f"=======================================================\n", flush=True)
        code = run_ig_main(stage_argv)
        if code != 0:
            print(f"[WARNING] {label} finished with exit code {code}", flush=True)

    # Merge results
    print(f"\n=======================================================", flush=True)
    print(f" [MERGE] Merging all {args.budget} stage results...", flush=True)
    print(f"=======================================================\n", flush=True)

    merge_csvs([s1_out / "ig_runs.csv", s2_out / "ig_runs.csv", s3_out / "ig_runs.csv"],
               base_out / "all_stages_ig_runs.csv")
    merge_csvs([s1_out / "ig_summary.csv", s2_out / "ig_summary.csv", s3_out / "ig_summary.csv"],
               base_out / "all_stages_ig_summary.csv")
    merge_csvs([s1_out / "ig_events.csv", s2_out / "ig_events.csv", s3_out / "ig_events.csv"],
               base_out / "all_stages_ig_events.csv")

    # Export a unified run_manifest.json alongside merged CSVs for prepare_panel/runtime compatibility
    from baselines.iterated_greedy.run_ig import IGConfig, sha256, source_hash, machine_info, write_json
    cfg = IGConfig.load()
    write_json(base_out / "run_manifest.json", {
        "config_sha256": cfg.digest(),
        "source_sha256": source_hash(),
        "machine": machine_info(cfg),
        "arguments": {"split": "test", "budget": args.budget, "smoke_iterations": None},
        "scenario_index_sha256": sha256(ROOT / "data/dynamic_scenarios/scenario_index.json"),
        "merged_from": [str(s1_out), str(s2_out), str(s3_out)],
    })

    elapsed_m = (time.perf_counter() - start_time) / 60.0
    print(f"\n[DONE] All {args.budget} IG experiments completed in {elapsed_m:.2f} minutes!", flush=True)
    print(f"Master artifacts: {base_out}", flush=True)


if __name__ == "__main__":
    run_all_ig()
