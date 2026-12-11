"""Shared SHA-256, JSON, CSV, and scenario-index I/O utilities."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .paths import DATA_DIR

PathLike = Union[str, Path]


def sha256_file(path: PathLike) -> str:
    """Compute hex SHA-256 digest of a file in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: PathLike, *, encoding: str = "utf-8-sig") -> Any:
    """Read and parse a JSON file."""
    return json.loads(Path(path).read_text(encoding=encoding))


def parse_bool(value: Any, *, allow_empty_false: bool = False) -> bool:
    """Parse boolean strings/scalars consistently across evaluators and CLI tools."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"} or (allow_empty_false and text == ""):
        return False
    raise ValueError(f"无法解析布尔值 {value!r}")


def write_json_atomic(
    path: PathLike,
    payload: Any,
    *,
    indent: int = 2,
    allow_nan: bool = False,
) -> Path:
    """Atomically write JSON via a PID-scoped temporary file with Windows lock retries."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    serialized = json.dumps(payload, ensure_ascii=False, indent=indent, allow_nan=allow_nan) + "\n"
    for attempt in range(3):
        try:
            tmp_path.write_text(serialized, encoding="utf-8")
            os.replace(tmp_path, target)
            return target
        except (PermissionError, OSError):
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if attempt == 2:
                raise
            time.sleep(0.05)
    return target


def read_csv_rows(path: PathLike) -> List[Dict[str, str]]:
    """Read all rows from a UTF-8 CSV file as a list of dicts."""
    target = Path(path)
    if not target.is_file():
        return []
    with target.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(
    path: PathLike,
    rows: Sequence[Mapping[str, Any]],
    *,
    fieldnames: Optional[Sequence[str]] = None,
    sort_fields: bool = False,
) -> None:
    """Write rows to a UTF-8-SIG CSV file."""
    if not rows and not fieldnames:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames:
        cols = list(fieldnames)
    elif sort_fields:
        cols = sorted(set().union(*(row.keys() for row in rows)))
    else:
        cols = list(dict.fromkeys(k for row in rows for k in row))
    tmp_path = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    for attempt in range(3):
        try:
            with tmp_path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=cols)
                writer.writeheader()
                writer.writerows(rows)
            os.replace(tmp_path, target)
            return
        except (PermissionError, OSError):
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if attempt == 2:
                raise
            time.sleep(0.05)


def load_scenario_index(
    dataset_dir: Optional[PathLike] = None,
    *,
    validate_hashes: bool = True,
) -> Tuple[Dict[str, Any], str]:
    """Load ``scenario_index.json`` and optionally verify scenario file SHA-256."""
    base = Path(dataset_dir) if dataset_dir else (DATA_DIR / "dynamic_scenarios")
    index_path = base / "scenario_index.json"
    index_data = read_json(index_path)
    index_hash = sha256_file(index_path)
    if validate_hashes:
        for row in index_data.get("scenarios", []):
            scenario_path = (base / row["relative_path"]).resolve()
            if not scenario_path.is_file():
                raise FileNotFoundError(f"Scenario file missing: {scenario_path}")
            if sha256_file(scenario_path) != row["sha256"]:
                raise ValueError(f"Scenario SHA-256 mismatch: {row.get('scenario_id')} ({scenario_path})")
    return index_data, index_hash
