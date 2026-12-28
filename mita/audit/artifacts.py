"""Run-directory artifacts: atomic writes, JSONL/CSV, run loading and snapshots."""

from __future__ import annotations

import csv
import io
import os
import shutil
from pathlib import Path
from typing import Any

from mita.audit.schema import (
    REVIEW_CSV_COLUMNS,
    json_dumps_line,
    json_dumps_pretty,
    strict_json_loads,
    validate_safe_id,
)

RUN_FILES = {
    "run": "run.json",
    "clips": "clips.jsonl",
    "measurements_technical": "measurements/technical.jsonl",
    "review": "review.csv",
    "decisions": "decisions.jsonl",
    "report": "report.md",
}


class ArtifactError(Exception):
    """Invalid or unwritable run artifact."""


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with open(tmp_path, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def write_json(path: Path, obj: Any) -> None:
    write_bytes_atomic(path, json_dumps_pretty(obj).encode("utf-8"))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    text = "".join(json_dumps_line(row) + "\n" for row in rows)
    write_bytes_atomic(path, text.encode("utf-8"))


def write_text(path: Path, text: str) -> None:
    write_bytes_atomic(path, text.encode("utf-8"))


def read_json(path: Path) -> Any:
    try:
        return strict_json_loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ArtifactError(f"cannot read JSON {path}: {exc}") from exc


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ArtifactError(f"cannot read JSONL {path}: {exc}") from exc
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = strict_json_loads(line)
        except ValueError as exc:
            raise ArtifactError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ArtifactError(f"{path}:{line_no}: expected JSON object")
        rows.append(obj)
    return rows


def guard_csv_formula(value: str) -> str:
    """Prefix spreadsheet-formula-leading strings with an apostrophe."""
    if not value:
        return value
    stripped = value.lstrip(" \t")
    if value[0] in ("=", "+", "-", "@", "\t", "\r", "\n") or (
        stripped and stripped[0] in ("=", "+", "-", "@")
    ):
        return "'" + value
    return value


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return guard_csv_formula(";".join(str(item) for item in value))
    if isinstance(value, (int, float)):
        return repr(value) if isinstance(value, float) else str(value)
    return guard_csv_formula(str(value))


def render_review_csv(rows: list[dict[str, Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, delimiter=",", quotechar='"', quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    writer.writerow(REVIEW_CSV_COLUMNS)
    for row in rows:
        writer.writerow([_csv_cell(row.get(column)) for column in REVIEW_CSV_COLUMNS])
    return buffer.getvalue()


def write_review_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_text(path, render_review_csv(rows))


def create_run_dir(runs_dir: Path, run_id: str) -> Path:
    validate_safe_id(run_id, "run_id")
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = runs_dir / run_id
    try:
        run_dir.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise ArtifactError(f"run already exists, refusing to overwrite: {run_dir}") from exc
    return run_dir


def ensure_empty_decisions(path: Path) -> None:
    """Create an empty journal for a brand-new run; never touch an existing one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "xb") as handle:
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError:
        pass


def load_run(run_dir: Path) -> dict[str, Any]:
    if not run_dir.is_dir():
        raise ArtifactError(f"run directory not found: {run_dir}")
    meta = read_json(run_dir / RUN_FILES["run"])
    if not isinstance(meta, dict):
        raise ArtifactError("run.json must be a JSON object")
    clips_path = run_dir / RUN_FILES["clips"]
    clips = read_jsonl(clips_path)
    clips_by_id: dict[str, dict[str, Any]] = {}
    for index, clip in enumerate(clips, start=1):
        clip_id = clip.get("clip_id")
        if not isinstance(clip_id, str) or not clip_id:
            raise ArtifactError(f"clips.jsonl line {index}: missing clip_id")
        if clip_id in clips_by_id:
            raise ArtifactError(f"clips.jsonl line {index}: duplicate clip_id {clip_id!r}")
        clips_by_id[clip_id] = clip
    return {
        "run_dir": run_dir,
        "meta": meta,
        "clips": clips,
        "clips_by_id": clips_by_id,
    }


def load_measurements_by_key(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    result: dict[str, dict[str, Any]] = {}
    for measurement in read_jsonl(path):
        key = measurement.get("compute_key")
        if isinstance(key, str) and key:
            result[key] = measurement
    return result


def copy_tree_files(source: Path, target: Path) -> None:
    """Copy known run artifacts into an existing snapshot directory."""
    if not target.is_dir():
        raise ArtifactError(f"snapshot directory does not exist: {target}")
    for relative in RUN_FILES.values():
        if relative == RUN_FILES["report"] or relative == RUN_FILES["run"]:
            continue
        src = source / relative
        if not src.is_file():
            continue
        dst = target / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
