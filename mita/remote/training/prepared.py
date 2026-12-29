"""Validation of prepared run files before training starts (stdlib only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mita.remote import checkpoints, common
from mita.remote.run_paths import run_paths


def validate_prepared(repo_root: str | Path, run_id: str) -> tuple[dict[str, Any] | None, str | None]:
    rp = run_paths(repo_root, run_id)
    if not rp.run_json.is_file():
        return None, f"run.json missing: {rp.run_json}"
    try:
        run_doc = common.read_json(rp.run_json)
    except Exception as exc:
        return None, str(exc)
    if not isinstance(run_doc, dict):
        return None, "run.json is not an object"
    for key in ("steps", "save_steps", "eval_steps", "logging_steps"):
        value = run_doc.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            return None, f"run.json has invalid {key}: {value!r}"
    expected = checkpoints.expected_checkpoint_steps(run_doc["steps"], run_doc["save_steps"])
    if "expected_checkpoints" in run_doc and run_doc["expected_checkpoints"] != expected:
        return None, "run.json expected_checkpoints do not match steps/save_steps"
    for name, path in (("config.json", rp.config_json), ("data_config.json", rp.data_config_json)):
        if not path.is_file():
            return None, f"{name} missing: {path}"
    if not rp.preflight_json.is_file():
        return None, f"preflight.json missing: {rp.preflight_json}"
    try:
        preflight = common.read_json(rp.preflight_json)
    except Exception as exc:
        return None, f"cannot read preflight.json: {exc}"
    if not isinstance(preflight, dict) or preflight.get("ok") is not True:
        return None, "preflight.json is not ok"
    checks = preflight.get("checks")
    if not isinstance(checks, list):
        return None, "preflight.json has no checks list"
    failed = [
        str(row.get("id"))
        for row in checks
        if not isinstance(row, dict) or row.get("status") != "pass"
    ]
    if failed:
        return None, f"preflight checks failed: {', '.join(failed)}"
    return run_doc, None


def checkpoint_records(repo_root: str | Path, train_dir: str | Path) -> list[dict[str, Any]]:
    repo = Path(repo_root).resolve()
    records: list[dict[str, Any]] = []
    for item in checkpoints.discover_checkpoints(train_dir):
        path = Path(item["path"])
        try:
            rel = path.resolve().relative_to(repo).as_posix()
        except ValueError:
            rel = path.as_posix()
        records.append(
            {
                "step": item["step"],
                "path": rel,
                "files": item["files"],
                "bytes": item["bytes"],
                "complete": item["complete"],
                "reason": item["reason"],
            }
        )
    return records
