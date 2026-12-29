"""Server-side train preflight checks under the vendor Python (stdlib at import time)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mita import paths as project_paths
from mita.remote import checkpoints, common
from mita.remote.training import config as config_mod
from mita.remote.training import data, model_checks, scheduler

SCHEMA_VERSION = 1
REPORT_KIND = "remote_train_preflight"


def _row(check_id: str, ok: bool, detail: str, data: Any = None) -> dict[str, Any]:
    row: dict[str, Any] = {"id": check_id, "status": "pass" if ok else "fail", "detail": detail}
    if data is not None:
        row["data"] = data
    return row


def check_config_keys(raw: Any, fields: tuple[str, ...] | list[str]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {"ok": False, "dropped": [], "missing": [], "error": "config must be a JSON object"}
    field_set = set(fields)
    raw_keys = set(raw)
    dropped = sorted(raw_keys - field_set)
    missing = sorted(field_set - raw_keys - config_mod.OPTIONAL_TRAINING_KEYS)
    return {
        "ok": not dropped and not missing,
        "dropped": dropped,
        "missing": missing,
        "keys": len(raw),
        "optional_present": sorted(raw_keys & config_mod.OPTIONAL_TRAINING_KEYS),
    }


def run_config_check(cfg_path: Path, repo_root: Path) -> tuple[list[dict[str, Any]], Any]:
    rows: list[dict[str, Any]] = []
    if not cfg_path.is_file():
        rows.append(_row("config: file exists", False, str(cfg_path)))
        return rows, None
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        rows.append(_row("config: parses as JSON", False, f"{type(exc).__name__}: {exc}"))
        return rows, None
    try:
        training_config_cls = config_mod.training_config_class(repo_root)
    except Exception as exc:
        rows.append(_row("config: vendor TrainingConfig import", False, f"{type(exc).__name__}: {exc}"))
        return rows, None
    fields = tuple(training_config_cls.__annotations__)
    key_check = check_config_keys(raw, fields)
    rows.append(
        _row(
            "config: no unknown key dropped by TrainingConfig",
            not key_check["dropped"],
            f"{key_check.get('keys', 0)} keys"
            + (f"; DROPPED: {key_check['dropped']}" if key_check["dropped"] else ""),
            {"dropped": key_check["dropped"], "optional_present": key_check["optional_present"]},
        )
    )
    rows.append(
        _row(
            "config: no dataclass key missing (no silent default)",
            not key_check["missing"],
            "all keys present" if not key_check["missing"] else f"MISSING: {key_check['missing']}",
            {"missing": key_check["missing"]},
        )
    )
    if key_check["dropped"] or key_check["missing"]:
        return rows, None
    contract_problems = config_mod.validate_config_doc(raw, repo_root=repo_root, fields=fields)
    rows.append(
        _row(
            "config: values match the training contract",
            not contract_problems,
            "contract ok" if not contract_problems else "; ".join(contract_problems),
            {"problems": contract_problems},
        )
    )
    try:
        cfg = training_config_cls.from_json(str(cfg_path))
    except Exception as exc:
        rows.append(_row("config: TrainingConfig.from_json", False, f"{type(exc).__name__}: {exc}"))
        return rows, None
    mismatched = []
    for key in raw:
        if key not in training_config_cls.__annotations__:
            continue
        got = getattr(cfg, key)
        try:
            same = config_mod.canonical_json(got) == config_mod.canonical_json(raw[key])
        except (TypeError, ValueError):
            same = got == raw[key]
        if not same:
            mismatched.append(f"{key}: raw {raw[key]!r} != loaded {got!r}")
    rows.append(
        _row(
            "config: TrainingConfig roundtrip equals raw JSON",
            not mismatched,
            "all fields match" if not mismatched else "; ".join(mismatched),
            {"mismatched": mismatched},
        )
    )
    switch_problems = []
    if cfg.use_lora is not True:
        switch_problems.append(f"use_lora is {cfg.use_lora!r}")
    for name in ("steps", "eval_steps", "save_steps", "logging_steps"):
        if getattr(cfg, name) <= 0:
            switch_problems.append(f"{name} is {getattr(cfg, name)!r}")
    if cfg.keep_last_n_checkpoints != -1:
        switch_problems.append(f"keep_last_n_checkpoints is {cfg.keep_last_n_checkpoints!r} (must be -1)")
    rows.append(
        _row(
            "config: LoRA-only training switches and checkpoint retention",
            not switch_problems,
            "use_lora=true, positive steps/eval/save/logging, keep_last_n_checkpoints=-1"
            if not switch_problems
            else "; ".join(switch_problems),
            {"problems": switch_problems},
        )
    )
    return rows, cfg


def run_scheduler_check(cfg: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    plan = scheduler.scheduler_plan(cfg)
    detail = (
        f"scheduler={plan['actual_scheduler']} steps={plan['steps']} warmup_type={plan['warmup_type']} "
        f"warmup_ratio={plan['warmup_ratio']} effective_warmup={plan['warmup_steps_effective']} "
        f"cosine_horizon={plan['cosine_horizon_steps']}"
        + (f"; problems: {plan['problems']}" if plan["problems"] else "")
    )
    return [_row("scheduler: warmup steps and cosine horizon", bool(plan["ok"]), detail, plan)], plan


def run_checkpoint_check(cfg: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        expected = checkpoints.expected_checkpoint_steps(int(cfg.steps), int(cfg.save_steps))
    except Exception as exc:
        info = {"ok": False, "error": str(exc)}
        return [_row("checkpoints: expected step schedule", False, str(exc), info)], info
    info = {"ok": True, "expected_checkpoints": expected}
    return [
        _row(
            "checkpoints: expected step schedule",
            True,
            f"steps={cfg.steps} save_steps={cfg.save_steps} expected={expected}",
            info,
        )
    ], info


def run_data_path_check(data_config: Path, allowed_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    result = data.validate_data_paths(data_config, allowed_root)
    detail = (
        f"manifests={len(result['manifests'])} rows={result['rows']}"
        + (f"; problems: {result['problems'][:5]}" if result["problems"] else "")
    )
    row = _row(
        "data: config/lists paths exist, inside allowed root, 4 fields per row",
        bool(result["ok"]),
        detail,
        result,
    )
    return [row], result


def run_lora_check(
    cfg: Any, repo_root: Path, checker: Any = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        rows, info = (checker or model_checks.run_lora_check)(cfg, repo_root)
    except Exception as exc:
        error = f"{type(exc).__name__}: {str(exc)[:500]}"
        return [_row(model_checks.LORA_CHECK_ID, False, error)], {"error": error}
    return rows, info


def run_preflight(
    config: str | Path,
    data_config: str | Path,
    *,
    repo_root: str | Path | None = None,
    allowed_root: str | Path | None = None,
    lora_checker: Any = None,
) -> dict[str, Any]:
    """Run every preflight check and return the JSON-serializable report."""
    root = project_paths.repo_root() if repo_root is None else Path(repo_root)
    allowed = root if allowed_root is None else Path(allowed_root)
    cfg_path = Path(config)
    data_path = Path(data_config)
    checks: list[dict[str, Any]] = []
    cfg_rows, cfg = run_config_check(cfg_path, root)
    checks.extend(cfg_rows)
    scheduler_info: dict[str, Any] = {}
    checkpoint_info: dict[str, Any] = {}
    data_info: dict[str, Any] = {}
    lora_info: dict[str, Any] = {}
    if cfg is not None:
        sched_rows, scheduler_info = run_scheduler_check(cfg)
        checks.extend(sched_rows)
        ckpt_rows, checkpoint_info = run_checkpoint_check(cfg)
        checks.extend(ckpt_rows)
    data_rows, data_info = run_data_path_check(data_path, allowed)
    checks.extend(data_rows)
    if cfg is not None:
        lora_rows, lora_info = run_lora_check(cfg, root, lora_checker)
        checks.extend(lora_rows)
    failed = [row for row in checks if row["status"] != "pass"]
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": REPORT_KIND,
        "created": common.now_utc(),
        "ok": not failed,
        "config": str(cfg_path),
        "data_config": str(data_path),
        "repo_root": str(root),
        "allowed_root": str(allowed),
        "checks": checks,
        "summary": {
            "n_checks": len(checks),
            "n_failed": len(failed),
            "failed_ids": [row["id"] for row in failed],
            "scheduler": scheduler_info,
            "checkpoints": checkpoint_info,
            "data": data_info,
            "lora": lora_info,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="training config JSON in the experiment dir")
    parser.add_argument("--data-config", required=True, help="Linux-path data config JSON")
    parser.add_argument("--out", default=None, help="write the JSON report to this path (stdout always receives it)")
    parser.add_argument("--repo-root", default=None, help="server repository root (default: mita.paths.repo_root())")
    parser.add_argument("--allowed-root", default=None, help="allowed root for data paths (default: repo root)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_preflight(args.config, args.data_config, repo_root=args.repo_root, allowed_root=args.allowed_root)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    sys.stdout.write(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8", newline="\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
