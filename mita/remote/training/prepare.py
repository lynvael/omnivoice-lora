"""Server-side run preparation: run.json/config/data files, preflight and disk precheck (stdlib only)."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from mita import paths as project_paths
from mita.remote import checkpoints, common, paths
from mita.remote.run_paths import run_paths
from mita.remote.training import config as config_mod
from mita.remote.training import data, disk

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class PrepareError(common.RemoteError):
    """Invalid prepare request or unsafe server layout."""


def gpu_info() -> list[str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    argv = [exe, "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"]
    try:
        completed = subprocess.run(
            argv, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def run_vendor_preflight(
    repo_root: Path,
    config_path: Path,
    data_config_path: Path,
    preflight_path: Path,
    log_path: Path,
) -> int:
    vendor_python = repo_root / "vendor" / "OmniVoice" / ".venv" / "bin" / "python"
    argv = [
        str(vendor_python), "-m", "mita.remote.training.checks",
        "--config", str(config_path), "--data-config", str(data_config_path),
        "--out", str(preflight_path), "--repo-root", str(repo_root), "--allowed-root", str(repo_root),
    ]
    completed = subprocess.run(
        argv, cwd=str(repo_root), capture_output=True, text=True,
        encoding="utf-8", errors="replace", check=False,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        (completed.stdout or "") + (completed.stderr or ""),
        encoding="utf-8",
        newline="\n",
    )
    return int(completed.returncode)


def check_readiness(
    repo_root: Path,
    run_id: str,
    config_name: str,
    config_sha256: str,
    *,
    disk_free: Any = None,
    include_gpu: bool = False,
) -> dict[str, Any]:
    problems: list[str] = []
    rp = run_paths(repo_root, run_id)
    if not repo_root.is_dir():
        return {"ok": False, "problems": [f"repository root not found: {repo_root}"], "data": None, "disk": None}
    for label, path in (
        ("project venv python", repo_root / ".venv" / "bin" / "python"),
        ("vendor venv python", repo_root / "vendor" / "OmniVoice" / ".venv" / "bin" / "python"),
        ("vendor accelerate", repo_root / "vendor" / "OmniVoice" / ".venv" / "bin" / "accelerate"),
    ):
        if not path.is_file():
            problems.append(f"missing {label}: {path}")

    source_config = repo_root / "configs" / config_name
    doc: dict[str, Any] | None = None
    if not source_config.is_file():
        problems.append(f"server config not found: {source_config}")
    else:
        actual_sha = common.sha256_file(source_config)
        if actual_sha != config_sha256:
            problems.append(
                f"server config sha256 {actual_sha} != expected {config_sha256} for {source_config}"
            )
        try:
            doc = config_mod.validate_config_file(source_config, repo_root=repo_root)
        except Exception as exc:
            problems.append(str(exc))

    data_info: dict[str, Any] | None = None
    try:
        data_info = data.validate_data_sources(repo_root)
    except Exception as exc:
        problems.append(f"data config invalid: {exc}")

    existing = [
        label
        for label, path in (
            ("train", rp.train),
            ("experiment", rp.experiment),
            ("eval", rp.evaluation),
            ("logs", rp.logs),
        )
        if path.exists()
    ]
    if existing:
        problems.append(f"run id {run_id} already exists on server ({', '.join(existing)})")

    precheck: dict[str, Any] | None = None
    expected: list[int] = []
    if doc is not None:
        try:
            expected = checkpoints.expected_checkpoint_steps(int(doc["steps"]), int(doc["save_steps"]))
        except Exception as exc:
            problems.append(str(exc))
        else:
            free = (disk_free or disk.disk_free_bytes)(repo_root)
            precheck = disk.precheck_disk(free, len(expected))
            if not precheck["ok"]:
                problems.append(f"insufficient disk for experiment: {precheck['reason']}")

    payload: dict[str, Any] = {
        "ok": not problems,
        "problems": problems,
        "run_id": run_id,
        "config_name": config_name,
        "config_sha256": config_sha256,
        "data": {"rows": data_info["rows"], "shards": data_info["shards"]} if data_info else None,
        "disk": precheck,
        "checks": {
            "project_venv": (repo_root / ".venv" / "bin" / "python").is_file(),
            "vendor_venv": (repo_root / "vendor" / "OmniVoice" / ".venv" / "bin" / "python").is_file(),
            "config": doc is not None,
            "data": data_info is not None,
            "run_id_free": not existing,
            "disk": bool(precheck and precheck["ok"]),
        },
    }
    if include_gpu:
        payload["gpu"] = gpu_info()
    return payload


def _preflight_summary(preflight_path: Path, rc: int) -> dict[str, Any]:
    if not preflight_path.is_file():
        return {
            "ok": False,
            "exit_code": rc,
            "error": f"preflight did not write {preflight_path.name}",
            "failed_ids": [],
            "n_checks": 0,
        }
    try:
        doc = common.read_json(preflight_path)
    except Exception as exc:
        return {"ok": False, "exit_code": rc, "error": f"cannot parse preflight report: {exc}", "failed_ids": []}
    if not isinstance(doc, dict):
        return {"ok": False, "exit_code": rc, "error": "preflight report is not an object", "failed_ids": []}
    checks = doc.get("checks") if isinstance(doc.get("checks"), list) else []
    failed_ids = [
        row.get("id")
        for row in checks
        if isinstance(row, dict) and row.get("status") != "pass"
    ]
    ok = bool(doc.get("ok")) and not failed_ids and rc == 0
    return {
        "ok": ok,
        "exit_code": rc,
        "created": doc.get("created"),
        "path": preflight_path.name,
        "n_checks": len(checks),
        "n_failed": len(failed_ids),
        "failed_ids": failed_ids,
    }


def prepare_run(
    repo_root: str | Path,
    run_id: str,
    config_name: str,
    config_sha256: str,
    *,
    write: bool = False,
    preflight_runner: Any = None,
    disk_free: Any = None,
) -> dict[str, Any]:
    repo = Path(repo_root)
    paths.validate_run_id(run_id)
    paths.validate_config_name(config_name)
    if not _SHA256_RE.fullmatch(config_sha256 or ""):
        raise PrepareError(f"invalid config sha256: {config_sha256!r}")
    rp = run_paths(repo, run_id)
    plan = check_readiness(
        repo,
        run_id,
        config_name,
        config_sha256,
        disk_free=disk_free,
        include_gpu=not write,
    )
    if not plan["ok"]:
        problems = plan.get("problems") or []
        return {**plan, "mode": "prepare" if write else "check", "error": "; ".join(problems) or "not ready"}
    source_config = repo / "configs" / config_name
    doc = config_mod.validate_config_file(source_config, repo_root=repo)
    steps = int(doc["steps"])
    save_steps = int(doc["save_steps"])
    eval_steps = int(doc["eval_steps"])
    logging_steps = int(doc["logging_steps"])
    expected = checkpoints.expected_checkpoint_steps(steps, save_steps)
    base = {
        "run_id": run_id,
        "config_name": config_name,
        "config_sha256": config_sha256,
        "steps": steps,
        "save_steps": save_steps,
        "eval_steps": eval_steps,
        "logging_steps": logging_steps,
        "expected_checkpoints": expected,
        "data": plan.get("data"),
        "mode": "prepare" if write else "check",
    }
    if not write:
        return {**base, "ok": True, "disk": plan.get("disk"), "gpu": plan.get("gpu", []), "checks": plan.get("checks")}

    experiment_created = False
    train_created = False
    logs_existed = rp.logs.exists()

    def rollback() -> None:
        if train_created:
            shutil.rmtree(rp.train, ignore_errors=True)
        if experiment_created:
            shutil.rmtree(rp.experiment, ignore_errors=True)
        if not logs_existed:
            shutil.rmtree(rp.logs, ignore_errors=True)

    try:
        rp.experiment.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        return {**base, "ok": False, "mode": "prepare", "error": f"experiment dir already exists: {rp.experiment}"}
    experiment_created = True
    try:
        shutil.copyfile(source_config, rp.config_json)
        copied_sha = common.sha256_file(rp.config_json)
        if copied_sha != config_sha256:
            raise PrepareError(f"copied config sha256 {copied_sha} != expected {config_sha256}")
        prepared = data.prepare_linux_data(repo, rp.experiment)
        created_at = common.now_utc()
        run_doc = {
            "schema_version": 1, "run_id": run_id, "created_at": created_at,
            "config": {"name": config_name, "sha256": config_sha256},
            "steps": steps, "save_steps": save_steps, "eval_steps": eval_steps, "logging_steps": logging_steps,
            "expected_checkpoints": expected, "data": {"rows": prepared.rows, "shards": prepared.shards},
        }
        common.atomic_write_json(rp.run_json, run_doc)

        preflight_path = rp.preflight_json
        preflight_log = rp.logs / "preflight.log"
        runner = preflight_runner or run_vendor_preflight
        rc = int(runner(repo, rp.config_json, prepared.data_config, preflight_path, preflight_log))
        preflight = _preflight_summary(preflight_path, rc)
        if not preflight["ok"]:
            suffix = f": {', '.join(str(x) for x in preflight['failed_ids'])}" if preflight["failed_ids"] else ""
            error = preflight.get("error") or f"preflight failed (exit {rc}){suffix}"
            rollback()
            return {**base, "ok": False, "created_at": created_at, "preflight": preflight, "error": error}

        free = (disk_free or disk.disk_free_bytes)(repo)
        precheck = disk.precheck_disk(free, len(expected))
        if not precheck["ok"]:
            rollback()
            return {
                **base, "ok": False, "created_at": created_at, "preflight": preflight,
                "disk_precheck": precheck, "error": f"insufficient disk for experiment: {precheck['reason']}",
            }
        try:
            rp.train.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            rollback()
            return {
                **base, "ok": False, "created_at": created_at, "preflight": preflight,
                "disk_precheck": precheck, "error": f"train dir already exists: {rp.train}",
            }
        train_created = True
    except BaseException:
        rollback()
        raise
    return {
        **base, "ok": True, "created_at": created_at,
        "data": {"rows": prepared.rows, "shards": prepared.shards},
        "preflight": preflight, "disk_precheck": precheck,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--write", action="store_true", help="prepare dirs/files (default: read-only check)")
    return parser


def run_cli(argv: list[str]) -> tuple[int, dict[str, Any]]:
    args = build_parser().parse_args(argv)
    repo = Path(args.repo_root) if args.repo_root else Path(project_paths.repo_root())
    try:
        payload = prepare_run(
            repo,
            args.run_id,
            args.config_name,
            args.config_sha256,
            write=args.write,
        )
    except Exception as exc:
        return 1, {"ok": False, "error": str(exc)}
    return 0, payload


def main(argv: list[str] | None = None) -> int:
    code, payload = run_cli(sys.argv[1:] if argv is None else argv)
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
