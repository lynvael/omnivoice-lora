"""Shared helpers for the audit experiment suites (worker subprocess + run targets)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from mita import paths
from mita.audit.config import load_config
from mita.audit.inventory import display_path, resolve_repo_path
from mita.audit.schema import json_dumps_line, utc_compact, validate_safe_id

ROOT = paths.repo_root()

DEFAULT_MODEL_PATH = "models"

OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
}


class TargetError(Exception):
    """Invalid or conflicting suite target directory."""


def stderr_tail(data: bytes | str | None, max_chars: int = 4000) -> str:
    if data is None:
        return ""
    text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    return text[-max_chars:]


def run_worker_jsonl(
    cmd: list[str],
    requests: list[dict[str, Any]],
    *,
    timeout: int,
    cwd: Path = ROOT,
) -> dict[str, Any]:
    """Run a JSONL stdin/stdout worker; return parsed responses keyed by id."""
    if not Path(cmd[0]).is_file():
        return {
            "responses": {},
            "error": f"worker python not found: {display_path(Path(cmd[0]))}",
            "returncode": None,
            "stderr_tail": "",
            "parse_errors": [],
        }
    payload = "".join(json_dumps_line(request) + "\n" for request in requests).encode("utf-8")
    env = os.environ.copy()
    env.update(OFFLINE_ENV)
    try:
        proc = subprocess.run(
            cmd,
            input=payload,
            capture_output=True,
            cwd=str(cwd),
            env=env,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "responses": {},
            "error": f"worker timed out after {timeout}s",
            "returncode": None,
            "stderr_tail": stderr_tail(exc.stderr),
            "parse_errors": [],
        }
    except OSError as exc:
        return {
            "responses": {},
            "error": f"{type(exc).__name__}: {exc}",
            "returncode": None,
            "stderr_tail": "",
            "parse_errors": [],
        }
    stdout = proc.stdout.decode("utf-8", errors="replace") if proc.stdout else ""
    stderr = proc.stderr.decode("utf-8", errors="replace") if proc.stderr else ""
    responses: dict[str, dict[str, Any]] = {}
    parse_errors: list[str] = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            parse_errors.append(f"{exc}: {line[:200]}")
            continue
        if not isinstance(obj, dict):
            parse_errors.append(f"non-object output line: {line[:200]}")
            continue
        request_id = obj.get("id")
        if isinstance(request_id, str) and request_id:
            responses[request_id] = obj
        else:
            parse_errors.append(f"output line without id: {line[:200]}")
    error = None
    if proc.returncode != 0:
        error = f"worker exited with code {proc.returncode}"
    if parse_errors:
        prefix = f"{error}; " if error else ""
        error = f"{prefix}{len(parse_errors)} unparsable output line(s)"
    return {
        "responses": responses,
        "error": error,
        "returncode": proc.returncode,
        "stderr_tail": stderr_tail(stderr),
        "parse_errors": parse_errors[:5],
    }


def resolve_runs_dir(runs_dir_override: str | Path | None) -> Path:
    if runs_dir_override is not None:
        return resolve_repo_path(runs_dir_override)
    return resolve_repo_path(load_config()["runs_dir"])


def resolve_model_path(value: str | Path) -> Path:
    """Resolve a suite model path; the historical 'models' default maps to the current build."""
    if str(value) == DEFAULT_MODEL_PATH:
        return paths.current_full_model_dir()
    return resolve_repo_path(value)


def next_run_id(runs_dir: Path, slug: str) -> str:
    base = f"{utc_compact()}-{slug}"
    candidate = base
    counter = 2
    while (runs_dir / candidate).exists():
        candidate = f"{base}-{counter}"
        counter += 1
    return candidate


def resolve_target(
    *,
    runs_dir: Path,
    suite_dir_name: str,
    slug: str,
    run_id: str | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve the target run/suite directory without creating anything."""
    if run_id is not None and out_dir is not None:
        raise TargetError("--run and --out are mutually exclusive")
    if run_id is not None:
        try:
            validate_safe_id(run_id, "run_id")
        except ValueError as exc:
            raise TargetError(str(exc)) from exc
        run_dir = runs_dir / run_id
        if not run_dir.is_dir() or not (run_dir / "run.json").is_file():
            raise TargetError(f"existing run not found or lacks run.json: {run_dir}")
        suite_dir = run_dir / suite_dir_name
        if suite_dir.exists():
            raise TargetError(f"suite directory already exists, refusing to overwrite: {suite_dir}")
        return {"mode": "attach", "run_id": run_id, "run_dir": run_dir, "suite_dir": suite_dir}
    if out_dir is not None:
        run_dir = resolve_repo_path(out_dir)
        if run_dir.exists():
            raise TargetError(f"output directory already exists, refusing to overwrite: {run_dir}")
        if not run_dir.name:
            raise TargetError("invalid --out directory")
        suite_dir = run_dir / suite_dir_name
        return {"mode": "standalone_out", "run_id": run_dir.name, "run_dir": run_dir, "suite_dir": suite_dir}
    candidate = next_run_id(runs_dir, slug)
    run_dir = runs_dir / candidate
    suite_dir = run_dir / suite_dir_name
    return {"mode": "standalone", "run_id": candidate, "run_dir": run_dir, "suite_dir": suite_dir}
