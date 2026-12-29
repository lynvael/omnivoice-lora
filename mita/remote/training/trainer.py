"""Detached server-side training worker CLI (locks via jobs.run_worker, execution in worker)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from mita import paths as project_paths
from mita.remote import common, jobs, paths
from mita.remote.run_paths import run_paths
from mita.remote.training import worker
from mita.remote.training.worker import build_train_argv, execute_training, result_doc

__all__ = ["build_train_argv", "execute_training", "main", "run_trainer", "worker_env"]
EVIDENCE_NAME = ".train.evidence.json"


def worker_env(repo_root: str | Path) -> dict[str, str]:
    return worker.worker_env(repo_root)


def _execute_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="training worker inner execution")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--evidence", required=True)
    args = parser.parse_args(argv)
    evidence_path = Path(args.evidence)
    try:
        result = worker.execute_training(Path(args.repo_root), args.run_id)
    except Exception as exc:
        now = common.now_utc()
        result = result_doc("error", None, now, now, [], [], f"worker exception: {exc}")
    common.atomic_write_json(evidence_path, result)
    return 0 if result["status"] == "ok" else 1


def run_trainer(repo_root: str | Path, run_id: str, *, env: dict[str, str] | None = None) -> dict[str, Any]:
    repo = Path(repo_root)
    paths.validate_run_id(run_id)
    rp = run_paths(repo, run_id)
    result_file = rp.train_result_json
    evidence_path = rp.experiment / EVIDENCE_NAME
    run_env = env if env is not None else worker_env(repo)
    command = [
        sys.executable,
        "-m",
        "mita.remote.training.trainer",
        "--execute",
        "--repo-root",
        str(repo),
        "--run-id",
        run_id,
        "--evidence",
        str(evidence_path),
    ]
    worker_doc = jobs.run_worker(repo, run_id, "train", result_file, command, cwd=repo, env=run_env)
    if worker_doc.get("status") == "lock_busy":
        return worker_doc
    evidence: dict[str, Any] | None = None
    if evidence_path.is_file():
        try:
            loaded = common.read_json(evidence_path)
            if isinstance(loaded, dict):
                evidence = loaded
        except Exception:
            evidence = None
        try:
            evidence_path.unlink()
        except OSError:
            pass
    if evidence is None:
        evidence = result_doc(
            "error",
            None,
            worker_doc.get("started_at") or common.now_utc(),
            worker_doc.get("finished_at") or common.now_utc(),
            [],
            [],
            f"trainer worker produced no evidence (exit {worker_doc.get('exit_code')})",
        )
    return write_train_result(
        result_file,
        run_id,
        evidence,
        started_at=worker_doc.get("started_at"),
        finished_at=worker_doc.get("finished_at"),
    )


def write_train_result(
    result_file: Path,
    run_id: str,
    evidence: dict[str, Any],
    *,
    started_at: str | None = None,
    finished_at: str | None = None,
) -> dict[str, Any]:
    extra = {
        "run_id": run_id,
        "kind": "train",
        "checkpoints": evidence.get("checkpoints") or [],
        "expected_steps": evidence.get("expected_steps") or [],
        "problems": evidence.get("problems") or [],
    }
    return jobs.write_result(
        result_file,
        status=str(evidence.get("status") or "error"),
        exit_code=evidence.get("exit_code"),
        started_at=str(evidence.get("started_at") or started_at or common.now_utc()),
        finished_at=str(evidence.get("finished_at") or finished_at or common.now_utc()),
        error=evidence.get("error"),
        extra=extra,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--execute", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--evidence", default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else argv
    if "--execute" in raw:
        return _execute_main(raw)
    args = build_parser().parse_args(raw)
    repo = Path(args.repo_root) if args.repo_root else Path(project_paths.repo_root())
    result = run_trainer(repo, args.run_id)
    return 0 if result.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
