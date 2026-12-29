"""Detached server-side evaluation worker loop."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mita.remote import common, jobs, paths
from mita.remote.common import RemoteError
from mita.remote.evaluation import plan, protocol, report, results


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def inspect_run(repo_root: Path, run_id: str) -> dict[str, Any]:
    """Read-only plan inspection used by the local dry-run CLI."""
    try:
        eval_plan = plan.build_plan(repo_root, run_id)
    except Exception as exc:  # noqa: BLE001 - inspection always returns JSON
        return {"ok": False, "error": _error_text(exc), "plan": None}
    payload: dict[str, Any] = {"plan": plan.plan_to_dict(eval_plan), "checkpoint_problems": []}
    checkpoint_problems = plan.checkpoint_problems(eval_plan)
    if checkpoint_problems:
        payload["ok"] = False
        payload["error"] = "expected checkpoints incomplete: " + "; ".join(checkpoint_problems)
        payload["checkpoint_problems"] = checkpoint_problems
        return payload
    payload["ok"] = bool(eval_plan.preflight.get("ok"))
    payload["error"] = None
    return payload


def _hard_failure(repo_root: Path, run_id: str, exc: BaseException) -> tuple[dict[str, Any], int]:
    error = _error_text(exc)
    try:
        paths.validate_run_id(run_id)
        valid = True
    except paths.PathError:
        valid = False
    experiment_dir = repo_root / "artifacts" / "runs" / "experiments" / run_id
    summary = report.minimal_summary(repo_root, run_id, error) if valid else {
        "schema_version": protocol.SCHEMA_VERSION,
        "kind": protocol.SUITE_KIND,
        "created": common.now_utc(),
        "run_id": str(run_id),
        "overall_status": "failed",
        "exit_code": 2,
        "failures": [error],
        "steps": [],
        "quarantine": [],
    }
    if valid and experiment_dir.is_dir():
        try:
            report.write_minimal_report(repo_root, run_id, summary)
        except OSError:
            pass
    return summary, 2


def execute_eval(
    repo_root: Path,
    run_id: str,
    *,
    runner: results.Runner = results.default_runner,
) -> tuple[dict[str, Any], int]:
    """Run (or resume) evaluation for every expected checkpoint and write the report."""
    created = common.now_utc()
    try:
        eval_plan = plan.build_plan(repo_root, run_id)
    except Exception as exc:  # noqa: BLE001 - metadata/train failures become structured results
        return _hard_failure(repo_root, run_id, exc)
    env = results.build_env(eval_plan.repo_root)
    step_records: list[dict[str, Any]] = []
    quarantine_log: list[dict[str, Any]] = []
    failures: list[str] = []
    if not eval_plan.preflight.get("ok"):
        problems = list(eval_plan.preflight.get("problems") or ["preflight failed"])
        for step_plan in eval_plan.steps_plan:
            step_records.append(results.skipped_step(step_plan, "preflight failed"))
        failures = [f"preflight failed: {problem}" for problem in problems]
    elif any(sp.checkpoint.status != "complete" for sp in eval_plan.steps_plan):
        for step_plan in eval_plan.steps_plan:
            if step_plan.checkpoint.status != "complete":
                reason = f"checkpoint {step_plan.checkpoint.status}: {step_plan.checkpoint.reason}"
            else:
                reason = "expected checkpoints incomplete"
            step_records.append(results.skipped_step(step_plan, reason))
        failures = report.collect_failures(step_records)
    else:
        adapter_sha_cache: dict[str, str] = {}
        for step_plan in eval_plan.steps_plan:
            step_records.append(
                results.execute_step(
                    eval_plan,
                    step_plan,
                    env=env,
                    runner=runner,
                    quarantine_log=quarantine_log,
                    adapter_sha_cache=adapter_sha_cache,
                )
            )
        failures = report.collect_failures(step_records)
    summary = report.build_summary(eval_plan, created, step_records, failures, quarantine_log)
    report.write_report(eval_plan, summary)
    return summary, 0 if not failures else 1


def _compact_step(step_rec: dict[str, Any]) -> dict[str, Any]:
    stages = step_rec.get("stages") or {}
    metrics = step_rec.get("metrics") or {}
    errors = [
        f"{name}: {info.get('error')}"
        for name, info in stages.items()
        if isinstance(info, dict) and info.get("error")
    ]
    return {
        "step": step_rec.get("step"),
        "variant": step_rec.get("variant"),
        "checkpoint_status": step_rec.get("checkpoint_status"),
        "run_eval_status": (stages.get("run_eval") or {}).get("status"),
        "measure_status": (stages.get("measure") or {}).get("status"),
        "metrics": metrics,
        "errors": errors,
    }


def run_worker_eval(repo_root: Path, run_id: str) -> int:
    """Top-level detached entry: hold GPU/eval locks via ``jobs.run_worker``."""
    experiment_dir = repo_root / "artifacts" / "runs" / "experiments" / run_id
    result_file = jobs.result_path(experiment_dir, "eval")
    child = [
        sys.executable,
        "-m",
        "mita.remote.evaluation.worker",
        "--repo-root",
        str(repo_root),
        "--run-id",
        run_id,
        "--execute",
    ]
    doc = jobs.run_worker(
        repo_root,
        run_id,
        "eval",
        result_file,
        child,
        cwd=repo_root,
        env=results.build_env(repo_root),
    )
    if doc.get("status") in ("ok", "failed"):
        summary_path = experiment_dir / "report" / "summary.json"
        summary: Any = None
        if summary_path.is_file():
            try:
                summary = common.read_json(summary_path)
            except RemoteError:
                summary = None
        if isinstance(summary, dict):
            doc["overall_status"] = summary.get("overall_status")
            doc["failures"] = summary.get("failures", [])
            doc["report"] = summary.get("report")
            doc["steps"] = [_compact_step(step) for step in summary.get("steps") or []]
            doc["quarantine_count"] = len(summary.get("quarantine") or [])
            if summary.get("overall_status") != "ok":
                doc["status"] = "failed"
                doc["error"] = "; ".join(summary.get("failures") or []) or "evaluation failed"
            elif doc.get("status") == "ok":
                doc["error"] = None
            common.atomic_write_json(result_file, doc)
    print(
        f"eval {run_id}: status={doc.get('status')} "
        f"steps={len(doc.get('steps') or [])} error={doc.get('error')}"
    )
    return 0 if doc.get("status") == "ok" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True, help="server project root")
    parser.add_argument("--run-id", required=True, help="experiment run id")
    parser.add_argument("--inspect", action="store_true", help="print read-only plan JSON")
    parser.add_argument("--execute", action="store_true", help="run evaluation directly (under locks)")
    return parser


def main(argv: list[str] | None = None, *, runner: results.Runner | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root)
    if args.inspect:
        payload = inspect_run(repo_root, args.run_id)
        print(json.dumps(payload, ensure_ascii=False))
        return 0
    if args.execute:
        summary, code = execute_eval(
            repo_root,
            args.run_id,
            runner=runner or results.default_runner,
        )
        print(
            f"eval {args.run_id}: overall={summary.get('overall_status')} "
            f"failures={len(summary.get('failures') or [])}"
        )
        for failure in summary.get("failures") or []:
            print(f"FAIL: {failure}", file=sys.stderr)
        return code
    try:
        return run_worker_eval(repo_root, args.run_id)
    except (RemoteError, paths.PathError, jobs.JobError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
