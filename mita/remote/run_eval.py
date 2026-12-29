"""Evaluate checkpoints of a trained run on the server (dry-run by default).

Local CLI::

    python -m mita.remote.run_eval RUN_ID [--host HOST] [--root ROOT] [--write]

Dry-run reads the run metadata/config/train result/checkpoints and eval preflight over
ssh (read-only) and prints the plan. ``--write`` launches the detached server worker
``mita.remote.evaluation.worker`` under the GPU/eval job locks; metrics are written to
``artifacts/runs/experiments/<run-id>/report/`` and ``eval.result.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from mita.remote import jobs, paths, transport
from mita.remote.common import RemoteError

INSPECT_TIMEOUT = 60.0
LAUNCH_TIMEOUT = 30.0


def _parse_json_stdout(text: str) -> Any:
    stripped = text.strip()
    if not stripped:
        raise RemoteError("server inspection returned empty output")
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as first_exc:
        lines = [line for line in stripped.splitlines() if line.strip()]
        if lines:
            try:
                return json.loads(lines[-1])
            except json.JSONDecodeError:
                pass
        raise RemoteError(f"server inspection returned non-JSON output: {stripped[:200]!r}") from first_exc


def inspect_remote(
    host: str,
    layout: paths.ServerLayout,
    run_id: str,
    *,
    runner: transport.Runner | None = None,
) -> dict[str, Any]:
    argv = transport.python_module_ssh_argv(
        host,
        layout,
        layout.project_python,
        "mita.remote.evaluation.worker",
        ["--inspect", "--repo-root", layout.project.as_posix(), "--run-id", run_id],
        connect_timeout=10,
    )
    result = transport.run(argv, timeout=INSPECT_TIMEOUT, runner=runner)
    if not result.ok:
        detail = (result.stderr or result.stdout or f"exit code {result.returncode}").strip()
        raise RemoteError(f"server inspection failed: {detail}")
    payload = _parse_json_stdout(result.stdout)
    if not isinstance(payload, dict):
        raise RemoteError("server inspection returned a non-object JSON value")
    return payload


def launch_env(layout: paths.ServerLayout) -> dict[str, str]:
    env = transport.isolation_env(layout)
    env["PYTHONPATH"] = layout.project.as_posix()
    return env


def format_plan(plan: dict[str, Any]) -> str:
    lines = [
        f"=== run_eval {plan['run_id']} (DRY-RUN; pass --write to launch the eval worker) ===",
        f"repo_root: {plan['repo_root']}",
        f"steps: {', '.join(str(step) for step in plan['steps'])}",
        f"phrases: {plan['phrases']} (sha256 {plan['phrases_sha256']}, {len(plan['phrases_ids'])} phrases)",
        f"base_model: {plan['base_model']} ({plan['base_model_source']})",
        f"interpreters: {json.dumps(plan['interpreters'], ensure_ascii=False)}",
    ]
    preflight = plan.get("preflight") or {}
    lines.append(f"preflight: {'OK' if preflight.get('ok') else 'FAILED'}")
    for problem in preflight.get("problems") or []:
        lines.append(f"  preflight problem: {problem}")
    plan_paths = plan.get("paths") or {}
    lines.append("")
    lines.append("paths:")
    for key in (
        "eval_base",
        "run_eval_audio_root",
        "run_eval_results_dir",
        "measure_root",
        "logs_root",
        "quarantine_root",
        "report_dir",
        "eval_result",
        "eval_log",
    ):
        lines.append(f"  {key}: {plan_paths.get(key)}")
    lines.append("")
    for step in plan.get("steps_plan") or []:
        lines.append(
            f"[plan] step={step['step']} variant={step['variant']} checkpoint={step['checkpoint_status']}"
            + (f" ({step['checkpoint_reason']})" if step.get("checkpoint_reason") else "")
        )
        if step["checkpoint_status"] != "complete":
            lines.append("  skipped: checkpoint not complete")
            continue
        lines.append(f"  run_eval result -> {step['result_path']} (audio {step['audio_dir']})")
        lines.append(f"    log -> {step['logs']['run_eval']}")
        lines.append(f"  measure -> {step['measure_dir']}")
        lines.append(f"    log -> {step['logs']['measure']}")
    lines.append("")
    lines.append("DRY RUN: nothing written.")
    return "\n".join(lines)


def launch_worker(
    host: str,
    layout: paths.ServerLayout,
    run_id: str,
    *,
    runner: transport.Runner | None = None,
) -> transport.CommandResult:
    argv = [
        layout.project_python.as_posix(),
        "-m",
        "mita.remote.evaluation.worker",
        "--repo-root",
        layout.project.as_posix(),
        "--run-id",
        run_id,
    ]
    return jobs.launch_job(
        host,
        layout,
        run_id,
        "eval",
        argv,
        env=launch_env(layout),
        timeout=LAUNCH_TIMEOUT,
        runner=runner,
    )


def format_launch(host: str, layout: paths.ServerLayout, run_id: str, pid: str) -> str:
    log_path = paths.logs_dir(layout, run_id) / "eval.log"
    pid_path = log_path.with_name("eval.pid")
    result_path = paths.experiment_dir(layout, run_id) / paths.EVAL_RESULT_JSON
    report_dir = paths.report_dir(layout, run_id)
    monitor = f"ssh {host} 'tail -n 80 {log_path.as_posix()}'"
    lines = [
        f"eval worker launched for {run_id} (pid {pid or '?'})",
        f"run_id: {run_id}",
        f"eval_log: {log_path.as_posix()}",
        f"pid_file: {pid_path.as_posix()}",
        f"eval_result: {result_path.as_posix()}",
        f"report_dir: {report_dir.as_posix()}",
        f"monitor: {monitor}",
    ]
    return "\n".join(lines)


def run_dry(host: str, layout: paths.ServerLayout, run_id: str, *, runner: transport.Runner | None) -> int:
    payload = inspect_remote(host, layout, run_id, runner=runner)
    error = payload.get("error")
    plan = payload.get("plan")
    if error or not isinstance(plan, dict):
        print(f"error: {error or 'server inspection returned no plan'}", file=sys.stderr)
        return 2
    print(format_plan(plan))
    return 0 if payload.get("ok") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_id", help="experiment run id (e.g. v2_base-2400-20261229T120000Z)")
    parser.add_argument("--host", default=paths.DEFAULT_HOST, help="server ssh host (default work-ai)")
    parser.add_argument("--root", default=str(paths.DEFAULT_ROOT), help="server root (default /deploy/train)")
    parser.add_argument("--write", action="store_true", help="launch the detached eval worker")
    return parser


def main(argv: list[str] | None = None, *, runner: transport.Runner | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_id = paths.validate_run_id(args.run_id)
        host = paths.validate_host(args.host)
        layout = paths.server_layout(args.root)
    except paths.PathError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        if not args.write:
            return run_dry(host, layout, run_id, runner=runner)
        result = launch_worker(host, layout, run_id, runner=runner)
        if not result.ok:
            detail = (result.stderr or result.stdout or f"exit code {result.returncode}").strip()
            print(f"error: failed to launch eval worker: {detail}", file=sys.stderr)
            return 1
        pid = result.stdout.strip().splitlines()[0].strip() if result.stdout.strip() else ""
        print(format_launch(host, layout, run_id, pid))
        return 0
    except RemoteError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
