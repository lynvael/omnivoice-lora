"""Prepare and launch a detached training job on the server (dry-run unless ``--write``)."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from mita.remote import checkpoints, common, jobs, paths, server_call, transport
from mita.remote.training import config as config_mod

TIMEOUT_PREPARE = 3600.0
TIMEOUT_LAUNCH = 60.0


def build_local_plan(
    config: str | Path,
    *,
    repo_root: str | Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    resolved = paths.resolve_config_path(config, repo=repo_root)
    config_name = paths.validate_config_name(resolved.name)
    config_sha256 = common.sha256_file(resolved)
    doc = config_mod.validate_config_file(resolved, repo_root=repo_root)
    steps = int(doc["steps"])
    save_steps = int(doc["save_steps"])
    eval_steps = int(doc["eval_steps"])
    logging_steps = int(doc["logging_steps"])
    expected = checkpoints.expected_checkpoint_steps(steps, save_steps)
    run_id = paths.new_run_id(resolved, steps, now=now)
    return {
        "config_path": resolved,
        "config_name": config_name,
        "config_sha256": config_sha256,
        "steps": steps,
        "save_steps": save_steps,
        "eval_steps": eval_steps,
        "logging_steps": logging_steps,
        "expected_checkpoints": expected,
        "run_id": run_id,
    }


def build_worker_argv(layout: paths.ServerLayout, run_id: str) -> list[str]:
    return [
        layout.project_python.as_posix(),
        "-m",
        "mita.remote.training.trainer",
        "--repo-root",
        layout.project.as_posix(),
        "--run-id",
        run_id,
    ]


def monitor_command(host: str, log_path: str) -> str:
    return f"ssh {host} 'tail -f {log_path}'"


def _gb(value: Any) -> str:
    return f"{float(value or 0) / common.GB:.1f} GB"


def _print_plan(
    plan: dict[str, Any],
    layout: paths.ServerLayout,
    payload: dict[str, Any],
    *,
    write: bool,
    out: TextIO,
) -> None:
    run_id = plan["run_id"]
    mode = "WRITE" if write else "DRY-RUN"
    print(f"=== train {run_id} ({mode}) ===", file=out)
    print(f"config: {plan['config_name']} ({plan['config_path']})", file=out)
    print(f"config sha256: {plan['config_sha256']}", file=out)
    print(
        f"steps={plan['steps']} save_steps={plan['save_steps']} eval_steps={plan['eval_steps']} "
        f"logging_steps={plan['logging_steps']}",
        file=out,
    )
    print(f"expected checkpoints: {plan['expected_checkpoints']}", file=out)
    data = payload.get("data") or {}
    if data:
        print(f"data: rows={data.get('rows')} shards={data.get('shards')}", file=out)
    disk = payload.get("disk_precheck") or payload.get("disk")
    if isinstance(disk, dict):
        print(
            f"disk: free={_gb(disk.get('free_bytes'))} forecast={_gb(disk.get('forecast_bytes'))} "
            f"projected_free={_gb(disk.get('projected_free_bytes'))} ok={disk.get('ok')}",
            file=out,
        )
        if disk.get("reason"):
            print(f"  disk problem: {disk['reason']}", file=out)
    gpu = payload.get("gpu")
    if isinstance(gpu, list) and gpu:
        print("gpu:", file=out)
        for row in gpu:
            print(f"  {row}", file=out)
    print(f"experiment dir: {paths.experiment_dir(layout, run_id)}", file=out)
    print(f"train dir:      {paths.train_dir(layout, run_id)}", file=out)
    log_path = jobs.job_log_path(layout, run_id, "train")
    print(f"result file:    {paths.experiment_dir(layout, run_id) / paths.TRAIN_RESULT_JSON}", file=out)
    print(f"train log:      {log_path}", file=out)
    problems = payload.get("problems") or []
    for problem in problems:
        print(f"  BLOCKED: {problem}", file=out)
    if write and payload.get("ok"):
        print(f"launched pid:   {payload.get('pid')}", file=out)
        print(f"monitor:        {monitor_command(payload['host'], log_path.as_posix())}", file=out)


def cmd_train(
    config: str | Path,
    host: str = paths.DEFAULT_HOST,
    root: str = str(paths.DEFAULT_ROOT),
    *,
    write: bool = False,
    runner: transport.Runner | None = None,
    out: TextIO = sys.stdout,
    repo_root: str | Path | None = None,
    now: datetime | None = None,
) -> int:
    try:
        plan = build_local_plan(config, repo_root=repo_root, now=now)
        layout = paths.server_layout(paths.normalize_root(root))
        paths.validate_host(host)
    except (paths.PathError, config_mod.ConfigError, common.RemoteError, ValueError) as exc:
        print(f"ERROR: {exc}", file=out)
        return 1
    args = [
        "--run-id",
        plan["run_id"],
        "--config-name",
        plan["config_name"],
        "--config-sha256",
        plan["config_sha256"],
    ]
    if write:
        args.append("--write")
    try:
        payload = server_call.call_server(
            host,
            root,
            "mita.remote.training.prepare",
            args,
            runner=runner,
            timeout=TIMEOUT_PREPARE,
        )
    except (server_call.ServerCallError, common.RemoteError) as exc:
        print(f"ERROR: {exc}", file=out)
        return 1
    if not payload.get("ok"):
        _print_plan(plan, layout, payload, write=write, out=out)
        if payload.get("error"):
            print(f"  ERROR: {payload['error']}", file=out)
        print("prepare/readiness failed; nothing launched", file=out)
        return 1
    if not write:
        _print_plan(plan, layout, payload, write=False, out=out)
        print("DRY RUN: nothing written or launched. Re-run with --write to prepare and launch training.", file=out)
        return 0
    try:
        launch = jobs.launch_job(
            host,
            layout,
            plan["run_id"],
            "train",
            build_worker_argv(layout, plan["run_id"]),
            env=transport.isolation_env(layout),
            runner=runner,
            timeout=TIMEOUT_LAUNCH,
        )
    except Exception as exc:
        print(f"ERROR: launch failed: {exc}", file=out)
        return 1
    if not launch.ok:
        detail = launch.stderr.strip() or launch.stdout.strip() or f"exit {launch.returncode}"
        print(f"ERROR: launch failed: {detail}", file=out)
        return 1
    payload = {**payload, "pid": launch.stdout.strip(), "host": host}
    _print_plan(plan, layout, payload, write=True, out=out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="training config filename/path (e.g. configs/train_config_mita_v2_base.json)")
    parser.add_argument("--host", default=paths.DEFAULT_HOST)
    parser.add_argument("--root", default=str(paths.DEFAULT_ROOT))
    parser.add_argument("--write", action="store_true", help="prepare on server and launch detached training")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return cmd_train(args.config, args.host, args.root, write=bool(args.write))


if __name__ == "__main__":
    sys.exit(main())
