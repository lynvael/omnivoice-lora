"""Pull report, checkpoints or both from the server with staged verification (dry-run unless --write)."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from mita import paths as project_paths
from mita.remote import common, paths, server_call, transport
from mita.remote.pull_sync import execute_pull, plan_pull

TIMEOUT_MANIFEST = 3600.0
SELECTIONS = {
    "report": (True, True, False),
    "checkpoints": (False, False, True),
    "both": (True, True, True),
}


def parse_steps_arg(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    if not str(raw).strip():
        raise ValueError("--steps must be a comma-separated list of positive integers")
    steps: set[int] = set()
    for token in str(raw).split(","):
        token = token.strip()
        if not token:
            continue
        try:
            step = int(token)
        except ValueError as exc:
            raise ValueError(f"invalid step {token!r}") from exc
        if step <= 0:
            raise ValueError(f"step must be positive, got {step}")
        steps.add(step)
    if not steps:
        raise ValueError("--steps produced no steps")
    return sorted(steps)


def normalize_steps(steps: str | list[int] | tuple[int, ...] | None) -> list[int] | None:
    if steps is None or isinstance(steps, str):
        return parse_steps_arg(steps)
    if not isinstance(steps, (list, tuple)) or not steps:
        raise ValueError("--steps must be a non-empty list of positive integers")
    result: set[int] = set()
    for step in steps:
        if not isinstance(step, int) or isinstance(step, bool) or step <= 0:
            raise ValueError(f"step must be positive, got {step!r}")
        result.add(step)
    return sorted(result)


def select_groups(report: bool, checkpoints: bool, both: bool) -> str:
    chosen = [name for name, flag in (("report", report), ("checkpoints", checkpoints), ("both", both)) if flag]
    if len(chosen) > 1:
        raise ValueError("--report, --checkpoints and --both are mutually exclusive")
    return chosen[0] if chosen else "report"


def _gb(value: Any) -> str:
    return f"{float(value or 0) / common.GB:.1f} GB"


def _fmt_pull_plan(
    plan: dict[str, Any],
    *,
    selection: str,
    diagnostics: dict[str, Any],
    out: TextIO,
    write: bool,
) -> None:
    mode = "WRITE" if write else "DRY-RUN"
    print(f"=== pull {plan['run_id']} ({mode}) ===", file=out)
    print(
        f"selection: {selection}  local root: {plan['local_root']}  manifest sha256: {plan['manifest_sha256']}",
        file=out,
    )
    print(
        f"groups: {len(plan['groups'])}, files: {plan['total_files']}, total: {_gb(plan['total_bytes'])}, "
        f"to download: {plan['download_files']} files / {_gb(plan['download_bytes'])}",
        file=out,
    )
    for group in plan["groups"]:
        print(
            f"  [{group['status']:<8}] {group['key']:<16} files={group['files']:<4} bytes={_gb(group['bytes'])} "
            f"missing={group['missing']} mismatch={group['mismatched']} "
            f"conflicts={group.get('conflicts', 0)} -> {group['destination']}",
            file=out,
        )
    present_keys = {group["key"] for group in plan["groups"]}
    if selection in ("report", "both"):
        for key in ("report", "eval"):
            if key not in present_keys:
                print(f"  [absent  ] {key}: no files on server", file=out)
    if selection in ("checkpoints", "both") and diagnostics:
        complete = diagnostics.get("complete") or []
        expected = diagnostics.get("expected") or []
        if expected:
            print(f"  checkpoints complete={complete} expected={expected}", file=out)
        else:
            print(f"  checkpoints complete={complete}", file=out)
        for item in diagnostics.get("incomplete") or []:
            print(f"  [incomplete] checkpoint-{item.get('step')}: {item.get('reason')}", file=out)
        for step in diagnostics.get("missing") or []:
            print(f"  [missing] expected checkpoint-{step} is not present on server", file=out)
    for reason in plan["blocked_reasons"]:
        print(f"  BLOCKED: {reason}", file=out)


def cmd_pull(
    run_id: str,
    host: str = paths.DEFAULT_HOST,
    root: str = str(paths.DEFAULT_ROOT),
    *,
    selection: str = "report",
    steps: str | list[int] | tuple[int, ...] | None = None,
    force: bool = False,
    write: bool = False,
    runner: transport.Runner | None = None,
    rsync_runner: transport.Runner | None = None,
    downloader: Any = None,
    local_root: str | Path | None = None,
    out: TextIO = sys.stdout,
    now: datetime | None = None,
) -> int:
    try:
        paths.validate_run_id(run_id)
        paths.validate_host(host)
        if selection not in SELECTIONS:
            raise ValueError(f"invalid selection {selection!r}; choose report, checkpoints or both")
        parsed_steps = normalize_steps(steps)
        if parsed_steps is not None and selection == "report":
            raise ValueError("--steps cannot be combined with --report (use --checkpoints or --both)")
        local = Path(local_root) if local_root is not None else Path(project_paths.repo_root())
    except (paths.PathError, ValueError) as exc:
        print(f"ERROR: {exc}", file=out)
        return 1
    include_report, include_eval, include_checkpoints = SELECTIONS[selection]
    args = ["--action", "manifest", "--run-id", run_id]
    if include_report:
        args.append("--include-report")
    if include_eval:
        args.append("--include-eval")
    if include_checkpoints:
        args.append("--include-checkpoints")
    if parsed_steps is not None:
        args.extend(["--steps", ",".join(str(step) for step in parsed_steps)])
    try:
        response = server_call.call_server(
            host,
            root,
            "mita.remote.pull_server",
            args,
            runner=runner,
            timeout=TIMEOUT_MANIFEST,
        )
        manifest = response.get("manifest")
        diagnostics = response.get("checkpoint_diagnostics") or {}
        if not isinstance(manifest, dict):
            raise common.RemoteError("server manifest response is missing manifest")
        plan = plan_pull(manifest, local, force=force)
    except Exception as exc:
        print(f"ERROR: {exc}", file=out)
        return 1
    _fmt_pull_plan(plan, selection=selection, diagnostics=diagnostics, out=out, write=write)
    if not plan["allowed"]:
        return 1
    if not write:
        print("DRY RUN: nothing downloaded. Re-run with --write to download, verify and mark export.", file=out)
        return 0
    return execute_pull(
        plan,
        host,
        root,
        local_root=local,
        downloader=downloader,
        rsync_runner=rsync_runner,
        runner=runner,
        force=force,
        out=out,
        now=now,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_id")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--report", action="store_true", help="report + full eval package (default)")
    group.add_argument("--checkpoints", action="store_true", help="checkpoint directories only")
    group.add_argument("--both", action="store_true", help="report, eval package and checkpoints")
    parser.add_argument("--steps", default=None, help="comma-separated checkpoint steps (checkpoints/both only)")
    parser.add_argument("--force", action="store_true", help="overwrite conflicting local files")
    parser.add_argument("--host", default=paths.DEFAULT_HOST)
    parser.add_argument("--root", default=str(paths.DEFAULT_ROOT))
    parser.add_argument("--write", action="store_true", help="download into the local repo")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    selection = select_groups(args.report, args.checkpoints, args.both)
    return cmd_pull(
        args.run_id,
        args.host,
        args.root,
        selection=selection,
        steps=args.steps,
        force=args.force,
        write=args.write,
    )


if __name__ == "__main__":
    sys.exit(main())
