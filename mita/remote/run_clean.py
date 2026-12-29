"""Clean server-side training artifacts for one run (dry-run unless ``--write``)."""

from __future__ import annotations

import argparse
import sys
from typing import Any, TextIO

from mita.remote import common, paths, server_call

# Hashing every file across all exported checkpoints can take tens of minutes on the server.
TIMEOUT_PLAN = 3600.0
TIMEOUT_CLEAN = 3600.0


def _gb(value: Any) -> str:
    return f"{float(value or 0) / common.GB:.1f} GB"


def _fmt_clean_plan(plan: dict[str, Any], out: TextIO, *, write: bool) -> None:
    mode = "WRITE" if write else "DRY-RUN"
    print(f"=== clean {plan['run_id']} ({mode}) ===", file=out)
    print(
        f"action: {plan['action']}  allowed: {plan['allowed']}  freed: {_gb(plan['freed_bytes'])} "
        f"({plan['freed_bytes']} bytes)",
        file=out,
    )
    for target in plan.get("targets") or []:
        selected = "delete" if target.get("selected") else "keep"
        state = "exists" if target.get("exists") else "absent"
        print(
            f"  target {target['kind']:<6} {selected:<6} {state:<6} files={target.get('files')} "
            f"bytes={_gb(target.get('bytes'))} {target['rel']}",
            file=out,
        )
    for path in plan.get("delete_paths") or []:
        print(f"  delete: {path}", file=out)
    checkpoints = plan.get("checkpoints") or []
    if checkpoints:
        print(f"  {'step':>6} {'bytes':>10} {'complete':<8} {'exported':<8} {'matches':<8} reason", file=out)
        for row in checkpoints:
            print(
                f"  {row['step']:>6} {_gb(row.get('bytes')):>10} {str(row.get('complete')):<8} "
                f"{str(row.get('exported')):<8} {str(row.get('matches')):<8} {row.get('reason') or ''}",
                file=out,
            )
    for key in ("report", "eval"):
        status = plan.get(key) or {}
        print(
            f"  {key}: exists={status.get('exists')} files={status.get('files')} "
            f"exported={status.get('exported')} matches={status.get('matches')} "
            f"reason={status.get('reason')}",
            file=out,
        )
    if plan.get("discarded_steps"):
        print(f"  discard unexported checkpoints: {plan['discarded_steps']}", file=out)
    if plan.get("exported_steps"):
        print(f"  exported checkpoints: {plan.get('exported_steps')}", file=out)
    for path in plan.get("keep") or []:
        print(f"  keep: {path}", file=out)
    for reason in plan.get("blocked") or []:
        print(f"  BLOCKED: {reason}", file=out)


def cmd_clean(
    run_id: str,
    host: str = paths.DEFAULT_HOST,
    root: str = str(paths.DEFAULT_ROOT),
    *,
    include_report: bool = False,
    discard_unexported: bool = False,
    write: bool = False,
    runner: Any = None,
    out: TextIO = sys.stdout,
) -> int:
    try:
        paths.validate_run_id(run_id)
        paths.validate_host(host)
        paths.normalize_root(root)
    except (paths.PathError, ValueError) as exc:
        print(f"ERROR: {exc}", file=out)
        return 1
    args = ["--run-id", run_id]
    if include_report:
        args.append("--report")
    if discard_unexported:
        args.append("--discard-unexported")
    try:
        plan = server_call.call_server(
            host, root, "mita.remote.clean_server", args, runner=runner, timeout=TIMEOUT_PLAN
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=out)
        return 1
    _fmt_clean_plan(plan, out, write=write)
    if not plan.get("allowed"):
        if write:
            print("clean refused; nothing deleted", file=out)
        return 1
    if not write:
        print("DRY RUN: nothing deleted. Re-run with --write to delete the selected artifacts.", file=out)
        return 0
    try:
        result = server_call.call_server(
            host,
            root,
            "mita.remote.clean_server",
            [*args, "--write"],
            runner=runner,
            timeout=TIMEOUT_CLEAN,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=out)
        return 1
    if not result.get("ok"):
        print("clean refused on server:", file=out)
        for reason in result.get("blocked") or []:
            print(f"  - {reason}", file=out)
        return 1
    if result.get("noop"):
        print("already clean; no changes", file=out)
        return 0
    print(
        f"cleaned {run_id}: freed {_gb(result.get('freed_bytes'))} ({result.get('freed_bytes')} bytes), "
        f"removed: {', '.join(result.get('removed') or [])}",
        file=out,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_id")
    parser.add_argument("--report", action="store_true", help="also delete report and eval package")
    parser.add_argument("--discard-unexported", action="store_true", help="allow deleting unexported checkpoints")
    parser.add_argument("--host", default=paths.DEFAULT_HOST)
    parser.add_argument("--root", default=str(paths.DEFAULT_ROOT))
    parser.add_argument("--write", action="store_true", help="delete on the server")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return cmd_clean(
        args.run_id,
        args.host,
        args.root,
        include_report=bool(args.report),
        discard_unexported=bool(args.discard_unexported),
        write=bool(args.write),
    )


if __name__ == "__main__":
    sys.exit(main())
