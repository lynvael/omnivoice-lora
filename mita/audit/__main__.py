"""CLI for the local corpus audit tool (``python -m mita.audit``)."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from mita.audit import __version__, artifacts, derive, inventory, pipeline, report
from mita.audit.config import ConfigError, load_config
from mita.audit.inventory import display_path, resolve_repo_path
from mita.audit.review.decisions import DecisionJournal
from mita.audit.review.queue import build_review_queue
from mita.audit.review.server import create_server, server_url
from mita.audit.schema import json_dumps_pretty, utc_compact, utc_now, validate_safe_id
from mita.audit.suites import inference as inference_suite
from mita.audit.suites import stress as stress_suite


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mita.audit",
        description="Local audit tool for the OmniVoice Mita corpus (V1.0 core).",
    )
    parser.add_argument("--version", action="version", version=f"mita.audit {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="read-only inventory of local capabilities")
    doctor.add_argument("--config", default=None, metavar="FILE", help="TOML config override")
    doctor.add_argument("--manifest", default=None, metavar="FILE", help="manifest.jsonl path")
    doctor.add_argument("--runs-dir", default=None, metavar="DIR", help="artifacts/runs/data_quality directory")
    doctor.add_argument("--json", action="store_true", help="print machine-readable JSON")

    scan = sub.add_parser("scan", help="run core audit (dry-run unless --yes)")
    scan.add_argument("--profile", default="core", metavar="NAME", help="audit profile (default: core)")
    scan.add_argument("--run-id", default=None, metavar="ID", help="custom new run id (must not exist)")
    scan.add_argument("--yes", action="store_true", help="write a new run directory")
    scan.add_argument("--dry-run", action="store_true", help="explicit dry-run (default)")
    scan.add_argument("--reuse", default=None, metavar="RUN_ID", help="reuse compatible measurements from this run")
    scan.add_argument("--config", default=None, metavar="FILE", help="TOML config override")
    scan.add_argument("--manifest", default=None, metavar="FILE", help="manifest.jsonl path")
    scan.add_argument("--runs-dir", default=None, metavar="DIR", help="artifacts/runs/data_quality directory")

    review = sub.add_parser("review", help="start local review HTTP server (read-only unless --yes)")
    review.add_argument("--run", dest="run_id", required=True, metavar="RUN_ID", help="run id under runs dir")
    review.add_argument("--port", type=int, default=0, help="port (default 0 = random free port)")
    review.add_argument("--yes", action="store_true", help="allow writing decisions to the journal")
    review.add_argument("--read-only", action="store_true", help="explicit read-only mode (default)")
    review.add_argument("--config", default=None, metavar="FILE", help="TOML config override")
    review.add_argument("--runs-dir", default=None, metavar="DIR", help="artifacts/runs/data_quality directory")

    rep = sub.add_parser("report", help="rebuild report.md; --yes creates a new snapshot with decisions")
    rep.add_argument("--from", dest="source_run", required=True, metavar="RUN_ID", help="source run id")
    rep.add_argument("--yes", action="store_true", help="write a new snapshot run directory")
    rep.add_argument("--dry-run", action="store_true", help="explicit dry-run (default)")
    rep.add_argument("--config", default=None, metavar="FILE", help="TOML config override")
    rep.add_argument("--runs-dir", default=None, metavar="DIR", help="artifacts/runs/data_quality directory")

    stress = sub.add_parser(
        "stress", help="stress cases, text-path probe and RUAccent comparison (dry-run unless --yes)"
    )
    stress.add_argument("--cases", default=None, metavar="FILE", help="custom cases JSONL (default: stress-v1)")
    stress.add_argument(
        "--run", dest="run_id", default=None, metavar="RUN_ID", help="attach stress/ to an existing run"
    )
    stress.add_argument("--out", default=None, metavar="DIR", help="new standalone run directory")
    stress.add_argument("--yes", action="store_true", help="run workers and write artifacts")
    stress.add_argument("--dry-run", action="store_true", help="explicit dry-run (default)")
    stress.add_argument("--with-audio", action="store_true", help="render a minimal audio demo subset (GPU)")
    stress.add_argument("--runs-dir", default=None, metavar="DIR", help="artifacts/runs/data_quality directory")
    stress.add_argument("--base-snapshot", default=None, metavar="DIR", help="local clean base snapshot path")
    stress.add_argument(
        "--r32-adapter",
        default=None,
        metavar="DIR",
        help=(
            "optional existing r32 LoRA adapter dir; adds the r32-1200 probe row "
            "(default checkpoint-1200 was deleted under retention)"
        ),
    )

    inf = sub.add_parser("inference", help="r16-2400 BF16 baseline and factor plan (dry-run unless --yes)")
    inf.add_argument("--phrases", default=None, metavar="FILE", help="custom phrases JSONL (default: inference-v1)")
    inf.add_argument(
        "--run", dest="run_id", default=None, metavar="RUN_ID", help="attach inference/ to an existing run"
    )
    inf.add_argument("--out", default=None, metavar="DIR", help="new standalone run directory")
    inf.add_argument("--yes", action="store_true", help="run the baseline and write artifacts")
    inf.add_argument("--dry-run", action="store_true", help="explicit dry-run (default)")
    inf.add_argument("--runs-dir", default=None, metavar="DIR", help="artifacts/runs/data_quality directory")

    der = sub.add_parser(
        "derive", help="build a cleaned derived corpus view from an audit run (dry-run unless --yes)"
    )
    der.add_argument("--from", dest="source_run", required=True, metavar="RUN_ID", help="source audit run id")
    der.add_argument("--policy", required=True, metavar="FILE", help="TOML/JSON derive policy file")
    der.add_argument("--run-id", default=None, metavar="ID", help="custom new derived run id (must not exist)")
    der.add_argument("--yes", action="store_true", help="write a new derived run directory")
    der.add_argument("--dry-run", action="store_true", help="explicit dry-run (default)")
    der.add_argument("--runs-dir", default=None, metavar="DIR", help="artifacts/runs/data_quality directory")
    der.add_argument("--config", default=None, metavar="FILE", help="TOML config override")
    return parser


def _resolve_runs_dir(args: argparse.Namespace) -> Path:
    if getattr(args, "runs_dir", None) is not None:
        return resolve_repo_path(args.runs_dir)
    config = load_config(getattr(args, "config", None))
    return resolve_repo_path(config["runs_dir"])


def _cmd_doctor(args: argparse.Namespace) -> int:
    manifest_path = resolve_repo_path(args.manifest) if args.manifest is not None else None
    runs_dir = resolve_repo_path(args.runs_dir) if args.runs_dir is not None else None
    if manifest_path is None or runs_dir is None:
        config = load_config(args.config)
        if manifest_path is None:
            manifest_path = resolve_repo_path(config["dataset"]["manifest"])
        if runs_dir is None:
            runs_dir = resolve_repo_path(config["runs_dir"])
    result = inventory.run_doctor(manifest_path, runs_dir)
    if args.json:
        print(json_dumps_pretty(result), end="")
    else:
        print(inventory.format_doctor(result))
    return 0 if result["ok"] else 1


def _print_plan(plan: dict[str, Any]) -> None:
    print(f"Manifest: {plan['manifest']} ({plan['manifest_rows']} clips, sha256 {plan['manifest_sha256']})")
    if plan["integrity_errors"]:
        print(f"  integrity errors: {len(plan['integrity_errors'])} (run will be partial)")
    print(f"Profile: {plan['profile']}")
    print(f"Checks requested: {', '.join(plan['checks_requested']) or '(none)'}")
    if plan["checks_disabled"]:
        print(f"Checks disabled by config: {', '.join(plan['checks_disabled'])}")
    print(f"Target run: {plan['target_run_dir']} (run_id {plan['target_run_id']})")
    if plan["reuse"]:
        print(f"Reuse measurements from: {plan['reuse']['run_dir']}")
    print("Thresholds (provisional):")
    for threshold_id, info in plan["thresholds"].items():
        print(f"  {threshold_id} = {info['value']} {info['unit']} [{info['kind']}, {info['calibration']}]")


def _cmd_scan(args: argparse.Namespace) -> int:
    if args.yes and args.dry_run:
        raise pipeline.ScanError("--yes and --dry-run are mutually exclusive")
    plan = pipeline.build_plan(
        config_path=args.config,
        manifest_override=args.manifest,
        runs_dir_override=args.runs_dir,
        profile=args.profile,
        run_id=args.run_id,
        reuse_run_id=args.reuse,
    )
    _print_plan(plan)
    if not args.yes:
        print("DRY RUN: nothing written. Re-run with --yes to write a new run directory.")
        return 0
    result = pipeline.run_scan(
        config_path=args.config,
        manifest_override=args.manifest,
        runs_dir_override=args.runs_dir,
        profile=args.profile,
        run_id=args.run_id,
        reuse_run_id=args.reuse,
    )
    print(f"Wrote run {result['run_id']}: {display_path(result['run_dir'])}")
    print(f"Status: {result['status']}")
    counts = result["counts"]
    print(
        f"Clips: {counts['clips']}; flags: {counts['flags']}; clips with flags: {counts['clips_with_flags']}; "
        f"review rows: {counts['review_rows']}; by queue: {counts['by_queue']}"
    )
    provenance = result["provenance"]
    reuse = provenance["reuse"]
    print(
        f"Measurements: technical reused={reuse['technical_reused']} computed={reuse['technical_computed']}; "
        f"text reused={reuse['text_reused']} computed={reuse['text_computed']}"
    )
    if result["integrity_errors"]:
        print(f"Integrity errors recorded in run.json: {len(result['integrity_errors'])}")
    return 0


def _cmd_review(args: argparse.Namespace) -> int:
    if args.yes and args.read_only:
        raise pipeline.ScanError("--yes and --read-only are mutually exclusive")
    try:
        validate_safe_id(args.run_id, "run id")
    except ValueError as exc:
        raise pipeline.ScanError(str(exc)) from exc
    runs_dir = _resolve_runs_dir(args)
    run_dir = runs_dir / args.run_id
    if not run_dir.is_dir():
        raise pipeline.ScanError(f"run not found: {run_dir}")
    allow_writes = bool(args.yes and not args.read_only)
    server = create_server(run_dir, allow_writes=allow_writes, port=args.port)
    mode = "WRITABLE (decisions journal)" if allow_writes else "READ-ONLY"
    print(f"Review server for run {args.run_id} — {mode}")
    print(f"Open: {server_url(server)}")
    print("Press Ctrl+C to stop.")
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping review server.")
    finally:
        server.server_close()
    return 0


def _next_snapshot_id(runs_dir: Path) -> str:
    base = f"{utc_compact()}-report"
    candidate = base
    counter = 2
    while (runs_dir / candidate).exists():
        candidate = f"{base}-{counter}"
        counter += 1
    return candidate


def _cmd_report(args: argparse.Namespace) -> int:
    if args.yes and args.dry_run:
        raise pipeline.ScanError("--yes and --dry-run are mutually exclusive")
    try:
        validate_safe_id(args.source_run, "run id")
    except ValueError as exc:
        raise pipeline.ScanError(str(exc)) from exc
    runs_dir = _resolve_runs_dir(args)
    source_dir = runs_dir / args.source_run
    run_data = artifacts.load_run(source_dir)
    meta = run_data["meta"]
    config = meta.get("config")
    if not isinstance(config, dict):
        raise pipeline.ScanError("run.json has no resolved config")
    journal = DecisionJournal(
        source_dir / artifacts.RUN_FILES["decisions"],
        run_data["clips_by_id"],
        default_reviewer=str((config.get("review") or {}).get("reviewer", "local")),
        max_comment_chars=int((config.get("review") or {}).get("max_comment_chars", 4000)),
    )
    decisions = journal.all_events()
    latest_verdicts: dict[str, dict[str, Any]] = {}
    for event in decisions:
        clip_id = event["clip_id"]
        current = latest_verdicts.get(clip_id)
        if current is None or event["revision"] > current["revision"]:
            latest_verdicts[clip_id] = event
    verdict_counts = Counter(event["verdict"] for event in latest_verdicts.values())
    print(f"Source run: {display_path(source_dir)}")
    print(
        f"Decisions: {len(decisions)} events, {len(latest_verdicts)} clips; "
        f"verdicts: {dict(sorted(verdict_counts.items()))}"
    )
    snapshot_id = _next_snapshot_id(runs_dir)
    snapshot_dir = runs_dir / snapshot_id
    print(f"Snapshot target: {display_path(snapshot_dir)} (run_id {snapshot_id})")
    if not args.yes:
        print("DRY RUN: nothing written. Re-run with --yes to create a new snapshot.")
        return 0
    created_dir: Path | None = None
    try:
        for _ in range(100):
            snapshot_id = _next_snapshot_id(runs_dir)
            snapshot_dir = runs_dir / snapshot_id
            try:
                created_dir = artifacts.create_run_dir(runs_dir, snapshot_id)
                break
            except artifacts.ArtifactError:
                continue
        if created_dir is None:
            raise pipeline.ScanError("cannot allocate a new snapshot directory")
        artifacts.copy_tree_files(source_dir, created_dir)
        new_meta = copy.deepcopy(meta)
        original_created_at = meta.get("created_at")
        new_meta["run_id"] = snapshot_id
        new_meta["created_at"] = utc_now()
        new_meta["snapshot"] = {
            "kind": "report",
            "source_run_id": args.source_run,
            "source_run_dir": display_path(source_dir),
            "source_created_at": original_created_at,
            "decision_events": len(decisions),
        }
        counts = new_meta.setdefault("counts", {})
        counts["decisions"] = len(decisions)
        queue_rows = build_review_queue(run_data["clips"], config)
        report_text = report.build_report(
            clips=run_data["clips"],
            run_meta=new_meta,
            config=config,
            review_rows=queue_rows,
            decisions=decisions,
        )
        artifacts.write_text(created_dir / artifacts.RUN_FILES["report"], report_text)
        artifacts.write_json(created_dir / artifacts.RUN_FILES["run"], new_meta)
    except Exception:
        if created_dir is not None:
            shutil.rmtree(created_dir, ignore_errors=True)
        raise
    print(f"Wrote snapshot {snapshot_id}: {display_path(snapshot_dir)}")
    return 0


def _cmd_stress(args: argparse.Namespace) -> int:
    if args.yes and args.dry_run:
        raise stress_suite.StressError("--yes and --dry-run are mutually exclusive")
    plan = stress_suite.build_stress_plan(
        cases_path=args.cases,
        runs_dir_override=args.runs_dir,
        run_id=args.run_id,
        out_dir=args.out,
        with_audio=args.with_audio,
        base_snapshot=args.base_snapshot,
        r32_adapter=args.r32_adapter,
    )
    print(stress_suite.format_stress_plan(plan))
    if not args.yes:
        print("DRY RUN: nothing written and no worker/model started. Re-run with --yes to write a new run.")
        return 0
    result = stress_suite.run_stress(
        cases_path=args.cases,
        runs_dir_override=args.runs_dir,
        run_id=args.run_id,
        out_dir=args.out,
        with_audio=args.with_audio,
        base_snapshot=args.base_snapshot,
        r32_adapter=args.r32_adapter,
    )
    print(f"Wrote stress suite: {display_path(result['suite_dir'])} (run_id {result['run_id']})")
    print(f"Status: {result['status']}; cases: {result['cases_count']}")
    ruaccent = result["ruaccent_summary"]
    print(
        f"RUAccent: matched={ruaccent['matched']} mismatch={ruaccent['mismatch']} "
        f"unmarked={ruaccent['unmarked']} not_found={ruaccent['not_found']} "
        f"not_run_or_error={ruaccent['not_run_or_error']}"
    )
    for label, per_format in result["probe_summary"].items():
        parts = [
            f"{fmt}:ok={entry['status_counts'].get('ok', 0)}/{entry['total']}"
            for fmt, entry in per_format.items()
        ]
        print(f"Probe {label}: " + ", ".join(parts))
    if args.with_audio:
        print(f"Audio demo generations: {result['audio_generated']}")
    if result["issues"]:
        print("Issues:")
        for issue in result["issues"]:
            print(f"  - {issue}")
    return 0


def _cmd_inference(args: argparse.Namespace) -> int:
    if args.yes and args.dry_run:
        raise inference_suite.InferenceError("--yes and --dry-run are mutually exclusive")
    plan = inference_suite.build_inference_plan(
        phrases_path=args.phrases,
        runs_dir_override=args.runs_dir,
        run_id=args.run_id,
        out_dir=args.out,
    )
    print(inference_suite.format_inference_plan(plan))
    if not args.yes:
        print("DRY RUN: nothing written and no GPU/model started. Re-run with --yes to write a new run.")
        return 0
    result = inference_suite.run_inference(
        phrases_path=args.phrases,
        runs_dir_override=args.runs_dir,
        run_id=args.run_id,
        out_dir=args.out,
    )
    print(f"Wrote inference suite: {display_path(result['suite_dir'])} (run_id {result['run_id']})")
    summary = result["summary"]
    print(
        f"Status: {result['status']}; generations ok={summary['ok']}/{summary['total']}; "
        f"wall_s={summary['total_wall_s']}; max_cuda_peak_allocated_mb={summary['max_cuda_peak_allocated_mb']}"
    )
    if result["issues"]:
        print("Issues:")
        for issue in result["issues"]:
            print(f"  - {issue}")
    print("Manual next step: listen to inference/audio/*.wav and fill inference/listening.jsonl")
    return 0


def _cmd_derive(args: argparse.Namespace) -> int:
    if args.yes and args.dry_run:
        raise derive.DeriveError("--yes and --dry-run are mutually exclusive")
    try:
        validate_safe_id(args.source_run, "run id")
    except ValueError as exc:
        raise derive.DeriveError(str(exc)) from exc
    runs_dir = _resolve_runs_dir(args)
    source_dir = runs_dir / args.source_run
    if not source_dir.is_dir():
        raise derive.DeriveError(f"source run not found: {source_dir}")
    policy_path = resolve_repo_path(args.policy)
    plan = derive.build_derivation(source_dir, policy_path)
    if args.run_id is not None:
        try:
            validate_safe_id(args.run_id, "run_id")
        except ValueError as exc:
            raise derive.DeriveError(str(exc)) from exc
        target_dir = runs_dir / args.run_id
        if target_dir.exists():
            raise derive.DeriveError(f"derived run already exists, refusing to overwrite: {target_dir}")
    else:
        target_dir = runs_dir / derive.next_derived_run_id(runs_dir)
    print(derive.format_derive_plan(plan, target_dir))
    if not args.yes:
        print("DRY RUN: nothing written. Re-run with --yes to write a new derived run directory.")
        return 0
    result = derive.write_derived_run(plan, runs_dir, run_id=args.run_id)
    print(f"Wrote derived run {result['run_id']}: {display_path(result['run_dir'])}")
    meta = result["meta"]
    counts = meta["counts"]
    print(
        f"Status: {meta['status']}; included={counts['included']} excluded={counts['excluded']} "
        f"pending={counts['pending']} text_overrides={counts['text_overrides']}"
    )
    if meta.get("pending"):
        print(f"Pending: {meta['pending']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            return _cmd_doctor(args)
        if args.command == "scan":
            return _cmd_scan(args)
        if args.command == "review":
            return _cmd_review(args)
        if args.command == "report":
            return _cmd_report(args)
        if args.command == "stress":
            return _cmd_stress(args)
        if args.command == "inference":
            return _cmd_inference(args)
        if args.command == "derive":
            return _cmd_derive(args)
    except (
        pipeline.ScanError,
        stress_suite.StressError,
        inference_suite.InferenceError,
        derive.DeriveError,
        artifacts.ArtifactError,
        ConfigError,
        OSError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # decision/journal errors in report/view
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
