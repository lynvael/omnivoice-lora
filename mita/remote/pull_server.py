"""Server-side manifest and export-receipt CLI for ``run_pull`` (stdlib only)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mita import paths as project_paths
from mita.remote import checkpoints, common, manifests, paths
from mita.remote.run_paths import run_job_active, run_paths


class RunActiveError(common.RemoteError):
    """A train/eval job holds the run lock."""


def ensure_not_active(repo_root: str | Path, run_id: str) -> None:
    if run_job_active(repo_root, run_id):
        raise RunActiveError(f"run {run_id} is active (train/eval job lock held); wait or stop before pulling")


def parse_steps(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    if not raw.strip():
        raise ValueError("--steps must be a comma-separated list of positive integers")
    steps: set[int] = set()
    for token in raw.split(","):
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


def checkpoint_diagnostics(repo_root: str | Path, run_id: str) -> dict[str, Any]:
    rp = run_paths(repo_root, run_id)
    expected: list[int] = []
    if rp.run_json.is_file():
        try:
            doc = common.read_json(rp.run_json)
        except Exception:
            doc = None
        if isinstance(doc, dict) and isinstance(doc.get("expected_checkpoints"), list):
            expected = [
                int(step)
                for step in doc["expected_checkpoints"]
                if isinstance(step, int) and not isinstance(step, bool) and step > 0
            ]
    records = checkpoints.discover_checkpoints(rp.train)
    present = {int(item["step"]) for item in records}
    complete = [int(item["step"]) for item in records if item["complete"]]
    incomplete = [
        {"step": int(item["step"]), "reason": item["reason"]}
        for item in records
        if not item["complete"]
    ]
    missing = [step for step in expected if step not in present]
    extra = [step for step in sorted(present) if expected and step not in expected]
    return {
        "expected": expected,
        "complete": complete,
        "incomplete": incomplete,
        "missing": missing,
        "extra": extra,
    }


def build_server_manifest(
    repo_root: str | Path,
    run_id: str,
    *,
    include_report: bool,
    include_eval: bool,
    include_checkpoints: bool,
    checkpoint_steps: list[int] | None = None,
) -> dict[str, Any]:
    paths.validate_run_id(run_id)
    ensure_not_active(repo_root, run_id)
    if include_checkpoints:
        steps_arg = checkpoint_steps
    else:
        steps_arg = []
    manifest = manifests.build_manifest(
        repo_root,
        run_id,
        include_report=include_report,
        include_eval=include_eval,
        checkpoint_steps=steps_arg,
    )
    return {
        "ok": True,
        "manifest": manifest,
        "checkpoint_diagnostics": checkpoint_diagnostics(repo_root, run_id),
    }


def record_server_export(
    repo_root: str | Path,
    run_id: str,
    group_keys: list[str],
    *,
    manifest_sha256: str,
    bindings: dict[str, dict[str, str]],
) -> dict[str, Any]:
    paths.validate_run_id(run_id)
    if not group_keys:
        raise common.RemoteError("record-export requires at least one group key")
    ensure_not_active(repo_root, run_id)
    doc = manifests.record_export(
        repo_root, run_id, group_keys, manifest_sha256=manifest_sha256, bindings=bindings
    )
    groups = doc.get("groups") if isinstance(doc.get("groups"), dict) else {}
    recorded = {
        key: {
            "files": groups.get(key, {}).get("files"),
            "bytes": groups.get(key, {}).get("bytes"),
            "digest": groups.get(key, {}).get("digest"),
            "fingerprint": groups.get(key, {}).get("fingerprint"),
        }
        for key in group_keys
    }
    return {
        "ok": True,
        "run_id": run_id,
        "updated_at": doc.get("updated_at"),
        "groups": recorded,
    }


def _parse_groups(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        raise ValueError("--groups requires a comma-separated list of group keys")
    keys = [token.strip() for token in raw.split(",") if token.strip()]
    if not keys:
        raise ValueError("--groups produced no keys")
    for key in keys:
        manifests.parse_group_key(key)
    return keys


def _parse_bindings(raw_values: list[str] | None) -> dict[str, dict[str, str]]:
    bindings: dict[str, dict[str, str]] = {}
    for raw in raw_values or []:
        parts = raw.split(":")
        if len(parts) != 3:
            raise ValueError(f"--binding must be key:digest:fingerprint, got {raw!r}")
        key, digest, fingerprint = parts
        manifests.parse_group_key(key)
        if key in bindings:
            raise ValueError(f"duplicate --binding for {key}")
        bindings[key] = {"digest": digest, "fingerprint": fingerprint}
    return bindings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--action", choices=("manifest", "record-export"), required=True)
    parser.add_argument("--include-report", action="store_true")
    parser.add_argument("--include-eval", action="store_true")
    parser.add_argument("--include-checkpoints", action="store_true")
    parser.add_argument("--steps", default=None)
    parser.add_argument("--groups", default=None)
    parser.add_argument("--manifest-sha256", default=None)
    parser.add_argument("--binding", action="append", default=[])
    return parser


def run_cli(argv: list[str]) -> tuple[int, dict[str, Any]]:
    args = build_parser().parse_args(argv)
    repo = Path(args.repo_root) if args.repo_root else Path(project_paths.repo_root())
    try:
        paths.validate_run_id(args.run_id)
        if args.action == "manifest":
            payload = build_server_manifest(
                repo,
                args.run_id,
                include_report=args.include_report,
                include_eval=args.include_eval,
                include_checkpoints=args.include_checkpoints,
                checkpoint_steps=parse_steps(args.steps),
            )
        else:
            payload = record_server_export(
                repo,
                args.run_id,
                _parse_groups(args.groups),
                manifest_sha256=args.manifest_sha256 or "",
                bindings=_parse_bindings(args.binding),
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
