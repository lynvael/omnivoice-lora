"""Local pull planning, staged rsync download, verification and export recording (stdlib only)."""

from __future__ import annotations

import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from mita.remote import common, manifests, paths, server_call, transport

TIMEOUT_RECORD = 300.0
TIMEOUT_RSYNC = 24 * 3600.0


def _group_sort_key(key: str) -> tuple[int, int]:
    group, step = manifests.parse_group_key(key)
    order = {"report": 0, "eval": 1, "train": 2}
    return order[group], -1 if step is None else int(step)


def plan_pull(manifest: dict[str, Any], local_root: str | Path, *, force: bool = False) -> dict[str, Any]:
    local = Path(local_root)
    entries = manifests.validate_manifest(manifest, local_root=local)
    bindings = manifests.manifest_bindings(manifest)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        key = manifests.group_key(entry["group"], entry["step"])
        grouped.setdefault(key, []).append(entry)
    groups: list[dict[str, Any]] = []
    blocked_reasons: list[str] = []
    for key in sorted(grouped, key=_group_sort_key):
        items = sorted(grouped[key], key=lambda entry: entry["rel"])
        statuses = {item["rel"]: manifests.local_entry_status(item, local, verify=True) for item in items}
        missing = [rel for rel, status in statuses.items() if status == "missing"]
        mismatched = [rel for rel, status in statuses.items() if status in ("size_mismatch", "sha_mismatch")]
        conflicts = [rel for rel, status in statuses.items() if status == "not_file"]
        if conflicts:
            group_status = "blocked"
            blocked_reasons.append(
                f"{key}: local path exists and is not a regular file (e.g. {conflicts[0]}); "
                "move it aside before pulling"
            )
        elif mismatched and not force:
            group_status = "blocked"
            blocked_reasons.append(
                f"{key}: {len(mismatched)} local file(s) differ from manifest (e.g. {mismatched[0]}); "
                "use --force to overwrite"
            )
        elif missing or mismatched:
            group_status = "download"
        else:
            group_status = "skip"
        prefix = items[0]["prefix"]
        group, step = manifests.parse_group_key(key)
        groups.append(
            {
                "key": key,
                "group": group,
                "step": step,
                "prefix": prefix,
                "destination": str(local / Path(*prefix.split("/"))),
                "entries": items,
                "files": len(items),
                "bytes": sum(int(item["size"]) for item in items),
                "digest": bindings[key]["digest"],
                "fingerprint": bindings[key]["fingerprint"],
                "status": group_status,
                "missing": len(missing),
                "mismatched": len(mismatched),
                "conflicts": len(conflicts),
            }
        )
    return {
        "run_id": manifest["run_id"],
        "manifest_sha256": manifest.get("manifest_sha256"),
        "local_root": str(local),
        "force": force,
        "groups": groups,
        "allowed": not blocked_reasons,
        "blocked_reasons": blocked_reasons,
        "total_files": sum(group["files"] for group in groups),
        "total_bytes": sum(group["bytes"] for group in groups),
        "download_files": sum(group["files"] for group in groups if group["status"] == "download"),
        "download_bytes": sum(group["bytes"] for group in groups if group["status"] == "download"),
    }


def _gb(value: Any) -> str:
    return f"{float(value or 0) / common.GB:.1f} GB"


def _make_downloader(host: str, root: str, *, rsync_runner: transport.Runner | None = None):
    layout = paths.server_layout(paths.normalize_root(root))
    normalized_root = paths.normalize_root(root)

    def download(prefix: str, dest: Path) -> None:
        remote_dir = paths.posix_within(layout.root, layout.project / paths.PurePosixPath(prefix), allow_equal=False)
        dest.parent.mkdir(parents=True, exist_ok=True)
        argv = transport.build_rsync_download_argv(host, remote_dir, dest, root=normalized_root)
        result = transport.run(argv, timeout=TIMEOUT_RSYNC, runner=rsync_runner)
        if not result.ok:
            detail = result.stderr.strip()[:300] or f"exit {result.returncode}"
            raise common.RemoteError(f"rsync failed for {prefix}: {detail}")

    return download


def _staged_file(temp_group: Path, entry: dict[str, Any]) -> Path:
    rel_in_group = entry["rel"][len(entry["prefix"]) + 1:]
    return temp_group / Path(*rel_in_group.split("/"))


def _verify_staged_group(temp_group: Path, group: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for entry in group["entries"]:
        staged = _staged_file(temp_group, entry)
        if not staged.is_file():
            problems.append(f"missing after download: {entry['rel']}")
            continue
        try:
            size = staged.stat().st_size
            if size != entry["size"]:
                problems.append(f"size mismatch {entry['rel']}: {size} != {entry['size']}")
                continue
            digest = common.sha256_file(staged)
            if digest != entry["sha256"]:
                problems.append(f"sha256 mismatch {entry['rel']}: {digest} != {entry['sha256']}")
        except OSError as exc:
            problems.append(f"cannot verify {entry['rel']}: {exc}")
    return problems


def _move_into_place(src: Path, dst: Path) -> None:
    if dst.is_symlink() or (dst.exists() and not dst.is_file()):
        raise common.RemoteError(f"refusing to replace non-regular local path: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(src, dst)
    except OSError:
        if dst.is_symlink() or (dst.exists() and not dst.is_file()):
            raise common.RemoteError(f"refusing to replace non-regular local path: {dst}") from None
        shutil.move(str(src), str(dst))


def _cleanup_scratch(scratch_dir: Path, local: Path) -> None:
    shutil.rmtree(scratch_dir, ignore_errors=True)
    scratch_root = (local / "artifacts" / "scratch").resolve()
    current = scratch_dir.parent
    while True:
        try:
            resolved = current.resolve()
        except OSError:
            break
        if resolved == scratch_root or not resolved.is_relative_to(scratch_root):
            break
        try:
            if current.is_dir() and not any(current.iterdir()):
                current.rmdir()
            else:
                break
        except OSError:
            break
        current = current.parent


def _record_export(
    host: str,
    root: str,
    run_id: str,
    groups: list[dict[str, Any]],
    *,
    manifest_sha256: str,
    runner: transport.Runner | None,
    out: TextIO,
) -> int:
    keys = [group["key"] for group in groups]
    args = [
        "--action", "record-export", "--run-id", run_id,
        "--manifest-sha256", manifest_sha256, "--groups", ",".join(keys),
    ]
    for group in groups:
        args.extend(["--binding", f"{group['key']}:{group['digest']}:{group['fingerprint']}"])
    try:
        response = server_call.call_server(
            host, root, "mita.remote.pull_server", args, runner=runner, timeout=TIMEOUT_RECORD
        )
    except Exception as exc:
        print(f"ERROR: local files verified but export confirmation failed: {exc}", file=out)
        print("no export was marked; re-run pull to refresh the manifest and re-verify", file=out)
        return 1
    print(f"exported and recorded: {', '.join(keys)} (updated_at {response.get('updated_at')})", file=out)
    return 0


def execute_pull(
    plan: dict[str, Any],
    host: str,
    root: str,
    *,
    local_root: str | Path,
    downloader: Any = None,
    rsync_runner: transport.Runner | None = None,
    runner: transport.Runner | None = None,
    force: bool = False,
    out: TextIO = sys.stdout,
    now: datetime | None = None,
) -> int:
    if not plan.get("allowed"):
        print("pull blocked; nothing downloaded or written", file=out)
        return 1
    local = Path(local_root)
    run_id = plan["run_id"]
    stamp = common.utc_stamp(now)
    scratch_dir = local / "artifacts" / "scratch" / "remote_pull" / run_id / f"{stamp}-{os.getpid()}"
    download = downloader or _make_downloader(host, root, rsync_runner=rsync_runner)
    try:
        for group in plan["groups"]:
            if group["status"] != "download":
                continue
            temp_group = scratch_dir / group["key"]
            temp_group.mkdir(parents=True, exist_ok=True)
            print(f"downloading {group['key']} ({_gb(group['bytes'])}) ...", file=out, flush=True)
            download(group["prefix"], temp_group)
            problems = _verify_staged_group(temp_group, group)
            if problems:
                print("staged verification failed:", file=out)
                for item in problems[:10]:
                    print(f"  - {item}", file=out)
                print("pull incomplete; export was not marked", file=out)
                return 1
            for entry in group["entries"]:
                staged = _staged_file(temp_group, entry)
                final = paths.local_path_within(local, entry["rel"])
                if final.is_symlink() or (final.exists() and not final.is_file()):
                    raise common.RemoteError(f"local path is not a regular file: {final}")
                if final.exists():
                    matches = (
                        final.stat().st_size == entry["size"]
                        and common.sha256_file(final) == entry["sha256"]
                    )
                    if matches:
                        continue
                    if not force:
                        raise common.RemoteError(f"local file changed during pull: {final}")
                _move_into_place(staged, final)
            print(f"verified and placed {group['key']} ({group['files']} files)", file=out)
    except Exception as exc:
        print(f"ERROR: {exc}", file=out)
        print("pull incomplete; export was not marked", file=out)
        return 1
    finally:
        _cleanup_scratch(scratch_dir, local)
    return _record_export(
        host, root, run_id, plan["groups"],
        manifest_sha256=plan["manifest_sha256"], runner=runner, out=out,
    )
