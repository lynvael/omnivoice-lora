"""Allowlisted code/artifact sync metadata and rsync command builders."""

from __future__ import annotations

import fnmatch
import hashlib
import os
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mita.remote import common, paths, transport
from mita.remote.setup import Action, q, ssh_script_argv

PROJECT_SYNC_ROOT_FILES = ("pyproject.toml", "uv.lock", ".python-version")
CODE_EXCLUDES: tuple[str, ...] = ("__pycache__/", "*.pyc", "*.pyo", ".pytest_cache/", ".ruff_cache/")
VENDOR_EXCLUDES: tuple[str, ...] = (
    ".git/",
    ".venv/",
    "__pycache__/",
    "*.pyc",
    "*.pyo",
    ".pytest_cache/",
    ".ruff_cache/",
    "*.egg-info/",
)
ARTIFACT_EXCLUDES: tuple[str, ...] = ("__pycache__/", "*.pyc", ".DS_Store")
VENDOR_EVAL_MODELS_SOURCE = "vendor/eval_models"
VENDOR_EVAL_MODELS_EXCLUDES: tuple[str, ...] = ("__pycache__/", "*.pyc", ".cache/", ".DS_Store")
VENDOR_EVAL_MODELS_REQUIRED: tuple[str, ...] = (
    "speaker_similarity/hubconf.py",
    "speaker_similarity/wavlm_large/hubconf.py",
    "speaker_similarity/wavlm_large_finetune.pth",
    "speaker_similarity/wavlm_large/wavlm_large.pt",
)


@dataclass(frozen=True)
class SyncEntry:
    source: str
    is_dir: bool
    excludes: tuple[str, ...] = ()
    delete: bool = False


CODE_SYNC_ENTRIES: tuple[SyncEntry, ...] = (
    SyncEntry("mita", True, CODE_EXCLUDES, delete=True),
    SyncEntry("scripts", True, ("logs/", *CODE_EXCLUDES), delete=True),
    SyncEntry("configs", True, ("__pycache__/", "*.pyc"), delete=True),
    SyncEntry("eval", True, CODE_EXCLUDES, delete=True),
    SyncEntry("requirements", True, ("__pycache__/", "*.pyc"), delete=True),
    SyncEntry("vendor/OmniVoice", True, VENDOR_EXCLUDES, delete=True),
    *(SyncEntry(name, False) for name in PROJECT_SYNC_ROOT_FILES),
)

ARTIFACT_SYNC_ENTRIES: tuple[SyncEntry, ...] = (
    SyncEntry("artifacts/derived/omni_v2", True, ARTIFACT_EXCLUDES),
    SyncEntry("artifacts/inputs/dataset", True, ARTIFACT_EXCLUDES),
    SyncEntry("artifacts/inputs/raw", True, ARTIFACT_EXCLUDES),
    SyncEntry("artifacts/inputs/eval/random100.jsonl", False),
    SyncEntry("artifacts/runs/data_quality/20261227T182906Z-derived/manifest.jsonl", False),
    SyncEntry("artifacts/cache/eval_v2/models", True, ARTIFACT_EXCLUDES),
    SyncEntry(VENDOR_EVAL_MODELS_SOURCE, True, VENDOR_EVAL_MODELS_EXCLUDES),
)

ALL_SYNC_ENTRIES = (*CODE_SYNC_ENTRIES, *ARTIFACT_SYNC_ENTRIES)

EXTERNAL_STATE_SENTINELS = (
    "$REAL_HOME/.cache/uv",
    "$REAL_HOME/.local/share/uv",
    "$REAL_HOME/.config/uv",
    "$REAL_HOME/.local/bin/uv",
    "$REAL_HOME/.cache/huggingface",
)


def external_state_stat_fn() -> list[str]:
    return [
        "stat_ext() {",
        "  for p in " + " ".join(f'"{item}"' for item in EXTERNAL_STATE_SENTINELS) + "; do",
        '    if [ -e "$p" ]; then',
        "      printf '%s %s\\n' \"$p\" \"$(stat -c '%Y:%s' \"$p\" 2>/dev/null || echo STAT_ERR)\"",
        "    else",
        "      printf '%s MISSING\\n' \"$p\"",
        "    fi",
        "  done",
        "}",
    ]


_HASH_CACHE: dict[tuple[str, int, int], str] = {}


def _matches_excludes(name: str, excludes: Sequence[str]) -> bool:
    for pattern in excludes:
        cleaned = pattern.rstrip("/")
        if not cleaned:
            continue
        if fnmatch.fnmatch(name, cleaned):
            return True
    return False


def _walk_tree(root: Path, excludes: Sequence[str]) -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if not _matches_excludes(name, excludes))
        for name in sorted(filenames):
            if _matches_excludes(name, excludes):
                continue
            files.append(Path(dirpath) / name)
    return files


def find_external_symlinks(root: Path, excludes: Sequence[str] = ()) -> list[str]:
    """Return relative paths of symlinks that escape ``root`` or are broken."""
    root_resolved = root.resolve()
    issues: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if not _matches_excludes(name, excludes))
        for name in [*dirnames, *sorted(filenames)]:
            if _matches_excludes(name, excludes):
                continue
            path = Path(dirpath) / name
            if not path.is_symlink():
                continue
            rel = path.relative_to(root).as_posix()
            try:
                target = path.resolve(strict=True)
            except FileNotFoundError:
                issues.append(f"{rel} (broken symlink)")
                continue
            if not target.is_relative_to(root_resolved):
                issues.append(f"{rel} -> {target} (outside {root})")
    return issues


def _sha256_cached(path: Path) -> str:
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    cached = _HASH_CACHE.get(key)
    if cached is None:
        cached = common.sha256_file(path)
        _HASH_CACHE[key] = cached
    return cached


def collect_code_metadata(repo_root: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    file_count = 0
    total_bytes = 0
    missing: list[str] = []
    for entry in CODE_SYNC_ENTRIES:
        source = repo_root / entry.source
        if not source.exists():
            missing.append(entry.source)
            continue
        if entry.is_dir:
            for path in _walk_tree(source, entry.excludes):
                rel = path.relative_to(repo_root).as_posix()
                file_hash = common.sha256_file(path)
                digest.update(f"{rel}\0{file_hash}\n".encode())
                file_count += 1
                total_bytes += path.stat().st_size
        else:
            file_hash = common.sha256_file(source)
            digest.update(f"{entry.source}\0{file_hash}\n".encode())
            file_count += 1
            total_bytes += source.stat().st_size
    return {"sha256": digest.hexdigest(), "files": file_count, "bytes": total_bytes, "missing": missing}


def collect_artifact_metadata(repo_root: Path) -> tuple[dict[str, Any], list[str], list[str]]:
    entries_meta: dict[str, Any] = {}
    missing: list[str] = []
    issues: list[str] = []
    for entry in ARTIFACT_SYNC_ENTRIES:
        source = repo_root / entry.source
        if not source.exists():
            missing.append(entry.source)
            continue
        if entry.is_dir:
            external_symlinks = find_external_symlinks(source, entry.excludes)
            issues.extend(f"{entry.source}: {item}" for item in external_symlinks)
            files = _walk_tree(source, entry.excludes)
            source_resolved = source.resolve()
            total_bytes = 0
            for path in files:
                if path.is_symlink():
                    try:
                        target = path.resolve(strict=True)
                    except FileNotFoundError:
                        continue
                    if not target.is_relative_to(source_resolved):
                        continue
                    total_bytes += target.stat().st_size
                else:
                    total_bytes += path.stat().st_size
            entry_meta: dict[str, Any] = {
                "kind": "dir",
                "files": len(files),
                "bytes": total_bytes,
                "external_symlinks": external_symlinks,
            }
            if entry.source == VENDOR_EVAL_MODELS_SOURCE:
                required_files: dict[str, dict[str, Any]] = {}
                for rel in VENDOR_EVAL_MODELS_REQUIRED:
                    path = source / rel
                    if not path.is_file() or path.is_symlink() and not path.resolve().is_relative_to(source_resolved):
                        missing.append(f"{entry.source}/{rel} (required)")
                        continue
                    required_files[rel] = {"size": path.stat().st_size, "sha256": _sha256_cached(path)}
                entry_meta["required_files"] = required_files
            entries_meta[entry.source] = entry_meta
        else:
            entries_meta[entry.source] = {
                "kind": "file",
                "files": 1,
                "bytes": source.stat().st_size,
                "sha256": common.sha256_file(source),
            }
    return entries_meta, missing, issues


def _git_text(repo_dir: Path, args: Sequence[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            shell=False,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def collect_vendor_metadata(repo_root: Path) -> dict[str, Any]:
    vendor_dir = repo_root / "vendor" / "OmniVoice"
    head = _git_text(vendor_dir, ["rev-parse", "HEAD"])
    status = _git_text(vendor_dir, ["status", "--porcelain"])
    status_lines = [line for line in (status or "").splitlines() if line.strip()]
    lock_path = vendor_dir / "uv.lock"
    return {
        "git_head": head.strip() if head else None,
        "git_status_porcelain": status_lines,
        "uv_lock_modified": any("uv.lock" in line for line in status_lines),
        "uv_lock_sha256": common.sha256_file(lock_path) if lock_path.is_file() else None,
    }


def collect_repo_metadata(repo_root: Path) -> dict[str, Any]:
    head = _git_text(repo_root, ["rev-parse", "HEAD"])
    return {"git_head": head.strip() if head else None}


def _sync_action(
    host: str,
    layout: paths.ServerLayout,
    repo_root: Path,
    entry: SyncEntry,
    prefix: str,
) -> Action:
    local_source_arg = str(repo_root / entry.source)
    if entry.is_dir and not local_source_arg.endswith("/"):
        local_source_arg += "/"
    remote_dest = transport.remote_target(host, layout.project / entry.source, root=layout.root)
    argv = transport.rsync_argv(
        local_source_arg,
        remote_dest,
        excludes=entry.excludes,
        delete=entry.delete,
        dry_run=False,
        root=layout.root,
    )
    delete_note = "delete=scoped" if entry.delete else "delete=off"
    detail = (
        f"{entry.source}{'/' if entry.is_dir else ''} -> {remote_dest} "
        f"(excludes={len(entry.excludes)}, {delete_note})"
    )
    return Action(name=f"{prefix}:{entry.source}", argv=tuple(argv), detail=detail)


def sync_actions(host: str, layout: paths.ServerLayout, repo_root: Path) -> list[Action]:
    actions = [_sync_action(host, layout, repo_root, entry, "sync-code") for entry in CODE_SYNC_ENTRIES]
    actions.extend(
        _sync_action(host, layout, repo_root, entry, "sync-artifact") for entry in ARTIFACT_SYNC_ENTRIES
    )
    return actions


def verify_eval_models_action(
    host: str,
    layout: paths.ServerLayout,
    required_files: dict[str, dict[str, Any]],
) -> Action | None:
    if not required_files:
        return None
    body = [f"cd {q(layout.project.as_posix())}"]
    for rel in sorted(required_files):
        info = required_files[rel]
        remote_file = layout.project / VENDOR_EVAL_MODELS_SOURCE / rel
        paths.posix_within(layout.root, remote_file, allow_equal=False)
        body.extend(
            [
                f"P={q(remote_file.as_posix())}",
                f'[ -f "$P" ] || {{ echo "missing {rel}"; exit 50; }}',
                'SIZE="$(iso stat -c %s "$P")"',
                f'[ "$SIZE" = "{info["size"]}" ] || '
                f'{{ echo "size mismatch {rel}: $SIZE != {info["size"]}"; exit 51; }}',
                'SHA="$(iso sha256sum "$P")"',
                'SHA="${SHA%% *}"',
                f'[ "$SHA" = "{info["sha256"]}" ] || {{ echo "sha256 mismatch {rel}: $SHA"; exit 52; }}',
            ]
        )
    body.append('echo "vendor/eval_models weights verified"')
    return Action(
        name="verify-vendor-eval-models",
        argv=ssh_script_argv(host, layout, body),
        detail=f"verify {len(required_files)} vendor/eval_models files (existence, size, sha256)",
    )
