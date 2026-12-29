"""Export manifests, receipts and verification for pull/clean (stdlib only).

Groups are ``report`` (``artifacts/runs/experiments/<run-id>/report``), ``eval``
(``artifacts/runs/eval/<run-id>``) and ``train`` per checkpoint step
(``artifacts/runs/train/<run-id>/checkpoint-<step>``); group keys are ``report``,
``eval`` and ``train-<step>``. Paths are repo-relative POSIX paths from the project
root; ``exports.json`` stores each verified export's digest/fingerprint.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mita.remote import checkpoints, common, paths

SCHEMA_VERSION = 1
KIND = "remote_export_manifest"
GROUPS = ("report", "eval", "train")
_GROUP_ORDER = {"report": 0, "eval": 1, "train": 2}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(common.RemoteError):
    """Invalid manifest, export group or receipt."""


def group_prefix(run_id: str, group: str, step: int | None = None) -> str:
    """Repo-relative POSIX prefix for a manifest group."""
    paths.validate_run_id(run_id)
    if group == "train":
        if not isinstance(step, int) or isinstance(step, bool) or step <= 0:
            raise ManifestError(f"invalid checkpoint step {step!r}")
        return f"artifacts/runs/train/{run_id}/checkpoint-{step}"
    if group in ("eval", "report"):
        if step is not None:
            raise ManifestError(f"{group} group must not carry a step: {step!r}")
        if group == "eval":
            return f"artifacts/runs/eval/{run_id}"
        return f"artifacts/runs/experiments/{run_id}/report"
    raise ManifestError(f"unknown export group: {group!r}")


def group_key(group: str, step: int | None = None) -> str:
    group_prefix("x", group, step)
    return f"train-{step}" if group == "train" else group


def parse_group_key(key: str) -> tuple[str, int | None]:
    if key in ("report", "eval"):
        return key, None
    if isinstance(key, str) and key.startswith("train-"):
        suffix = key[len("train-") :]
        if suffix.isdigit() and int(suffix) > 0:
            return "train", int(suffix)
    raise ManifestError(f"invalid export group key: {key!r}")


def _group_dir(repo_root: Path, run_id: str, group: str, step: int | None) -> Path:
    prefix = group_prefix(run_id, group, step)
    return repo_root.joinpath(*prefix.split("/"))


def _entry_sort_key(entry: Mapping[str, Any]) -> tuple[str, int, str]:
    step = entry.get("step")
    return (str(entry.get("group")), -1 if step is None else int(step), str(entry.get("rel")))


def entries_digest(entries: Sequence[Mapping[str, Any]]) -> str:
    canonical = json.dumps(
        sorted(entries, key=_entry_sort_key), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _walk_tree(tree: Path, repo: Path, group: str, step: int | None) -> tuple[list[dict[str, Any]], str]:
    entries: list[dict[str, Any]] = []
    fingerprint = hashlib.sha256()
    rows: list[str] = []
    for dirpath, dirnames, filenames in os.walk(tree, followlinks=False):
        dirnames.sort()
        for name in [*dirnames, *filenames]:
            if (Path(dirpath) / name).is_symlink():
                raise ManifestError(f"symlink is not allowed in export tree: {Path(dirpath) / name}")
        for name in sorted(filenames):
            file_path = Path(dirpath) / name
            rel = file_path.relative_to(repo).as_posix()
            stat = file_path.stat()
            entries.append({
                "group": group, "step": step if group == "train" else None, "rel": rel,
                "size": stat.st_size, "sha256": common.sha256_file(file_path),
            })
            rows.append(f"{rel}\0{stat.st_size}\0{stat.st_mtime_ns}\n")
    for row in sorted(rows):
        fingerprint.update(row.encode("utf-8"))
    return entries, fingerprint.hexdigest()


def _checkpoint_steps(repo: Path, run_id: str, checkpoint_steps: Sequence[int] | None) -> list[int]:
    train_dir = repo / "artifacts" / "runs" / "train" / run_id
    if checkpoint_steps is None:
        return [int(item["step"]) for item in checkpoints.discover_checkpoints(train_dir) if item["complete"]]
    if isinstance(checkpoint_steps, (str, bytes)):
        raise ManifestError("checkpoint_steps must be a sequence of positive integers")
    steps: set[int] = set()
    for step in checkpoint_steps:
        if not isinstance(step, int) or isinstance(step, bool) or step <= 0:
            raise ManifestError(f"invalid checkpoint step {step!r}")
        steps.add(step)
    for step in sorted(steps):
        ckpt = train_dir / f"checkpoint-{step}"
        if not ckpt.is_dir():
            raise ManifestError(f"checkpoint-{step} not found under {train_dir}")
        problem = checkpoints.checkpoint_problem(ckpt)
        if problem:
            raise ManifestError(f"checkpoint-{step} is incomplete: {problem}")
    return sorted(steps)


def build_manifest(
    repo_root: str | os.PathLike[str],
    run_id: str,
    *,
    include_report: bool = True,
    include_eval: bool = True,
    checkpoint_steps: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Build an export manifest; ``checkpoint_steps=None`` discovers complete checkpoints."""
    repo = Path(repo_root)
    paths.validate_run_id(run_id)
    entries: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    def add_group(group: str, step: int | None) -> None:
        directory = _group_dir(repo, run_id, group, step)
        if not directory.is_dir():
            return
        tree_entries, fingerprint = _walk_tree(directory, repo, group, step)
        if not tree_entries:
            return
        entries.extend(tree_entries)
        summaries.append({
            "key": group_key(group, step), "group": group, "step": step,
            "prefix": group_prefix(run_id, group, step),
            "files": len(tree_entries), "bytes": sum(int(entry["size"]) for entry in tree_entries),
            "digest": entries_digest(tree_entries), "fingerprint": fingerprint,
        })

    for step in _checkpoint_steps(repo, run_id, checkpoint_steps):
        add_group("train", step)
    if include_eval:
        add_group("eval", None)
    if include_report:
        add_group("report", None)
    if not entries:
        raise ManifestError(f"nothing to export for {run_id}: requested groups have no files")
    entries.sort(key=_entry_sort_key)
    summaries.sort(key=lambda item: (_GROUP_ORDER[item["group"]], -1 if item["step"] is None else item["step"]))
    return {
        "schema_version": SCHEMA_VERSION, "kind": KIND, "created": common.now_utc(), "run_id": run_id,
        "groups": summaries, "entries": entries, "manifest_sha256": entries_digest(entries),
        "total_files": len(entries), "total_bytes": sum(int(entry["size"]) for entry in entries),
    }


def export_receipts_path(repo_root: str | os.PathLike[str], run_id: str) -> Path:
    from mita.remote import receipts

    return receipts.export_receipts_path(repo_root, run_id)


def load_exports(repo_root: str | os.PathLike[str], run_id: str) -> dict[str, Any]:
    from mita.remote import receipts

    return receipts.load_exports(repo_root, run_id)


def _valid_sha(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def _entry_core(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {key: entry[key] for key in ("group", "step", "rel", "size", "sha256")}


def _validate_groups(manifest: Mapping[str, Any], entries: list[dict[str, Any]]) -> None:
    summaries = manifest.get("groups")
    if not isinstance(summaries, list) or not summaries:
        raise ManifestError("manifest has no groups")
    grouped: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        grouped.setdefault(group_key(entry["group"], entry["step"]), []).append(_entry_core(entry))
    seen: set[str] = set()
    for summary in summaries:
        if not isinstance(summary, Mapping):
            raise ManifestError("manifest group summary must be an object")
        key = summary.get("key")
        kind, step = parse_group_key(key)
        if key in seen:
            raise ManifestError(f"duplicate manifest group: {key}")
        seen.add(key)
        if summary.get("group") != kind or summary.get("step") != step:
            raise ManifestError(f"manifest group {key} has inconsistent group/step")
        if summary.get("prefix") != group_prefix(manifest["run_id"], kind, step):
            raise ManifestError(f"manifest group {key} has invalid prefix")
        group_entries = grouped.get(key)
        if not group_entries:
            raise ManifestError(f"manifest group {key} has no entries")
        if not _valid_sha(summary.get("digest")) or summary.get("digest") != entries_digest(group_entries):
            raise ManifestError(f"manifest group {key} digest does not match entries")
        if not _valid_sha(summary.get("fingerprint")):
            raise ManifestError(f"manifest group {key} has invalid fingerprint")
        if summary.get("files") != len(group_entries):
            raise ManifestError(f"manifest group {key} files count does not match entries")
        if summary.get("bytes") != sum(int(entry["size"]) for entry in group_entries):
            raise ManifestError(f"manifest group {key} bytes do not match entries")
    if seen != set(grouped):
        raise ManifestError("manifest groups do not cover all entries")


def manifest_bindings(manifest: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Return validated ``key -> {digest, fingerprint}`` bindings from a manifest."""
    return {
        str(group["key"]): {"digest": str(group["digest"]), "fingerprint": str(group["fingerprint"])}
        for group in manifest["groups"]
    }


def record_export(
    repo_root: str | os.PathLike[str],
    run_id: str,
    groups: str | Sequence[str],
    *,
    manifest_sha256: str,
    bindings: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    from mita.remote import receipts

    return receipts.record_export(repo_root, run_id, groups, manifest_sha256=manifest_sha256, bindings=bindings)


def export_status(repo_root: str | os.PathLike[str], run_id: str, group: str) -> dict[str, Any]:
    from mita.remote import receipts

    return receipts.export_status(repo_root, run_id, group)


def _safe_rel_parts(rel: Any) -> list[str]:
    if not isinstance(rel, str) or not rel or "\\" in rel or rel.startswith("/") or "\x00" in rel:
        raise ManifestError(f"unsafe manifest path: {rel!r}")
    parts = [part for part in rel.split("/") if part != ""]
    if not parts or any(part in {".", ".."} or ":" in part for part in parts):
        raise ManifestError(f"unsafe manifest path: {rel!r}")
    return parts


def validate_manifest(
    manifest: Mapping[str, Any],
    *,
    local_root: str | os.PathLike[str] | None = None,
) -> list[dict[str, Any]]:
    """Validate a manifest and return normalized entries; rejects tampering and path escapes."""
    if not isinstance(manifest, Mapping):
        raise ManifestError("manifest must be an object")
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("kind") != KIND:
        raise ManifestError("unsupported manifest schema_version/kind")
    run_id = paths.validate_run_id(manifest.get("run_id"), "run_id")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ManifestError("manifest has no entries")
    validated: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ManifestError("manifest entry must be an object")
        group = entry.get("group")
        step = entry.get("step")
        rel = entry.get("rel")
        parts = _safe_rel_parts(rel)
        if group == "train":
            prefix = group_prefix(run_id, "train", step)
        elif group in ("eval", "report"):
            if step is not None:
                raise ManifestError(f"manifest {group} entry must not carry a step: {rel!r}")
            prefix = group_prefix(run_id, group)
        else:
            raise ManifestError(f"unknown manifest entry group: {group!r}")
        prefix_parts = prefix.split("/")
        if parts[: len(prefix_parts)] != prefix_parts or len(parts) <= len(prefix_parts):
            raise ManifestError(f"manifest path {rel!r} is outside expected group prefix {prefix!r}")
        if rel in seen:
            raise ManifestError(f"duplicate manifest path: {rel!r}")
        seen.add(rel)
        if local_root is not None:
            try:
                paths.local_path_within(local_root, rel)
            except paths.PathError as exc:
                raise ManifestError(f"manifest path escapes local root: {exc}") from exc
        size = entry.get("size")
        sha = entry.get("sha256")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ManifestError(f"manifest entry has invalid size: {rel!r}")
        if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
            raise ManifestError(f"manifest entry has invalid sha256: {rel!r}")
        validated.append({
            "group": group, "step": step if group == "train" else None, "rel": rel,
            "prefix": prefix, "size": size, "sha256": sha,
        })
    expected_digest = manifest.get("manifest_sha256")
    if not isinstance(expected_digest, str) or expected_digest != entries_digest(entries):
        raise ManifestError("manifest_sha256 does not match entries")
    if manifest.get("total_files", len(entries)) != len(entries):
        raise ManifestError("total_files does not match entries")
    if manifest.get("total_bytes", sum(e["size"] for e in validated)) != sum(e["size"] for e in validated):
        raise ManifestError("total_bytes does not match entries")
    _validate_groups(manifest, validated)
    return validated


def local_entry_status(
    entry: Mapping[str, Any],
    local_root: str | os.PathLike[str],
    *,
    verify: bool = True,
) -> str:
    """Status of a validated manifest entry: ok/missing/not_file/size_mismatch/sha_mismatch."""
    try:
        target = paths.local_path_within(local_root, entry["rel"])
    except paths.PathError as exc:
        raise ManifestError(f"manifest path escapes local root: {exc}") from exc
    try:
        info = target.lstat()
    except OSError:
        return "missing"
    if not stat.S_ISREG(info.st_mode):
        return "not_file"
    try:
        if info.st_size != entry["size"]:
            return "size_mismatch"
        if verify and common.sha256_file(target) != entry["sha256"]:
            return "sha_mismatch"
    except OSError:
        return "missing"
    return "ok"
