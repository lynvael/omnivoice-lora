"""Export receipts and manifest-bound verification for pull/clean (stdlib only)."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mita.remote import common, manifests, paths

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _valid_sha(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def export_receipts_path(repo_root: str | os.PathLike[str], run_id: str) -> Path:
    paths.validate_run_id(run_id)
    return Path(repo_root) / "artifacts" / "runs" / "experiments" / run_id / "exports.json"


def load_exports(repo_root: str | os.PathLike[str], run_id: str) -> dict[str, Any]:
    path = export_receipts_path(repo_root, run_id)
    if not path.is_file():
        return {"schema_version": manifests.SCHEMA_VERSION, "run_id": run_id, "updated_at": None, "groups": {}}
    doc = common.read_json(path)
    if not isinstance(doc, dict) or not isinstance(doc.get("groups"), dict):
        raise manifests.ManifestError(f"invalid exports file: {path}")
    return doc


def record_export(
    repo_root: str | os.PathLike[str],
    run_id: str,
    groups: str | Sequence[str],
    *,
    manifest_sha256: str,
    bindings: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Record receipts for ``groups`` only if server files still match the manifest bindings."""
    repo = Path(repo_root)
    paths.validate_run_id(run_id)
    keys = [groups] if isinstance(groups, str) else list(groups)
    if not keys:
        raise manifests.ManifestError("record_export requires at least one group key")
    if len(set(keys)) != len(keys):
        raise manifests.ManifestError("record_export has duplicate group keys")
    if not _valid_sha(manifest_sha256):
        raise manifests.ManifestError("record_export requires a valid manifest_sha256")
    if not isinstance(bindings, Mapping) or set(bindings) != set(keys):
        raise manifests.ManifestError("record_export bindings must cover exactly the requested groups")
    expected: dict[str, tuple[str, str]] = {}
    for key in keys:
        binding = bindings[key]
        digest = binding.get("digest") if isinstance(binding, Mapping) else None
        fingerprint = binding.get("fingerprint") if isinstance(binding, Mapping) else None
        if not _valid_sha(digest) or not _valid_sha(fingerprint):
            raise manifests.ManifestError(f"invalid manifest binding for {key}")
        expected[key] = (digest, fingerprint)

    scanned: list[tuple[str, str, int | None, list[dict[str, Any]], str, str]] = []
    all_entries: list[dict[str, Any]] = []
    problems: list[str] = []
    for key in keys:
        group, step = manifests.parse_group_key(key)
        directory = manifests._group_dir(repo, run_id, group, step)
        if not directory.is_dir():
            problems.append(f"{key} is missing from server")
            continue
        try:
            tree_entries, fingerprint = manifests._walk_tree(directory, repo, group, step)
        except manifests.ManifestError as exc:
            problems.append(f"{key}: {exc}")
            continue
        digest = manifests.entries_digest(tree_entries)
        want_digest, want_fingerprint = expected[key]
        if fingerprint != want_fingerprint:
            problems.append(f"{key} files changed since manifest (fingerprint mismatch)")
        elif digest != want_digest:
            problems.append(f"{key} contents changed since manifest (digest mismatch)")
        scanned.append((key, group, step, tree_entries, fingerprint, digest))
        all_entries.extend(tree_entries)
    if not problems and manifests.entries_digest(all_entries) != manifest_sha256:
        problems.append("manifest_sha256 does not match current server files")
    if problems:
        raise manifests.ManifestError(
            "server files changed since manifest; refusing to record export receipts: " + "; ".join(problems)
        )
    doc = load_exports(repo, run_id)
    now = common.now_utc()
    for key, group, step, tree_entries, fingerprint, digest in scanned:
        doc["groups"][key] = {
            "key": key, "group": group, "step": step, "prefix": manifests.group_prefix(run_id, group, step),
            "recorded_at": now, "digest": digest, "fingerprint": fingerprint,
            "files": len(tree_entries), "bytes": sum(int(entry["size"]) for entry in tree_entries),
        }
    doc["schema_version"] = manifests.SCHEMA_VERSION
    doc["run_id"] = run_id
    doc["updated_at"] = now
    common.atomic_write_json(export_receipts_path(repo, run_id), doc)
    return doc


def _receipt(doc: Mapping[str, Any], group: str, step: int | None) -> Mapping[str, Any] | None:
    receipt = (doc.get("groups") or {}).get(manifests.group_key(group, step))
    return receipt if isinstance(receipt, Mapping) else None


def export_status(repo_root: str | os.PathLike[str], run_id: str, group: str) -> dict[str, Any]:
    """Compare the recorded export receipt for ``group`` with current server files."""
    repo = Path(repo_root)
    paths.validate_run_id(run_id)
    kind, step = manifests.parse_group_key(group)
    key = manifests.group_key(kind, step)
    receipt = _receipt(load_exports(repo, run_id), kind, step)
    if receipt is None:
        return {"group": key, "exported": False, "matches": False, "reason": "not exported", "recorded": None}
    directory = manifests._group_dir(repo, run_id, kind, step)
    if not directory.is_dir():
        return {
            "group": key, "exported": True, "matches": False,
            "reason": "missing on server", "recorded": dict(receipt),
        }
    tree_entries, fingerprint = manifests._walk_tree(directory, repo, kind, step)
    digest = manifests.entries_digest(tree_entries)
    current = {
        "files": len(tree_entries), "bytes": sum(int(entry["size"]) for entry in tree_entries),
        "digest": digest, "fingerprint": fingerprint,
    }
    if receipt.get("fingerprint") != fingerprint:
        reason: str | None = "files changed since export (fingerprint mismatch)"
    elif receipt.get("digest") != digest:
        reason = "file contents changed since export (digest mismatch)"
    else:
        reason = None
    return {
        "group": key, "exported": True, "matches": reason is None,
        "reason": reason, "recorded": dict(receipt), "current": current,
    }
