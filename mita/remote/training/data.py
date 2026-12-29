"""Linux data-config preparation and data path validation (stdlib only)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mita.remote import common

CANONICAL_DATA_CONFIG = "data_config.json"


class DataError(common.RemoteError):
    """Invalid source data config/lists or missing shard files."""


@dataclass(frozen=True)
class LinuxData:
    data_config: Path
    manifests: dict[str, tuple[Path, ...]]
    rows: int
    shards: int


def _extract_artifacts_relative(raw: str, label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise DataError(f"{label}: empty path")
    normalized = raw.strip().replace("\\", "/")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise DataError(f"{label}: path contains '..': {raw!r}")
    try:
        idx = parts.index("artifacts")
    except ValueError as exc:
        raise DataError(f"{label}: path has no 'artifacts' segment: {raw!r}") from exc
    rel_parts = parts[idx:]
    if any(":" in part for part in rel_parts):
        raise DataError(f"{label}: Windows drive/colon left in relative path: {raw!r}")
    return "/".join(rel_parts)


def _resolve_under_repo(repo_root: Path, raw: str, label: str) -> Path:
    rel = _extract_artifacts_relative(raw, label)
    candidate = (repo_root / rel).resolve()
    root_resolved = repo_root.resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise DataError(f"{label}: path escapes repository root: {raw!r} -> {candidate}")
    if not candidate.is_file():
        raise DataError(f"{label}: mapped path does not exist: {candidate} (from {raw!r})")
    return candidate


def load_data_config(repo_root: str | Path, data_config: str | Path | None = None) -> tuple[Path, dict[str, Any]]:
    root = Path(repo_root).resolve()
    source = root / "configs" / CANONICAL_DATA_CONFIG if data_config is None else Path(data_config).resolve()
    if not source.is_file():
        raise DataError(f"data config not found: {source}")
    if not source.is_relative_to(root):
        raise DataError(f"data config outside repository root {root}: {source}")
    try:
        doc = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataError(f"cannot parse data config {source}: {exc}") from exc
    if not isinstance(doc, dict):
        raise DataError(f"data config must be a JSON object: {source}")
    if not isinstance(doc.get("train"), list) or not doc["train"]:
        raise DataError(f"data config has no train entries: {source}")
    return source, doc


def _read_manifest(repo_root: Path, source_lst: Path, label: str) -> tuple[list[str], int, list[tuple[str, str]]]:
    if not source_lst.is_file():
        raise DataError(f"{label}: source data.lst not found: {source_lst}")
    try:
        raw_lines = source_lst.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise DataError(f"{label}: cannot read {source_lst}: {exc}") from exc
    out_lines: list[str] = []
    sample_count = 0
    shard_pairs: list[tuple[str, str]] = []
    for lineno, line in enumerate(raw_lines, 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 4:
            raise DataError(
                f"{label}: {source_lst}:{lineno}: expected 4 fields (tar jsonl count duration), got {len(parts)}"
            )
        tar_raw, jsonl_raw, count_tok, duration_tok = parts
        try:
            count = int(count_tok)
        except ValueError as exc:
            raise DataError(f"{label}: {source_lst}:{lineno}: invalid count {count_tok!r}") from exc
        if count <= 0:
            raise DataError(f"{label}: {source_lst}:{lineno}: count must be positive, got {count}")
        try:
            duration = float(duration_tok)
        except ValueError as exc:
            raise DataError(f"{label}: {source_lst}:{lineno}: invalid duration {duration_tok!r}") from exc
        if not math.isfinite(duration) or duration < 0.0:
            raise DataError(f"{label}: {source_lst}:{lineno}: invalid duration {duration_tok!r}")
        tar = _resolve_under_repo(repo_root, tar_raw, f"{label}:{lineno}:tar")
        jsonl = _resolve_under_repo(repo_root, jsonl_raw, f"{label}:{lineno}:jsonl")
        tar_posix, jsonl_posix = tar.as_posix(), jsonl.as_posix()
        if "\\" in tar_posix or "\\" in jsonl_posix:
            raise DataError(f"{label}: {source_lst}:{lineno}: backslash left in rewritten path")
        out_lines.append(" ".join((tar_posix, jsonl_posix, count_tok, duration_tok)))
        sample_count += count
        shard_pairs.append((tar_posix, jsonl_posix))
    if not out_lines:
        raise DataError(f"{label}: source data.lst has no shard rows: {source_lst}")
    return out_lines, sample_count, shard_pairs


def validate_data_sources(repo_root: str | Path, data_config: str | Path | None = None) -> dict[str, Any]:
    """Validate the canonical data config and all referenced manifests/shards without writing."""
    root = Path(repo_root).resolve()
    source, doc = load_data_config(root, data_config)
    total_rows = 0
    manifests = 0
    unique_shards: set[tuple[str, str]] = set()
    for key, value in doc.items():
        if key not in ("train", "dev"):
            continue
        if not isinstance(value, list):
            raise DataError(f"data config {key!r} must be a list: {source}")
        if key == "train" and not value:
            raise DataError(f"data config has no train entries: {source}")
        for item_idx, item in enumerate(value):
            if not isinstance(item, dict) or not isinstance(item.get("manifest_path"), list):
                raise DataError(f"data config {key}[{item_idx}] missing manifest_path list: {source}")
            for man_idx, man_raw in enumerate(item["manifest_path"]):
                label = f"{key}[{item_idx}].manifest_path[{man_idx}]"
                source_lst = _resolve_under_repo(root, str(man_raw), label)
                lines, sample_count, shard_pairs = _read_manifest(root, source_lst, f"{key}[{item_idx}]")
                if not lines:
                    raise DataError(f"{label}: empty manifest")
                total_rows += sample_count
                manifests += 1
                unique_shards.update(shard_pairs)
    return {"data_config": source, "rows": total_rows, "shards": len(unique_shards), "manifests": manifests}


def prepare_linux_data(
    repo_root: str | Path,
    out_dir: str | Path,
    data_config: str | Path | None = None,
) -> LinuxData:
    """Write Linux-path ``data_config.json`` and manifest ``*.lst`` files under ``out_dir``.

    The first generated manifest is ``data.lst``; additional manifests use
    ``data_<split>.lst`` / ``data_<split>_<n>.lst`` in the same directory.
    """
    root = Path(repo_root).resolve()
    source, doc = load_data_config(root, data_config)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    out_resolved = out.resolve()
    generated: dict[str, Any] = {}
    all_manifests: dict[str, list[Path]] = {"train": [], "dev": []}
    total_rows = 0
    unique_shards: set[tuple[str, str]] = set()
    used_names: set[str] = set()

    def next_name(split: str) -> str:
        if "data.lst" not in used_names:
            used_names.add("data.lst")
            return "data.lst"
        base = f"data_{split}.lst"
        name = base
        counter = 2
        while name in used_names:
            name = f"data_{split}_{counter}.lst"
            counter += 1
        used_names.add(name)
        return name

    for key, value in doc.items():
        if key not in ("train", "dev"):
            generated[key] = value
            continue
        if not isinstance(value, list):
            raise DataError(f"data config {key!r} must be a list: {source}")
        new_items = []
        for item_idx, item in enumerate(value):
            if not isinstance(item, dict) or not isinstance(item.get("manifest_path"), list):
                raise DataError(f"data config {key}[{item_idx}] missing manifest_path list: {source}")
            new_paths = []
            for man_idx, man_raw in enumerate(item["manifest_path"]):
                label = f"{key}[{item_idx}].manifest_path[{man_idx}]"
                source_lst = _resolve_under_repo(root, str(man_raw), label)
                lines, sample_count, shard_pairs = _read_manifest(root, source_lst, f"{key}[{item_idx}]")
                out_lst = out_resolved / next_name(key)
                out_lst.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
                new_paths.append(out_lst.as_posix())
                all_manifests.setdefault(key, []).append(out_lst)
                total_rows += sample_count
                unique_shards.update(shard_pairs)
            new_item = dict(item)
            new_item["manifest_path"] = new_paths
            new_items.append(new_item)
        if key == "train" and not new_items:
            raise DataError(f"data config has no train entries: {source}")
        generated[key] = new_items

    out_config = out_resolved / CANONICAL_DATA_CONFIG
    out_config.write_text(json.dumps(generated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return LinuxData(
        data_config=out_config,
        manifests={split: tuple(items) for split, items in all_manifests.items()},
        rows=total_rows,
        shards=len(unique_shards),
    )


def validate_data_paths(data_config: str | Path, allowed_root: str | Path) -> dict[str, Any]:
    """Validate a generated Linux data config, its lists and every tar/jsonl shard path."""
    config_path = Path(data_config)
    root = Path(allowed_root).resolve()
    problems: list[str] = []

    def within(path: Path) -> bool:
        resolved = path.resolve()
        return resolved == root or root in resolved.parents

    if not config_path.is_file():
        return {"ok": False, "problems": [f"data config not found: {config_path}"], "manifests": [], "rows": 0}
    if not within(config_path):
        return {
            "ok": False,
            "problems": [f"data config path outside allowed root {root}: {config_path}"],
            "manifests": [],
            "rows": 0,
        }
    try:
        doc = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "problems": [f"cannot parse data config {config_path}: {exc}"], "manifests": [], "rows": 0}
    if not isinstance(doc, dict):
        return {
            "ok": False,
            "problems": [f"data config must be a JSON object: {config_path}"],
            "manifests": [],
            "rows": 0,
        }

    manifests: list[dict[str, Any]] = []
    total_rows = 0
    seen_train = False
    for split in ("train", "dev"):
        items = doc.get(split, [])
        if not isinstance(items, list):
            problems.append(f"data config {split!r} must be a list")
            continue
        for item_idx, item in enumerate(items):
            if not isinstance(item, dict) or not isinstance(item.get("manifest_path"), list):
                problems.append(f"data config {split}[{item_idx}] missing manifest_path list")
                continue
            for man_idx, man_raw in enumerate(item["manifest_path"]):
                label = f"{split}[{item_idx}].manifest_path[{man_idx}]"
                if not isinstance(man_raw, str) or not man_raw:
                    problems.append(f"{label}: invalid path {man_raw!r}")
                    continue
                if "\\" in man_raw:
                    problems.append(f"{label}: Windows backslash in data config path {man_raw!r}")
                man_path = Path(man_raw)
                if not man_path.is_absolute():
                    problems.append(f"{label}: manifest path must be absolute: {man_raw!r}")
                    continue
                if not within(man_path):
                    problems.append(f"{label}: manifest path outside allowed root {root}: {man_path.as_posix()}")
                    continue
                if not man_path.is_file():
                    problems.append(f"{label}: manifest not found: {man_path}")
                    continue
                if split == "train":
                    seen_train = True
                n_rows = 0
                try:
                    lines = man_path.read_text(encoding="utf-8").splitlines()
                except OSError as exc:
                    problems.append(f"{label}: cannot read {man_path}: {exc}")
                    continue
                for lineno, line in enumerate(lines, 1):
                    if not line.strip():
                        continue
                    parts = line.split()
                    if len(parts) != 4:
                        problems.append(f"{label}: {man_path.name}:{lineno}: expected 4 fields, got {len(parts)}")
                        continue
                    tar_raw, jsonl_raw, count_tok, duration_tok = parts
                    try:
                        count = int(count_tok)
                        if count <= 0:
                            problems.append(f"{label}: {man_path.name}:{lineno}: count must be positive")
                    except ValueError:
                        problems.append(f"{label}: {man_path.name}:{lineno}: invalid count {count_tok!r}")
                    try:
                        duration = float(duration_tok)
                        if not math.isfinite(duration) or duration < 0.0:
                            problems.append(f"{label}: {man_path.name}:{lineno}: invalid duration {duration_tok!r}")
                    except ValueError:
                        problems.append(f"{label}: {man_path.name}:{lineno}: invalid duration {duration_tok!r}")
                    for kind, raw in (("tar", tar_raw), ("jsonl", jsonl_raw)):
                        if "\\" in raw:
                            problems.append(f"{label}: {man_path.name}:{lineno}: backslash in {kind} path {raw!r}")
                        target = Path(raw)
                        if not target.is_absolute():
                            problems.append(f"{label}: {man_path.name}:{lineno}: {kind} path not absolute: {raw!r}")
                            continue
                        if not within(target):
                            problems.append(
                                f"{label}: {man_path.name}:{lineno}: {kind} path outside allowed root {root}: {raw}"
                            )
                            continue
                        if not target.is_file():
                            problems.append(f"{label}: {man_path.name}:{lineno}: {kind} file missing: {target}")
                    n_rows += 1
                manifests.append({"split": split, "path": man_path.as_posix(), "rows": n_rows})
                total_rows += n_rows
    if not seen_train:
        problems.append("data config has no readable train manifest")
    if total_rows == 0:
        problems.append("data lists contain no shard rows")
    return {"ok": not problems, "problems": problems, "manifests": manifests, "rows": total_rows}
