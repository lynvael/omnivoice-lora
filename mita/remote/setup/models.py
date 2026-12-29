"""Hugging Face model cache: definitions, verified copy and snapshot download."""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mita.remote import common

HF_OMNIVOICE_REPO_ID = "k2-fsa/OmniVoice"
HF_OMNIVOICE_CACHE_NAME = "models--k2-fsa--OmniVoice"
HF_OMNIVOICE_REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)
HF_OMNIVOICE_REQUIRED_DIRS = ("audio_tokenizer",)

EVAL_ASR_REPO_ID = "Systran/faster-whisper-large-v3"
EVAL_ASR_REQUIRED_FILES = ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json")

QWEN_REPO_ID = "Qwen/Qwen3-0.6B"
QWEN_REQUIRED_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")

_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


class HfCacheError(RuntimeError):
    """HF cache copy/verification failed."""


@dataclass(frozen=True)
class HfCacheCopyResult:
    copied: bool
    already_current: bool
    files_verified: int
    bytes_verified: int
    expanded_links: tuple[str, ...] = ()
    snapshot_revisions: tuple[str, ...] = ()
    snapshot_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "copied": self.copied,
            "already_current": self.already_current,
            "files_verified": self.files_verified,
            "bytes_verified": self.bytes_verified,
            "expanded_links": list(self.expanded_links),
            "snapshot_revisions": list(self.snapshot_revisions),
            "snapshot_path": self.snapshot_path,
        }


def find_complete_snapshot(
    model_dir: Path,
    required_files: Sequence[str],
    required_dirs: Sequence[str],
) -> tuple[Path | None, list[str], tuple[str, ...]]:
    snapshots_dir = model_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return None, ["snapshots/ missing"], ()
    candidates: list[Path] = []
    refs_main = model_dir / "refs" / "main"
    if refs_main.is_file():
        revision = refs_main.read_text(encoding="utf-8").strip()
        if revision:
            candidates.append(snapshots_dir / revision)
    for path in sorted(snapshots_dir.iterdir()):
        if path.is_dir() and path not in candidates:
            candidates.append(path)
    revisions = tuple(path.name for path in candidates if path.is_dir())
    last_missing: list[str] = ["no snapshot directories"]
    for snap in candidates:
        if not snap.is_dir():
            last_missing = [f"snapshot {snap.name} missing"]
            continue
        missing = [name for name in required_files if not (snap / name).is_file()]
        for name in required_dirs:
            target = snap / name
            if not target.is_dir() or not any(target.iterdir()):
                missing.append(f"{name}/")
        if not missing:
            return snap, [], revisions
        last_missing = [f"{snap.name}: {', '.join(missing)}"]
    return None, last_missing, revisions


def _copy_entry(
    src_path: Path,
    dest_path: Path,
    source_root: Path,
    dest_root: Path,
    expanded: list[str],
) -> None:
    source_resolved = source_root.resolve()
    if src_path.is_symlink():
        raw_target = os.readlink(src_path)
        target = Path(raw_target)
        if not target.is_absolute():
            target = (src_path.parent / target).resolve()
        else:
            target = target.resolve()
        if not target.is_relative_to(source_resolved):
            raise HfCacheError(f"external symlink not allowed: {src_path} -> {raw_target}")
        if not target.exists():
            raise HfCacheError(f"broken symlink: {src_path} -> {raw_target}")
        dest_target = dest_root / target.relative_to(source_resolved)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if dest_path.exists() or dest_path.is_symlink():
            if dest_path.is_dir() and not dest_path.is_symlink():
                shutil.rmtree(dest_path)
            else:
                dest_path.unlink()
        link_value = os.path.relpath(dest_target, dest_path.parent)
        try:
            os.symlink(link_value, dest_path, target_is_directory=target.is_dir())
        except OSError:
            if target.is_dir():
                shutil.copytree(target, dest_path)
            else:
                shutil.copy2(target, dest_path)
            expanded.append(src_path.relative_to(source_root).as_posix())
        return
    if src_path.is_dir():
        dest_path.mkdir(parents=True, exist_ok=True)
        for child in sorted(src_path.iterdir(), key=lambda p: p.name):
            _copy_entry(child, dest_path / child.name, source_root, dest_root, expanded)
        return
    if src_path.is_file():
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dest_path)
        return
    raise HfCacheError(f"unsupported file type in HF cache: {src_path}")


def tree_manifest(model_root: Path) -> dict[str, tuple[int, str]]:
    root_resolved = model_root.resolve()
    manifest: dict[str, tuple[int, str]] = {}
    hash_cache: dict[Path, str] = {}

    def file_hash(target: Path) -> str:
        resolved = target.resolve()
        if resolved not in hash_cache:
            hash_cache[resolved] = common.sha256_file(resolved)
        return hash_cache[resolved]

    def visit(path: Path, rel: str) -> None:
        if path.is_symlink():
            try:
                target = path.resolve(strict=True)
            except FileNotFoundError as exc:
                raise HfCacheError(f"broken symlink: {path}") from exc
            if not target.is_relative_to(root_resolved):
                raise HfCacheError(f"symlink escapes cache dir: {path} -> {target}")
            if target.is_dir():
                raise HfCacheError(f"symlinked directory is not supported: {path}")
            manifest[rel] = (target.stat().st_size, file_hash(target))
            return
        if path.is_dir():
            for child in sorted(path.iterdir(), key=lambda p: p.name):
                visit(child, f"{rel}/{child.name}".lstrip("/"))
            return
        if path.is_file():
            manifest[rel] = (path.stat().st_size, file_hash(path))
            return
        raise HfCacheError(f"unsupported file type in HF cache: {path}")

    if not model_root.is_dir():
        raise HfCacheError(f"model cache dir missing: {model_root}")
    visit(model_root, "")
    return manifest


def copy_hf_cache_model(
    source_model_dir: str | os.PathLike[str],
    dest_model_dir: str | os.PathLike[str],
    *,
    required_files: Sequence[str] = HF_OMNIVOICE_REQUIRED_FILES,
    required_dirs: Sequence[str] = HF_OMNIVOICE_REQUIRED_DIRS,
) -> HfCacheCopyResult:
    """Copy one HF cache model directory read-only into a self-contained, verified destination."""
    source = Path(source_model_dir)
    dest = Path(dest_model_dir)
    if not source.is_dir():
        raise HfCacheError(f"source model cache dir missing: {source}")
    if source.resolve() == dest.resolve():
        raise HfCacheError("source and destination HF cache dirs are identical")
    source_snapshot, missing, revisions = find_complete_snapshot(source, required_files, required_dirs)
    if source_snapshot is None:
        raise HfCacheError(f"source snapshot incomplete: {'; '.join(missing)}")
    source_manifest = tree_manifest(source)
    if dest.exists():
        try:
            dest_snapshot, _missing, _revs = find_complete_snapshot(dest, required_files, required_dirs)
            if dest_snapshot is not None and tree_manifest(dest) == source_manifest:
                bytes_total = sum(size for size, _ in source_manifest.values())
                return HfCacheCopyResult(
                    copied=False,
                    already_current=True,
                    files_verified=len(source_manifest),
                    bytes_verified=bytes_total,
                    snapshot_revisions=revisions,
                    snapshot_path=dest_snapshot.relative_to(dest).as_posix(),
                )
        except (HfCacheError, OSError):
            pass
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.parent / f"{dest.name}.tmp-{os.getpid()}"
    if temp.exists():
        shutil.rmtree(temp)
    expanded: list[str] = []
    try:
        temp.mkdir(parents=True)
        for child in sorted(source.iterdir(), key=lambda p: p.name):
            _copy_entry(child, temp / child.name, source, temp, expanded)
        dest_snapshot, dest_missing, _ = find_complete_snapshot(temp, required_files, required_dirs)
        if dest_snapshot is None:
            raise HfCacheError(f"copied snapshot incomplete: {'; '.join(dest_missing)}")
        snapshot_rel = dest_snapshot.relative_to(temp).as_posix()
        dest_manifest = tree_manifest(temp)
        if dest_manifest != source_manifest:
            only_source = sorted(set(source_manifest) - set(dest_manifest))[:5]
            only_dest = sorted(set(dest_manifest) - set(source_manifest))[:5]
            changed = sorted(
                rel
                for rel in source_manifest.keys() & dest_manifest.keys()
                if source_manifest[rel] != dest_manifest[rel]
            )[:5]
            raise HfCacheError(
                f"HF cache verification mismatch: only_source={only_source} only_dest={only_dest} changed={changed}"
            )
        if dest.exists():
            if dest.is_dir() and not dest.is_symlink():
                shutil.rmtree(dest)
            else:
                dest.unlink()
        os.replace(temp, dest)
    except Exception:
        if temp.exists():
            shutil.rmtree(temp, ignore_errors=True)
        raise
    bytes_total = sum(size for size, _ in dest_manifest.values())
    return HfCacheCopyResult(
        copied=True,
        already_current=False,
        files_verified=len(dest_manifest),
        bytes_verified=bytes_total,
        expanded_links=tuple(expanded),
        snapshot_revisions=revisions,
        snapshot_path=snapshot_rel,
    )


def _dir_size_following_links(root: Path) -> int:
    seen: set[Path] = set()
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        for name in filenames:
            path = Path(dirpath) / name
            try:
                target = path.resolve(strict=True)
            except OSError:
                continue
            if target in seen or not target.is_file():
                continue
            seen.add(target)
            total += target.stat().st_size
    return total


def ensure_hf_snapshot(
    repo_id: str,
    required_files: Sequence[str] = (),
    *,
    required_dirs: Sequence[str] = (),
) -> dict[str, Any]:
    """Download one HF repo into the isolated project cache if not already complete."""
    if not _REPO_ID_RE.fullmatch(repo_id):
        raise ValueError(f"invalid HF repo id: {repo_id!r}")
    from huggingface_hub import snapshot_download

    def complete(path: Path) -> bool:
        if not path.is_dir():
            return False
        if any(not (path / name).is_file() for name in required_files):
            return False
        return all((path / name).is_dir() for name in required_dirs)

    try:
        local_path = Path(snapshot_download(repo_id, local_files_only=True))
        if complete(local_path):
            return {
                "repo_id": repo_id,
                "skipped": True,
                "path": str(local_path),
                "bytes": _dir_size_following_links(local_path),
                "required_files": list(required_files),
            }
    except Exception:
        pass
    downloaded = Path(snapshot_download(repo_id))
    if not complete(downloaded):
        missing = [name for name in required_files if not (downloaded / name).is_file()]
        missing.extend(name for name in required_dirs if not (downloaded / name).is_dir())
        raise HfCacheError(f"downloaded HF snapshot incomplete for {repo_id}: missing {missing}")
    return {
        "repo_id": repo_id,
        "skipped": False,
        "path": str(downloaded),
        "bytes": _dir_size_following_links(downloaded),
        "required_files": list(required_files),
    }

def detect_qwen_requirement(configs_dir: Path) -> dict[str, Any]:
    """Inspect train configs: Qwen weights are needed only when init_from_checkpoint is empty."""
    config_paths = sorted(configs_dir.glob("train_config_*.json"))
    requiring: list[str] = []
    checked: list[str] = []
    for path in config_paths:
        checked.append(path.name)
        try:
            cfg = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            requiring.append(path.name)
            continue
        if cfg.get("init_from_checkpoint"):
            continue
        llm = cfg.get("llm_name_or_path")
        if not isinstance(llm, str) or not llm:
            requiring.append(path.name)
            continue
        if not Path(llm).is_dir():
            requiring.append(path.name)
    return {"checked": checked, "requiring": requiring, "required": bool(requiring)}
