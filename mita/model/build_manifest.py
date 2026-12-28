r"""Private build manifest (``build.json``), two-phase finalization, and publisher validation.

A build directory ``artifacts/models/<build-id>/`` holds the exact HF public layout plus a private
``build.json`` that is never uploaded:

    models/                  full merged fp32 HF model + full audio tokenizer
    models_compact_pruned/   fp16 LLM, decode-only tokenizer, pruned text vocab
    models_gguf/             F16 / Q8_0 / Q4_K_M GGUF + F32 decode-only tokenizer
    build/                   windows-x64 (or other platform) binary packages + README.md
    README.md                HF model card
    build.json               private manifest (this module)

Two-phase lifecycle:
  * rebuild_models writes ``status: "incomplete"`` after its outputs verify (files may be partial:
    no binaries/package dir yet).
  * ``finalize`` validates the complete HF layout and binary package checksums, hashes every public
    file, and atomically rewrites ``build.json`` with ``status: "complete"`` and a fresh
    ``inventoried_at``. ``finalize --legacy`` is the one-time path for a build migrated before the
    manifest existed: it derives partial provenance from the existing ``*_meta.json`` records and
    never rewrites the public payload.

Schema (``schema_version: 1``):

    {
      "schema_version": 1,
      "build_id": "<directory name>",
      "status": "incomplete" | "complete",       # physical publish readiness
      "created_at": "<UTC ISO-8601>",
      "inventoried_at": "<UTC ISO-8601>" | null,
      "provenance": {
        "status": "verified" | "partial" | "unknown",   # lineage confidence (independent of status)
        "origin": "rebuild_models" | "legacy_migration",
        "source": {kind, id, available, path, sha256, bytes, adapter_config, recorded, verified},
        "base": {spec, resolved_path, repo, commit, model_safetensors_sha256,
                 model_safetensors_bytes, recorded, verified},
        "transformations": {pipeline: [{step, tool, record, ...}], settings: {...}},
        "tool_revisions": {...},
        "recorded": {...},                     # legacy: historical claims copied from *_meta.json
        "verified": {...},                     # what this tool independently checked now
        "limitations": ["..."]
      },
      "files": {"<build-relative POSIX path>": {"sha256": "<64 hex>", "bytes": <int>}}
    }

``files`` covers only the public payload (everything under models/, models_compact_pruned/,
models_gguf/, build/ plus top-level README.md); ``build.json`` itself is excluded. In a
``verified`` source/base block, top-level sha256/bytes are values hashed from the actual files;
``recorded`` holds values copied from historical metadata and is never silently promoted to
``verified``. Missing historical values stay absent/null instead of being invented.

CLI (stdlib only; works with the project venv):

    python -m mita.model.build_manifest finalize --build-dir DIR [--legacy] [--yes]
    python -m mita.model.build_manifest validate --build-dir DIR [--quick | --verify-hashes]

``finalize`` is a dry-run unless ``--yes``. ``validate`` (for the publisher) defaults to full hash
verification and exits 0 on success, 1 on any problem.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # pyright: ignore[reportAttributeAccessIssue]

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mita import paths  # noqa: E402

SCHEMA_VERSION = 1
MANIFEST_FILENAME = "build.json"
STATUS_INCOMPLETE = "incomplete"
STATUS_COMPLETE = "complete"
STATUSES = (STATUS_INCOMPLETE, STATUS_COMPLETE)
PROVENANCE_STATUSES = ("verified", "partial", "unknown")
ORIGIN_REBUILD = "rebuild_models"
ORIGIN_LEGACY = "legacy_migration"

MODELS = "models"
PRUNED = "models_compact_pruned"
GGUF = "models_gguf"
BUILD = "build"
README = "README.md"
PUBLIC_DIRS = (MODELS, PRUNED, GGUF, BUILD)
PUBLIC_TOP_FILES = (README,)

GGUF_BASE_F16 = "omnivoice-mita-base-F16.gguf"
GGUF_BASE_Q8 = "omnivoice-mita-base-Q8_0.gguf"
GGUF_BASE_Q4 = "omnivoice-mita-base-Q4_K_M.gguf"
GGUF_TOKENIZER = "omnivoice-mita-tokenizer-F32.gguf"
GGUF_FILES = (GGUF_BASE_F16, GGUF_BASE_Q8, GGUF_BASE_Q4, GGUF_TOKENIZER)
MODELS_REQUIRED = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "audio_tokenizer/config.json",
    "audio_tokenizer/model.safetensors",
)
PRUNED_REQUIRED = (
    "prune_meta.json",
    "model.safetensors",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "audio_tokenizer/config.json",
    "audio_tokenizer/model.safetensors",
)
PACKAGE_VERSION = "VERSION.txt"
PACKAGE_SUMS = "SHA256SUMS.txt"
PACKAGE_VERSION_REQUIRED = ("fork", "commit", "upstream", "ggml", "backend", "platform")
PACKAGE_CONSISTENT_KEYS = ("fork", "commit", "upstream", "ggml", "platform")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HF_SNAPSHOT_RE = re.compile(
    r"models--(?P<ns>[^/\\]+?)--(?P<repo>[^/\\]+?)[/\\]+snapshots[/\\]+(?P<commit>[^/\\]+)",
    re.IGNORECASE,
)


class BuildManifestError(RuntimeError):
    """Expected manifest/finalize failure."""


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_file_size(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def hf_snapshot_identity(path_text: str | None) -> tuple[str | None, str | None]:
    """(namespace/repo, commit) from an HF cache snapshot path, else (None, None)."""
    if not path_text:
        return None, None
    m = _HF_SNAPSHOT_RE.search(str(path_text).replace("\\", "/"))
    if not m:
        return None, None
    return f"{m.group('ns')}/{m.group('repo')}", m.group("commit")


# ---------------------------------------------------------------- promoted-build protection
def promoted_build_conflict(target: Path) -> str | None:
    """Reason string if a write target overlaps a promoted build dir, else None."""
    target_abs = Path(target).resolve()
    for build_dir in paths.promoted_build_paths():
        if paths.paths_overlap(target_abs, build_dir):
            build_id = build_dir.name
            return (
                f"target {target_abs} overlaps promoted build {build_id!r} ({build_dir}) — "
                "use a new build ID instead"
            )
    return None


# ---------------------------------------------------------------- path / schema helpers
def _entry_name_error(name: object) -> str | None:
    if not isinstance(name, str) or not name:
        return f"empty or non-string file name {name!r}"
    if any(ch in name for ch in ("/", "\\", ":", "\x00")):
        return f"unsafe file name {name!r}"
    if name in {".", ".."} or name.endswith((".", " ")):
        return f"odd file name {name!r}"
    return None


def _relative_path_error(rel: object) -> str | None:
    if not isinstance(rel, str) or not rel:
        return f"path must be a non-empty string, got {rel!r}"
    if "\\" in rel or "\x00" in rel or rel.startswith("/") or ":" in rel:
        return f"unsafe or non-POSIX path {rel!r}"
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return f"path {rel!r} contains empty or dot segments"
    if any(p.endswith((".", " ")) for p in parts):
        return f"path {rel!r} has a component ending in '.' or space"
    return None


def is_public_rel(rel: str) -> bool:
    return rel in PUBLIC_TOP_FILES or rel.split("/", 1)[0] in PUBLIC_DIRS


def _files_map_problems(files: object, *, where: str = "files") -> list[str]:
    problems: list[str] = []
    if not isinstance(files, dict):
        return [f"{where}: expected a JSON object"]
    for rel in sorted(files):
        err = _relative_path_error(rel)
        if err:
            problems.append(f"{where}: {err}")
            continue
        if rel == MANIFEST_FILENAME:
            problems.append(f"{where}: must not include the private manifest {MANIFEST_FILENAME!r}")
            continue
        if not is_public_rel(rel):
            problems.append(f"{where}: path is outside the public payload: {rel!r}")
            continue
        entry = files[rel]
        if not isinstance(entry, dict):
            problems.append(f"{where}.{rel}: expected a JSON object")
            continue
        sha = entry.get("sha256")
        if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
            problems.append(f"{where}.{rel}: invalid sha256 {sha!r}")
        size = entry.get("bytes")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            problems.append(f"{where}.{rel}: invalid bytes {size!r}")
    return problems


def _validate_provenance(prov: object) -> list[str]:
    problems: list[str] = []
    if not isinstance(prov, dict):
        return ["provenance: expected a JSON object"]
    status = prov.get("status")
    if status not in PROVENANCE_STATUSES:
        problems.append(f"provenance.status: expected one of {list(PROVENANCE_STATUSES)}, got {status!r}")
    origin = prov.get("origin")
    if not isinstance(origin, str) or not origin:
        problems.append(f"provenance.origin: expected a non-empty string, got {origin!r}")
    for key, typ in (
        ("source", dict),
        ("base", dict),
        ("transformations", dict),
        ("tool_revisions", dict),
        ("limitations", list),
    ):
        if not isinstance(prov.get(key), typ):
            problems.append(f"provenance.{key}: expected {typ.__name__}, got {type(prov.get(key)).__name__}")
    source = prov.get("source")
    if isinstance(source, dict):
        if not isinstance(source.get("kind"), str) or not source.get("kind"):
            problems.append("provenance.source.kind: expected a non-empty string")
        if not isinstance(source.get("id"), str) or not source.get("id"):
            problems.append("provenance.source.id: expected a non-empty string")
        if not isinstance(source.get("available"), bool):
            problems.append("provenance.source.available: expected a bool")
        sha = source.get("sha256")
        if sha is not None and (not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha)):
            problems.append(f"provenance.source.sha256: invalid value {sha!r}")
    limitations = prov.get("limitations")
    if isinstance(limitations, list) and any(not isinstance(x, str) for x in limitations):
        problems.append("provenance.limitations: expected a list of strings")
    return problems


def validate_manifest_doc(doc: object, build_dir: Path, *, require_complete: bool = True) -> list[str]:
    """Schema/form validation of a build.json document (no filesystem payload checks)."""
    if not isinstance(doc, dict):
        return ["build.json: expected a JSON object"]
    problems: list[str] = []
    version = doc.get("schema_version")
    if isinstance(version, bool) or version != SCHEMA_VERSION:
        problems.append(f"schema_version: unsupported value {version!r} (expected {SCHEMA_VERSION})")
    build_id = doc.get("build_id")
    try:
        checked = paths.validate_build_id(build_id)
    except ValueError as exc:
        problems.append(f"build_id: {exc}")
    else:
        if checked != build_dir.name:
            problems.append(
                f"build_id: manifest names {checked!r} but build directory is {build_dir.name!r}"
            )
    status = doc.get("status")
    if status not in STATUSES:
        problems.append(f"status: unexpected value {status!r}")
    elif require_complete and status != STATUS_COMPLETE:
        problems.append(f"status: build is {status!r}; finalize it first (expected {STATUS_COMPLETE!r})")
    if not isinstance(doc.get("created_at"), str) or not doc.get("created_at"):
        problems.append("created_at: expected a non-empty string")
    inv = doc.get("inventoried_at")
    if status == STATUS_COMPLETE:
        if not isinstance(inv, str) or not inv:
            problems.append("inventoried_at: required for a complete build")
    elif inv is not None and (not isinstance(inv, str) or not inv):
        problems.append("inventoried_at: expected null or a non-empty string")
    problems.extend(_validate_provenance(doc.get("provenance")))
    problems.extend(_files_map_problems(doc.get("files")))
    return problems


# ---------------------------------------------------------------- topology / packages
def _required_files_problems(base: Path, required: tuple[str, ...], label: str) -> list[str]:
    problems: list[str] = []
    for rel in required:
        p = base / rel
        if not p.is_file():
            problems.append(f"missing required file: {label}/{rel}")
        elif p.stat().st_size == 0:
            problems.append(f"empty required file: {label}/{rel}")
    return problems


def check_topology(build_dir: Path) -> list[str]:
    """Validate the exact HF public layout plus optional private build.json."""
    build_dir = Path(build_dir)
    if not build_dir.is_dir():
        return [f"build dir not found: {build_dir}"]
    problems: list[str] = []
    expected_top = set(PUBLIC_DIRS) | set(PUBLIC_TOP_FILES) | {MANIFEST_FILENAME}
    for entry in sorted(build_dir.iterdir(), key=lambda p: p.name):
        name = entry.name
        if name not in expected_top:
            problems.append(f"unexpected top-level entry: {name}")
            continue
        if entry.is_symlink():
            problems.append(f"top-level entry is a symlink: {name}")
            continue
        if name in PUBLIC_DIRS:
            if not entry.is_dir():
                problems.append(f"required directory missing or not a directory: {name}/")
        elif not entry.is_file():
            problems.append(f"required file missing or not a file: {name}")
    for name in sorted(expected_top):
        if name == MANIFEST_FILENAME:
            continue
        if not (build_dir / name).exists():
            problems.append(f"missing required top-level entry: {name}")
    if (build_dir / MANIFEST_FILENAME).exists() and not (build_dir / MANIFEST_FILENAME).is_file():
        problems.append(f"{MANIFEST_FILENAME}: exists and is not a regular file")
    if (build_dir / README).is_file() and (build_dir / README).stat().st_size == 0:
        problems.append(f"{README}: file is empty")
    build_root = build_dir / BUILD
    if build_root.is_dir():
        build_readme = build_root / README
        if not build_readme.is_file():
            problems.append(f"missing required file: {BUILD}/{README}")
        elif build_readme.stat().st_size == 0:
            problems.append(f"{BUILD}/{README}: file is empty")

    models = build_dir / MODELS
    if models.is_dir():
        problems.extend(_required_files_problems(models, MODELS_REQUIRED, MODELS))
    pruned = build_dir / PRUNED
    if pruned.is_dir():
        problems.extend(_required_files_problems(pruned, PRUNED_REQUIRED, PRUNED))
    gguf = build_dir / GGUF
    if gguf.is_dir():
        entries = sorted(p.name for p in gguf.iterdir())
        expected = sorted(GGUF_FILES)
        if entries != expected:
            problems.append(f"{GGUF}/: expected exactly {expected}, found {entries}")
        for name in GGUF_FILES:
            p = gguf / name
            if not p.is_file():
                continue
            if p.stat().st_size == 0:
                problems.append(f"{GGUF}/{name}: file is empty")
                continue
            with open(p, "rb") as f:
                magic = f.read(4)
            if magic != b"GGUF":
                problems.append(f"{GGUF}/{name}: magic {magic!r} != b'GGUF'")
    return problems


def _parse_sha256sums(path: Path) -> tuple[dict[str, str], list[str]]:
    listed: dict[str, str] = {}
    errs: list[str] = []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return listed, [f"unreadable: {exc}"]
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip("\r")
        if not line:
            continue
        m = re.fullmatch(r"([0-9a-fA-F]{64})  (.+)", line)
        if not m:
            errs.append(f"line {lineno}: malformed checksum line")
            continue
        digest, name = m.group(1).lower(), m.group(2)
        bad = _entry_name_error(name)
        if bad:
            errs.append(f"line {lineno}: {bad}")
            continue
        if name == PACKAGE_SUMS:
            errs.append(f"line {lineno}: lists {PACKAGE_SUMS} itself")
            continue
        if name in listed:
            errs.append(f"line {lineno}: duplicate entry for {name}")
            continue
        listed[name] = digest
    return listed, errs


def _parse_version_txt(path: Path) -> tuple[dict[str, str], list[str]]:
    errs: list[str] = []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return {}, [f"unreadable: {exc}"]
    lines = [ln.rstrip("\r") for ln in text.splitlines()]
    if not lines or not lines[0].strip():
        return {}, ["missing header line"]
    fields: dict[str, str] = {"header": lines[0].strip()}
    for lineno, line in enumerate(lines[1:], 2):
        if not line.strip():
            continue
        if ":" not in line:
            errs.append(f"line {lineno}: expected 'key: value'")
            continue
        key, value = line.split(":", 1)
        k = key.strip().lower()
        if not k:
            errs.append(f"line {lineno}: empty key")
            continue
        if k in fields:
            errs.append(f"line {lineno}: duplicate key {k!r}")
            continue
        fields[k] = value.strip()
    for req in PACKAGE_VERSION_REQUIRED:
        if not fields.get(req):
            errs.append(f"missing required field {req!r}")
    commit = fields.get("commit")
    if commit and not re.fullmatch(r"[0-9a-fA-F]{7,40}", commit):
        errs.append(f"commit is not a hex revision: {commit!r}")
    return fields, errs


def _scan_packages(build_dir: Path, *, verify_hashes: bool) -> tuple[dict[str, dict[str, str]], list[str]]:
    build_root = build_dir / BUILD
    versions: dict[str, dict[str, str]] = {}
    problems: list[str] = []
    if not build_root.is_dir():
        return versions, [f"missing required directory: {BUILD}/"]
    pkg_dirs: list[Path] = []
    for d in sorted(p for p in build_root.rglob("*") if p.is_dir()):
        rel = d.relative_to(build_dir).as_posix()
        if d.is_symlink():
            problems.append(f"symlink not allowed under {BUILD}/: {rel}")
            continue
        if (d / PACKAGE_VERSION).is_file() or (d / PACKAGE_SUMS).is_file():
            pkg_dirs.append(d)
    covered = [d.resolve() for d in pkg_dirs]
    for f in sorted(p for p in build_root.rglob("*") if p.is_file()):
        rel = f.relative_to(build_root).as_posix()
        if rel == README:
            continue
        if f.is_symlink():
            problems.append(f"symlink not allowed under {BUILD}/: {rel}")
            continue
        if not any(f.resolve().is_relative_to(root) for root in covered):
            problems.append(
                f"unexpected file under {BUILD}/ (not {BUILD}/{README} or inside a package dir): {BUILD}/{rel}"
            )
    if not pkg_dirs:
        problems.append(
            f"no binary package found under {BUILD}/ "
            f"(expected <platform>-<arch>/<backend>/ with {PACKAGE_VERSION} + {PACKAGE_SUMS})"
        )
    for pkg in pkg_dirs:
        rel_pkg = pkg.relative_to(build_root).as_posix()
        prefix = f"{BUILD}/{rel_pkg}"
        vpath, spath = pkg / PACKAGE_VERSION, pkg / PACKAGE_SUMS
        if not vpath.is_file():
            problems.append(f"{prefix}: missing {PACKAGE_VERSION}")
        if not spath.is_file():
            problems.append(f"{prefix}: missing {PACKAGE_SUMS}")
        entries: dict[str, Path] = {}
        for entry in sorted(pkg.iterdir()):
            if entry.is_symlink():
                problems.append(f"{prefix}: symlink not allowed: {entry.name}")
            elif entry.is_dir():
                problems.append(f"{prefix}: unexpected directory in package dir: {entry.name}")
            elif entry.is_file():
                entries[entry.name] = entry
            else:
                problems.append(f"{prefix}: unsupported entry: {entry.name}")
        if spath.is_file():
            listed, sum_errs = _parse_sha256sums(spath)
            for err in sum_errs:
                problems.append(f"{prefix}/{PACKAGE_SUMS}: {err}")
            actual_names = set(entries) - {PACKAGE_SUMS}
            for name in sorted(set(listed) - actual_names):
                problems.append(f"{prefix}: {PACKAGE_SUMS} lists missing file: {name}")
            for name in sorted(actual_names - set(listed)):
                problems.append(f"{prefix}: file not listed in {PACKAGE_SUMS}: {name}")
            if verify_hashes:
                for name in sorted(set(listed) & actual_names):
                    digest, _ = sha256_file_size(entries[name])
                    if digest != listed[name]:
                        problems.append(f"{prefix}: checksum mismatch for {name}")
        if vpath.is_file():
            parsed, ver_errs = _parse_version_txt(vpath)
            for err in ver_errs:
                problems.append(f"{prefix}/{PACKAGE_VERSION}: {err}")
            if parsed:
                versions[rel_pkg] = parsed
                backend_name = rel_pkg.rsplit("/", 1)[-1]
                backend = parsed.get("backend", "").lower()
                if backend and not backend.startswith(backend_name.lower()):
                    problems.append(
                        f"{prefix}/{PACKAGE_VERSION}: backend {parsed.get('backend')!r} "
                        f"does not match package directory {backend_name!r}"
                    )
    for key in PACKAGE_CONSISTENT_KEYS:
        vals = {rel: v.get(key) for rel, v in versions.items() if v.get(key)}
        if len(set(vals.values())) > 1:
            problems.append(f"binary packages disagree on {PACKAGE_VERSION} {key!r}: {vals}")
    return versions, problems


def verify_package_checksums(build_dir: Path, *, verify_hashes: bool = True) -> list[str]:
    _, problems = _scan_packages(Path(build_dir), verify_hashes=verify_hashes)
    return problems


def read_package_versions(build_dir: Path) -> dict[str, dict[str, str]]:
    versions, _ = _scan_packages(Path(build_dir), verify_hashes=False)
    return versions


# ---------------------------------------------------------------- inventory
def inventory_public_files(build_dir: Path, *, hash_files: bool = True) -> dict[str, dict[str, Any]]:
    """Hash every public file (build-relative POSIX path -> {sha256, bytes}); excludes build.json."""
    build_dir = Path(build_dir)
    root = build_dir.resolve()
    files: dict[str, dict[str, Any]] = {}

    def add_file(p: Path, rel: str) -> None:
        if p.is_symlink():
            raise BuildManifestError(f"symlink not allowed in public payload: {rel}")
        err = _relative_path_error(rel)
        if err:
            raise BuildManifestError(err)
        if not is_public_rel(rel):
            raise BuildManifestError(f"path outside public payload: {rel!r}")
        try:
            p.resolve().relative_to(root)
        except (OSError, ValueError) as exc:
            raise BuildManifestError(f"path escapes build dir: {rel!r}") from exc
        if not p.is_file():
            raise BuildManifestError(f"not a regular file: {rel!r}")
        if hash_files:
            digest, size = sha256_file_size(p)
        else:
            digest, size = "", p.stat().st_size
        files[rel] = {"sha256": digest, "bytes": size}

    for rel in PUBLIC_TOP_FILES:
        p = build_dir / rel
        if p.exists():
            add_file(p, rel)
    for top in PUBLIC_DIRS:
        base = build_dir / top
        if not base.exists():
            continue
        if base.is_symlink():
            raise BuildManifestError(f"symlink not allowed in public payload: {top}")
        if not base.is_dir():
            raise BuildManifestError(f"not a directory: {top}")
        for p in sorted(base.rglob("*")):
            rel = p.relative_to(build_dir).as_posix()
            if p.is_symlink():
                raise BuildManifestError(f"symlink not allowed in public payload: {rel}")
            if p.is_dir():
                continue
            add_file(p, rel)
    return {k: files[k] for k in sorted(files)}


# ---------------------------------------------------------------- read/write
def manifest_path(build_dir: Path) -> Path:
    return Path(build_dir) / MANIFEST_FILENAME


def load_manifest(build_dir: Path) -> dict:
    path = manifest_path(build_dir)
    if not path.is_file():
        raise BuildManifestError(f"build manifest missing: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BuildManifestError(f"build manifest invalid: {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise BuildManifestError(f"build manifest invalid: {path}: expected a JSON object")
    return doc


def write_manifest_atomic(build_dir: Path, doc: dict) -> Path:
    build_dir = Path(build_dir)
    path = manifest_path(build_dir)
    if path.exists() and not path.is_file():
        raise BuildManifestError(f"{path} exists and is not a regular file")
    tmp = build_dir / f".{MANIFEST_FILENAME}.tmp-{os.getpid()}"
    data = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    try:
        tmp.write_text(data, encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


def write_incomplete_manifest(
    build_dir: Path, *, provenance: dict, files: dict[str, dict[str, Any]]
) -> dict:
    """Write the rebuild-phase private manifest (status incomplete; files may be partial)."""
    build_dir = Path(build_dir)
    problems = _validate_provenance(provenance)
    problems.extend(_files_map_problems(files))
    try:
        build_id = paths.validate_build_id(build_dir.name)
    except ValueError as exc:
        problems.append(f"build_dir name: {exc}")
        build_id = build_dir.name
    if problems:
        raise BuildManifestError("; ".join(problems))
    doc = {
        "schema_version": SCHEMA_VERSION,
        "build_id": build_id,
        "status": STATUS_INCOMPLETE,
        "created_at": now_iso(),
        "inventoried_at": None,
        "provenance": provenance,
        "files": files,
    }
    write_manifest_atomic(build_dir, doc)
    return doc


def _incomplete_payload_problems(
    existing: dict, inventory: dict[str, dict[str, Any]]
) -> list[str]:
    """Problems where final payload no longer matches the rebuild-stage incomplete manifest."""
    problems: list[str] = []
    recorded = existing.get("files")
    if not isinstance(recorded, dict):
        return ["incomplete manifest files: expected a JSON object"]
    recorded_public: dict[str, dict[str, Any]] = {}
    for rel, entry in recorded.items():
        if (
            not isinstance(rel, str)
            or _relative_path_error(rel)
            or rel == MANIFEST_FILENAME
            or not is_public_rel(rel)
            or not isinstance(entry, dict)
        ):
            continue
        recorded_public[rel] = entry
    for rel in sorted(recorded_public):
        rec = recorded_public[rel]
        actual = inventory.get(rel)
        if actual is None:
            problems.append(f"incomplete manifest records missing file: {rel}")
            continue
        if rec.get("bytes") != actual.get("bytes"):
            problems.append(
                f"file size changed since rebuild: {rel} "
                f"(incomplete manifest {rec.get('bytes')!r}, actual {actual.get('bytes')!r})"
            )
        elif rec.get("sha256") != actual.get("sha256"):
            problems.append(f"file hash changed since rebuild: {rel}")
    for rel in sorted(set(inventory) - set(recorded_public)):
        if not rel.startswith(f"{BUILD}/"):
            problems.append(f"unexpected file outside {BUILD}/ not recorded in incomplete manifest: {rel}")
    return problems


def finalize_build(build_dir: Path, *, legacy: bool = False, write: bool = False) -> dict[str, Any]:
    """Validate layout/packages/inventory and return (optionally write) the complete manifest."""
    build_dir = Path(build_dir)
    result: dict[str, Any] = {
        "build_dir": str(build_dir),
        "manifest_path": str(manifest_path(build_dir)),
        "mode": "legacy" if legacy else "normal",
        "problems": [],
        "manifest": None,
        "written": False,
        "file_count": 0,
        "total_bytes": 0,
    }
    if not build_dir.is_dir():
        result["problems"] = [f"build dir not found: {build_dir}"]
        return result
    problems: list[str] = []
    existing: dict | None = None
    mpath = manifest_path(build_dir)
    if legacy:
        if mpath.exists():
            problems.append(f"--legacy refuses to overwrite existing manifest: {mpath}")
    else:
        protected = paths.protected_write_reason(build_dir)
        if protected:
            problems.append(f"refusing to finalize: {protected}")
        if not mpath.is_file():
            problems.append(f"missing private manifest (run rebuild_models first): {mpath}")
        else:
            try:
                existing = load_manifest(build_dir)
            except BuildManifestError as exc:
                problems.append(str(exc))
            if existing is not None:
                problems.extend(validate_manifest_doc(existing, build_dir, require_complete=False))
                status = existing.get("status")
                if status == STATUS_COMPLETE:
                    problems.append(f"existing manifest is already complete; refusing to rewrite: {mpath}")
                elif status != STATUS_INCOMPLETE:
                    problems.append(
                        f"existing manifest status must be {STATUS_INCOMPLETE!r} before finalize "
                        f"(got {status!r})"
                    )
    problems.extend(check_topology(build_dir))
    versions, pkg_problems = _scan_packages(build_dir, verify_hashes=True)
    problems.extend(pkg_problems)
    inventory: dict[str, dict[str, Any]] | None
    try:
        inventory = inventory_public_files(build_dir, hash_files=True)
    except BuildManifestError as exc:
        problems.append(str(exc))
        inventory = None
    prov: dict | None = None
    if legacy:
        if inventory is not None:
            prov, cross_problems = _legacy_provenance(build_dir, inventory, versions)
            if cross_problems:
                problems.extend(cross_problems)
    elif existing is not None:
        if inventory is not None:
            problems.extend(_incomplete_payload_problems(existing, inventory))
        prov = existing.get("provenance") if isinstance(existing.get("provenance"), dict) else None
    if problems or inventory is None or prov is None:
        result["problems"] = problems
        return result
    now = now_iso()
    if legacy:
        final = {
            "schema_version": SCHEMA_VERSION,
            "build_id": build_dir.name,
            "status": STATUS_COMPLETE,
            "created_at": now,
            "inventoried_at": now,
            "provenance": prov,
            "files": inventory,
        }
    else:
        assert existing is not None
        final = {
            "schema_version": SCHEMA_VERSION,
            "build_id": build_dir.name,
            "status": STATUS_COMPLETE,
            "created_at": existing.get("created_at") or now,
            "inventoried_at": now,
            "provenance": prov,
            "files": inventory,
        }
    final_problems = validate_manifest_doc(final, build_dir, require_complete=True)
    if final_problems:
        result["problems"] = final_problems
        return result
    result["manifest"] = final
    result["file_count"] = len(inventory)
    result["total_bytes"] = sum(int(e["bytes"]) for e in inventory.values())
    if write:
        result["manifest_path"] = str(write_manifest_atomic(build_dir, final))
        result["written"] = True
    return result


# ---------------------------------------------------------------- legacy provenance
def _entry_matches(recorded: object, actual: dict[str, Any] | None) -> bool:
    if not isinstance(recorded, dict) or actual is None:
        return False
    if recorded.get("sha256") != actual.get("sha256"):
        return False
    if "bytes" in recorded and recorded.get("bytes") != actual.get("bytes"):
        return False
    return True


def _source_id_from_path(path_text: str | None) -> str:
    if not path_text:
        return "unknown"
    parts = [p for p in str(path_text).replace("\\", "/").split("/") if p]
    if not parts:
        return "unknown"
    if len(parts) >= 2:
        return f"{parts[-2]}/{parts[-1]}"
    return parts[0]


def _load_meta_json(path: Path, label: str, problems: list[str]) -> dict | None:
    if not path.is_file():
        problems.append(f"missing legacy metadata file: {label}")
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        problems.append(f"cannot parse {label}: {exc}")
        return None
    if not isinstance(doc, dict):
        problems.append(f"{label}: expected a JSON object")
        return None
    return doc


def _legacy_provenance(
    build_dir: Path,
    inventory: dict[str, dict[str, Any]],
    packages: dict[str, dict[str, str]],
) -> tuple[dict | None, list[str]]:
    problems: list[str] = []
    merge_models_path = build_dir / MODELS / "merge_meta.json"
    merge_pruned_path = build_dir / PRUNED / "merge_meta.json"
    merge_meta = _load_meta_json(merge_models_path, "models/merge_meta.json", problems)
    merge_pruned = _load_meta_json(merge_pruned_path, "models_compact_pruned/merge_meta.json", problems)
    compact = _load_meta_json(
        build_dir / PRUNED / "compact_meta.json", "models_compact_pruned/compact_meta.json", problems
    )
    prune = _load_meta_json(
        build_dir / PRUNED / "prune_meta.json", "models_compact_pruned/prune_meta.json", problems
    )
    if merge_meta is None or merge_pruned is None or compact is None or prune is None:
        return None, problems
    if merge_models_path.read_bytes() != merge_pruned_path.read_bytes():
        problems.append("models/merge_meta.json and models_compact_pruned/merge_meta.json differ")

    cross: dict[str, bool] = {}

    def note(ok: bool, label: str, message: str) -> None:
        if not ok:
            problems.append(message)
        else:
            cross[label] = True

    merge_out = merge_meta.get("output") if isinstance(merge_meta.get("output"), dict) else {}
    actual_models_model = inventory.get("models/model.safetensors")
    if isinstance(merge_out.get("model_safetensors_sha256"), str):
        note(
            bool(actual_models_model) and merge_out["model_safetensors_sha256"] == actual_models_model["sha256"],
            "merge_output_model_sha256",
            "models/merge_meta.json model_safetensors_sha256 does not match models/model.safetensors",
        )
    if isinstance(merge_out.get("model_safetensors_bytes"), int):
        note(
            bool(actual_models_model) and merge_out["model_safetensors_bytes"] == actual_models_model["bytes"],
            "merge_output_model_bytes",
            "models/merge_meta.json model_safetensors_bytes does not match models/model.safetensors",
        )
    merge_files = merge_out.get("files")
    if isinstance(merge_files, list):
        ok = True
        for item in merge_files:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                problems.append("models/merge_meta.json output.files: malformed entry")
                ok = False
                continue
            rel = f"{MODELS}/{item['name']}"
            actual = inventory.get(rel)
            if actual is None:
                problems.append(f"models/merge_meta.json records a missing file: {rel}")
                ok = False
                continue
            if isinstance(item.get("bytes"), int) and actual["bytes"] != item["bytes"]:
                problems.append(f"models/merge_meta.json bytes for {rel} do not match the actual file")
                ok = False
        note(ok, "merge_output_files", "models/merge_meta.json output.files mismatch")

    built_from = compact.get("built_from")
    if isinstance(built_from, dict):
        ok = True
        for key, recorded in built_from.items():
            actual = inventory.get(f"{MODELS}/{key}")
            if not _entry_matches(recorded, actual):
                problems.append(f"compact_meta.json built_from.{key} does not match models/{key}")
                ok = False
        note(ok, "compact_built_from", "compact_meta.json built_from mismatch")

    prune_source = prune.get("source") if isinstance(prune.get("source"), dict) else {}
    prune_source_files = prune_source.get("files") if isinstance(prune_source.get("files"), dict) else {}
    compact_out = compact.get("output")
    if isinstance(compact_out, dict):
        ok = True
        for key, recorded in compact_out.items():
            if not isinstance(recorded, dict):
                problems.append(f"compact_meta.json output.{key}: malformed entry")
                ok = False
                continue
            if key in prune_source_files:
                rec = prune_source_files[key]
                if not isinstance(rec, dict) or (
                    rec.get("sha256") != recorded.get("sha256") or rec.get("bytes") != recorded.get("bytes")
                ):
                    problems.append(f"compact_meta.json output.{key} disagrees with prune_meta.json source.files")
                    ok = False
            if key != "model.safetensors":
                actual = inventory.get(f"{PRUNED}/{key}")
                if not _entry_matches(recorded, actual):
                    problems.append(f"compact_meta.json output.{key} does not match {PRUNED}/{key}")
                    ok = False
        note(ok, "compact_output", "compact_meta.json output mismatch")

    prune_gates = prune.get("gates") if isinstance(prune.get("gates"), dict) else {}
    copied = prune_gates.get("copied_files")
    if isinstance(copied, dict):
        ok = True
        for rel, recorded in copied.items():
            actual = inventory.get(f"{PRUNED}/{rel}")
            if not _entry_matches(recorded, actual):
                problems.append(f"prune_meta.json copied_files.{rel} does not match {PRUNED}/{rel}")
                ok = False
        note(ok, "prune_copied_files", "prune_meta.json copied_files mismatch")

    audio_files = prune_gates.get("audio_tokenizer_files")
    if isinstance(audio_files, dict):
        ok = True
        for rel, recorded in audio_files.items():
            actual = inventory.get(f"{PRUNED}/audio_tokenizer/{rel}")
            if not _entry_matches(recorded, actual):
                problems.append(
                    f"prune_meta.json audio_tokenizer_files.{rel} does not match {PRUNED}/audio_tokenizer/{rel}"
                )
                ok = False
        note(ok, "prune_audio_tokenizer_files", "prune_meta.json audio_tokenizer_files mismatch")

    if prune_source_files:
        unchanged: set[str] = set()
        if isinstance(copied, dict):
            unchanged |= set(copied)
        if isinstance(audio_files, dict):
            unchanged |= {f"audio_tokenizer/{rel}" for rel in audio_files}
        ok = True
        for rel in sorted(unchanged):
            recorded = prune_source_files.get(rel)
            actual = inventory.get(f"{PRUNED}/{rel}")
            if not _entry_matches(recorded, actual):
                problems.append(f"prune_meta.json source.files.{rel} does not match unchanged {PRUNED}/{rel}")
                ok = False
        note(ok, "prune_source_unchanged", "prune_meta.json source.files mismatch")

    # ---- source checkpoint: recorded claims vs availability now
    ckpt = merge_meta.get("checkpoint") if isinstance(merge_meta.get("checkpoint"), dict) else {}
    ckpt_path = ckpt.get("path") if isinstance(ckpt.get("path"), str) else None
    source_id = _source_id_from_path(ckpt_path)
    candidates: list[Path] = []
    if ckpt_path:
        candidates.append(Path(ckpt_path))
    if source_id != "unknown":
        candidates.append(paths.runs_root() / "train" / Path(*source_id.split("/")))
    source_dir = next((c for c in candidates if c.is_dir()), None)
    verified_source: dict[str, Any] = {}
    if source_dir is not None:
        adapter = source_dir / "adapter_model.safetensors"
        if adapter.is_file():
            adapter_sha, adapter_bytes = sha256_file_size(adapter)
            verified_source["path"] = str(source_dir)
            verified_source["adapter_sha256"] = adapter_sha
            verified_source["adapter_bytes"] = adapter_bytes
            rec_sha = ckpt.get("adapter_sha256")
            if isinstance(rec_sha, str) and rec_sha != adapter_sha:
                problems.append("recorded checkpoint adapter_sha256 does not match the available checkpoint")
            rec_bytes = ckpt.get("adapter_bytes")
            if isinstance(rec_bytes, int) and rec_bytes != adapter_bytes:
                problems.append("recorded checkpoint adapter_bytes does not match the available checkpoint")
        config_path = source_dir / "adapter_config.json"
        if config_path.is_file():
            cfg_sha, cfg_bytes = sha256_file_size(config_path)
            verified_source["adapter_config_sha256"] = cfg_sha
            verified_source["adapter_config_bytes"] = cfg_bytes
    source_available = "adapter_sha256" in verified_source
    recorded_source: dict[str, Any] = {"from": "models/merge_meta.json"}
    for key in ("path", "adapter_sha256", "adapter_bytes"):
        if key in ckpt:
            recorded_source[key] = ckpt[key]
    adapter_config = {
        key: ckpt[key]
        for key in ("r", "lora_alpha", "target_modules", "modules_to_save", "base_model_name_or_path")
        if key in ckpt
    }
    source = {
        "kind": "checkpoint",
        "id": source_id,
        "available": source_available,
        "path": str(source_dir) if source_available else ckpt_path,
        "sha256": verified_source.get("adapter_sha256"),
        "bytes": verified_source.get("adapter_bytes"),
        "adapter_config": adapter_config,
        "recorded": recorded_source,
        "verified": verified_source,
    }

    # ---- base: recorded identity only; base file not re-hashed here
    base_block = merge_meta.get("base") if isinstance(merge_meta.get("base"), dict) else {}
    base_resolved = base_block.get("resolved_path") if isinstance(base_block.get("resolved_path"), str) else None
    base_repo, base_commit = hf_snapshot_identity(base_resolved)
    base = {
        "spec": base_block.get("spec"),
        "resolved_path": base_resolved,
        "repo": base_repo,
        "commit": base_commit,
        "model_safetensors_sha256": None,
        "model_safetensors_bytes": None,
        "recorded": {"from": "models/merge_meta.json", **base_block},
        "verified": {},
    }

    # ---- transformations: point at existing meta records instead of duplicating them
    pipeline: list[dict[str, Any]] = []
    for step, tool, record, created in (
        ("merge_lora", "mita.train.merge_lora", "models/merge_meta.json", merge_meta.get("created")),
        (
            "build_compact_model",
            "mita.model.build_compact_model",
            "models_compact_pruned/compact_meta.json",
            compact.get("created"),
        ),
        (
            "prune_text_vocab",
            "mita.model.prune_text_vocab",
            "models_compact_pruned/prune_meta.json",
            prune.get("created"),
        ),
        (
            "convert_mita_gguf",
            "mita.gguf.convert_mita_gguf",
            "models_gguf/",
            None,
        ),
        (
            "build_binaries",
            "mita.build.build_omnivoice_cpp",
            "build/<platform>-<arch>/<backend>/{VERSION.txt,SHA256SUMS.txt}",
            None,
        ),
    ):
        item: dict[str, Any] = {"step": step, "tool": tool, "record": record}
        if isinstance(created, str) and created:
            item["recorded_created"] = created
        pipeline.append(item)
    gguf_names = sorted(
        rel.split("/", 1)[1]
        for rel in inventory
        if rel.startswith(f"{GGUF}/") and "/" not in rel.split("/", 1)[1]
    )
    transformations = {
        "pipeline": pipeline,
        "settings": {
            "lora": adapter_config,
            "compact": compact.get("policy"),
            "prune_vocab": prune.get("vocab"),
            "gguf_files": gguf_names,
        },
    }

    upstream = merge_meta.get("upstream") if isinstance(merge_meta.get("upstream"), dict) else {}
    tool_revisions = {
        "upstream_merge": {
            key: upstream[key]
            for key in ("omnivoice_version", "peft_version", "torch_version", "python")
            if key in upstream
        },
        "binaries": packages,
        "tools": [
            "mita.train.merge_lora",
            "mita.model.build_compact_model",
            "mita.model.prune_text_vocab",
            "mita.gguf.convert_mita_gguf",
            "mita.build.build_omnivoice_cpp",
        ],
    }

    recorded = {
        "evidence": [
            "models/merge_meta.json",
            "models_compact_pruned/merge_meta.json",
            "models_compact_pruned/compact_meta.json",
            "models_compact_pruned/prune_meta.json",
            "build/**/VERSION.txt",
            "build/**/SHA256SUMS.txt",
        ],
        "merge": {
            "from": "models/merge_meta.json",
            **{
                key: merge_out[key]
                for key in ("model_safetensors_sha256", "model_safetensors_bytes", "files")
                if key in merge_out
            },
        },
        "compact": {
            "from": "models_compact_pruned/compact_meta.json",
            **{key: compact[key] for key in ("built_from", "output") if key in compact},
        },
        "prune": {
            "from": "models_compact_pruned/prune_meta.json",
            **{
                key: value
                for key, value in (
                    ("source_files", prune_source_files),
                    ("copied_files", copied),
                    ("audio_tokenizer_files", audio_files),
                )
                if isinstance(value, dict)
            },
        },
    }

    cross["packages_verified"] = bool(packages)
    verified = {
        "public_files": {
            "count": len(inventory),
            "bytes": sum(int(e["bytes"]) for e in inventory.values()),
        },
        "package_checksums": True,
        "cross_checks": cross,
        "source_checkpoint": {"available": source_available},
    }

    limitations: list[str] = []
    if source_available:
        limitations.append(
            f"source checkpoint {source_id!r} is available and its adapter was re-hashed; "
            "adapter_config fields remain recorded metadata from models/merge_meta.json"
        )
    else:
        limitations.append(
            f"source checkpoint {source_id!r} is unavailable (deleted under approved retention); "
            "adapter hashes and config are recorded metadata from models/merge_meta.json and "
            "were not independently re-verified"
        )
    limitations.extend(
        [
            "historical metadata was written before the artifacts/ layout migration and records "
            "legacy repo-root paths (runs/, models/, models_compact/, models_compact_pruned/, "
            "models_gguf/, build/); recorded paths are preserved verbatim and not rewritten",
            "models_compact/ was an intermediate directory removed after pruning; its recorded "
            "hashes survive only inside models_compact_pruned/prune_meta.json",
            "the base model snapshot was not re-hashed; its identity is recorded from "
            "models/merge_meta.json",
            "provenance is partial: all public payload files and binary package SHA256SUMS were "
            "independently hashed at finalize time, while source/base lineage is cross-checked "
            "against existing *_meta.json records only",
            "build finalization records physical publish readiness only; release approval/evidence "
            "is separate (manual promotion, no automatic eval gate)",
        ]
    )
    provenance = {
        "status": "partial",
        "origin": ORIGIN_LEGACY,
        "source": source,
        "base": base,
        "transformations": transformations,
        "tool_revisions": tool_revisions,
        "recorded": recorded,
        "verified": verified,
        "limitations": limitations,
    }
    return provenance, problems


# ---------------------------------------------------------------- validation
def validate_build(build_dir: Path, *, verify_hashes: bool = True) -> list[str]:
    """Validate a build directory for publishing. Returns a list of problems (empty = valid)."""
    build_dir = Path(build_dir)
    if not build_dir.is_dir():
        return [f"build dir not found: {build_dir}"]
    problems: list[str] = []
    doc: dict | None = None
    mpath = manifest_path(build_dir)
    if not mpath.is_file():
        problems.append(f"missing private manifest: {mpath}")
    else:
        try:
            doc = load_manifest(build_dir)
        except BuildManifestError as exc:
            problems.append(str(exc))
        if doc is not None:
            problems.extend(validate_manifest_doc(doc, build_dir, require_complete=True))
    problems.extend(check_topology(build_dir))
    problems.extend(verify_package_checksums(build_dir, verify_hashes=verify_hashes))
    actual: dict[str, dict[str, Any]] | None
    try:
        actual = inventory_public_files(build_dir, hash_files=verify_hashes)
    except BuildManifestError as exc:
        problems.append(str(exc))
        actual = None
    if doc is not None and isinstance(doc.get("files"), dict) and actual is not None:
        declared: dict[str, dict[str, Any]] = {}
        for rel in sorted(doc["files"]):
            if not isinstance(rel, str) or _relative_path_error(rel) or not is_public_rel(rel):
                continue
            if rel == MANIFEST_FILENAME:
                continue
            entry = doc["files"][rel]
            if isinstance(entry, dict):
                declared[rel] = entry
        for rel in sorted(set(declared) - set(actual)):
            problems.append(f"manifest lists missing file: {rel}")
        for rel in sorted(set(actual) - set(declared)):
            problems.append(f"unexpected public file not in manifest: {rel}")
        for rel in sorted(set(declared) & set(actual)):
            rec, act = declared[rel], actual[rel]
            if rec.get("bytes") != act["bytes"]:
                problems.append(
                    f"file size changed: {rel} (manifest {rec.get('bytes')!r}, actual {act['bytes']})"
                )
            elif verify_hashes and rec.get("sha256") != act["sha256"]:
                problems.append(f"file hash changed: {rel}")
    return problems


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="mita.model.build_manifest",
        description="Build manifest (build.json) finalization and publisher validation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="command", required=True)
    fin = sub.add_parser(
        "finalize",
        help="validate layout + package checksums and write a complete build.json (dry-run unless --yes)",
    )
    fin.add_argument("--build-dir", required=True, help="build directory artifacts/models/<build-id>")
    fin.add_argument(
        "--legacy",
        action="store_true",
        help="one-time: create build.json for a pre-manifest migrated build from its *_meta.json records",
    )
    fin.add_argument("--yes", action="store_true", help="write build.json (default is a dry-run)")
    val = sub.add_parser("validate", help="validate a build directory for publishing")
    val.add_argument("--build-dir", required=True, help="build directory artifacts/models/<build-id>")
    mode = val.add_mutually_exclusive_group()
    mode.add_argument(
        "--quick",
        action="store_true",
        help="check structure, file sizes, and SHA256SUMS coverage without hashing file contents",
    )
    mode.add_argument(
        "--verify-hashes",
        action="store_true",
        help="verify payload hashes and package SHA256SUMS (default)",
    )
    return ap


def _cmd_finalize(args: argparse.Namespace) -> int:
    build_dir = Path(args.build_dir).resolve()
    print(f"=== build_manifest finalize ({'WRITE' if args.yes else 'DRY-RUN'}) ===")
    print(f"build dir: {build_dir}")
    result = finalize_build(build_dir, legacy=args.legacy, write=args.yes)
    if result["problems"]:
        for problem in result["problems"]:
            print(f"FAIL: {problem}", file=sys.stderr)
        print(
            f"INVALID: {len(result['problems'])} problem(s); build.json not written"
            + ("" if args.yes else " (dry-run)"),
            file=sys.stderr,
        )
        return 1
    doc = result["manifest"]
    assert isinstance(doc, dict)
    prov = doc["provenance"]
    source = prov.get("source", {}) if isinstance(prov.get("source"), dict) else {}
    print(f"mode: {result['mode']}")
    print(f"build id: {doc['build_id']}")
    print(f"provenance: {prov['status']} ({prov['origin']})")
    print(
        f"source: {source.get('kind')} {source.get('id')} "
        f"available={str(source.get('available')).lower()}"
    )
    print(f"public files: {result['file_count']} files, {result['total_bytes']:,} B")
    print("package checksums: ok")
    if result["written"]:
        print(f"WROTE: {result['manifest_path']} (status {doc['status']})")
    else:
        print("DRY RUN: nothing written. Re-run with --yes to write build.json.")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    build_dir = Path(args.build_dir).resolve()
    verify_hashes = not args.quick
    mode = "quick" if args.quick else "verify-hashes"
    print(f"=== build_manifest validate ({mode}) ===")
    print(f"build dir: {build_dir}")
    problems = validate_build(build_dir, verify_hashes=verify_hashes)
    if problems:
        for problem in problems:
            print(f"FAIL: {problem}", file=sys.stderr)
        print(f"INVALID: {len(problems)} problem(s)", file=sys.stderr)
        return 1
    doc = load_manifest(build_dir)
    prov = doc["provenance"]
    print(f"build id: {doc['build_id']}")
    print(f"status: {doc['status']}")
    print(f"provenance: {prov['status']} ({prov['origin']})")
    print(f"files: {len(doc['files'])}")
    print(
        f"OK: build {doc['build_id']} is valid "
        f"(status {doc['status']}, provenance {prov['status']}, {len(doc['files'])} files)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "finalize":
        return _cmd_finalize(args)
    return _cmd_validate(args)


if __name__ == "__main__":
    sys.exit(main())
