"""Inventory: manifest loading, audio path resolution and local capability checks."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from mita import paths
from mita.audit.config import EXPECTED_MANIFEST_SHA256, ConfigError, load_config
from mita.audit.schema import finite_float, sha256_file, sha256_text, strict_json_loads

ROOT = paths.repo_root()

CANONICAL_FIELDS = (
    "clip_id",
    "phrase_id",
    "take",
    "split",
    "pool",
    "source",
    "text",
    "audio",
    "duration_s",
    "sample_rate",
    "wav_sha256",
)


class InventoryError(Exception):
    """Fatal inventory/input error."""


def resolve_repo_path(value: str | Path, root: Path = ROOT) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def display_path(path: Path, root: Path = ROOT) -> str:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def resolve_audio_path(dataset_dir: Path, audio_rel: Any) -> Path | None:
    """Resolve a manifest ``audio`` path strictly below ``dataset_dir``; None if unsafe."""
    if not isinstance(audio_rel, str) or not audio_rel.strip():
        return None
    candidate = Path(audio_rel)
    if candidate.is_absolute() or candidate.drive:
        return None
    if any(part == ".." for part in candidate.parts):
        return None
    base = dataset_dir.resolve()
    resolved = (base / candidate).resolve()
    if not resolved.is_relative_to(base):
        return None
    return resolved


def _coerce_manifest_row(raw: dict[str, Any], line_no: int, errors: list[dict[str, Any]]) -> dict[str, Any] | None:
    clip_id = raw.get("clip_id")
    if not isinstance(clip_id, str) or not clip_id.strip():
        errors.append({
            "line_no": line_no,
            "code": "invalid_clip_id",
            "message": "manifest row has no valid clip_id",
        })
        return None
    if "/" in clip_id or "\\" in clip_id or ".." in clip_id:
        errors.append({
            "line_no": line_no,
            "clip_id": clip_id,
            "code": "unsafe_clip_id",
            "message": f"manifest row has unsafe clip_id {clip_id!r}",
        })
        return None

    row_errors: list[dict[str, Any]] = []
    missing = [field for field in CANONICAL_FIELDS if field not in raw]
    for field in missing:
        row_errors.append({
            "code": "manifest_missing_field",
            "message": f"manifest field {field!r} is missing",
            "stage": "manifest",
        })

    def text_field(name: str) -> str | None:
        value = raw.get(name)
        if isinstance(value, str):
            return value
        if value is not None and name not in missing:
            row_errors.append({
                "code": "manifest_invalid_field",
                "message": f"manifest field {name!r} must be a string",
                "stage": "manifest",
            })
        return None

    phrase_id = text_field("phrase_id")
    split = text_field("split")
    pool = text_field("pool")
    source = text_field("source")
    text = text_field("text")
    audio = text_field("audio")
    wav_sha = text_field("wav_sha256")

    take = raw.get("take")
    if isinstance(take, bool) or not isinstance(take, int):
        if take is not None and "take" not in missing:
            row_errors.append({
                "code": "manifest_invalid_field",
                "message": "manifest field 'take' must be an integer",
                "stage": "manifest",
            })
        take = None

    duration = finite_float(raw.get("duration_s"))
    if duration is not None and duration <= 0:
        duration = None
    if duration is None and raw.get("duration_s") is not None and "duration_s" not in missing:
        row_errors.append({
            "code": "manifest_invalid_field",
            "message": "manifest field 'duration_s' must be a finite positive number",
            "stage": "manifest",
        })

    sample_rate = raw.get("sample_rate")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        if sample_rate is not None and "sample_rate" not in missing:
            row_errors.append({
                "code": "manifest_invalid_field",
                "message": "manifest field 'sample_rate' must be an integer",
                "stage": "manifest",
            })
        sample_rate = None

    return {
        "clip_id": clip_id,
        "phrase_id": phrase_id,
        "take": take,
        "split": split,
        "pool": pool,
        "source": source,
        "text": text,
        "audio": audio,
        "duration_manifest_s": round(duration, 6) if duration is not None else None,
        "sample_rate": sample_rate,
        "manifest_wav_sha256": wav_sha,
        "manifest_line": line_no,
        "text_sha256": sha256_text(text) if text is not None else None,
        "errors": row_errors,
    }


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Read the manifest without modifying it; report integrity issues with line numbers."""
    if not manifest_path.is_file():
        raise InventoryError(f"manifest not found: {manifest_path}")
    try:
        data = manifest_path.read_bytes()
    except OSError as exc:
        raise InventoryError(f"cannot read manifest {manifest_path}: {exc}") from exc
    try:
        content = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InventoryError(f"manifest is not valid UTF-8: {manifest_path}: {exc}") from exc

    rows: list[dict[str, Any]] = []
    integrity_errors: list[dict[str, Any]] = []
    seen_clip_ids: dict[str, int] = {}
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            obj = strict_json_loads(raw_line)
        except ValueError as exc:
            integrity_errors.append({
                "line_no": line_no,
                "code": "invalid_json",
                "message": f"invalid JSON: {exc}",
            })
            continue
        if not isinstance(obj, dict):
            integrity_errors.append({
                "line_no": line_no,
                "code": "not_object",
                "message": "manifest row is not a JSON object",
            })
            continue
        row = _coerce_manifest_row(obj, line_no, integrity_errors)
        if row is None:
            continue
        clip_id = row["clip_id"]
        if clip_id in seen_clip_ids:
            integrity_errors.append({
                "line_no": line_no,
                "clip_id": clip_id,
                "code": "duplicate_clip_id",
                "message": f"duplicate clip_id {clip_id!r} (first seen at line {seen_clip_ids[clip_id]})",
            })
            continue
        seen_clip_ids[clip_id] = line_no
        rows.append(row)

    return {
        "path": manifest_path,
        "dataset_dir": manifest_path.parent,
        "sha256": sha256_file(manifest_path),
        "expected_sha256": EXPECTED_MANIFEST_SHA256,
        "rows": rows,
        "integrity_errors": integrity_errors,
        "line_count": sum(1 for line in content.splitlines() if line.strip()),
    }


def _command_output(command: list[str], timeout: float = 10.0) -> str | None:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return f"{completed.stdout or ''}\n{completed.stderr or ''}"


def _command_version(command: list[str], timeout: float = 10.0) -> str | None:
    output = _command_output(command, timeout=timeout)
    if not output:
        return None
    lines = output.strip().splitlines()
    return lines[0].strip() if lines else ""


def ffmpeg_info() -> dict[str, Any]:
    executable = shutil.which("ffmpeg")
    if not executable:
        return {"available": False, "path": None, "version": None, "ebur128": False}
    version = _command_version([executable, "-version"])
    filters = _command_output([executable, "-hide_banner", "-filters"])
    ebur128 = bool(filters and "ebur128" in filters)
    return {"available": True, "path": executable, "version": version, "ebur128": ebur128}


def ffprobe_info() -> dict[str, Any]:
    executable = shutil.which("ffprobe")
    if not executable:
        return {"available": False, "path": None, "version": None}
    return {"available": True, "path": executable, "version": _command_version([executable, "-version"])}


def _target_writable(path: Path) -> tuple[bool, bool]:
    """Return (exists, writable_without_creating_directories)."""
    if path.exists():
        return True, path.is_dir() and os.access(path, os.W_OK)
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    return False, current.is_dir() and os.access(current, os.W_OK)


def run_doctor(manifest_path: Path | None = None, runs_dir: Path | None = None) -> dict[str, Any]:
    """Read-only inventory of local capabilities (no inference, no network, no writes)."""
    config = load_config()
    if manifest_path is None:
        manifest_path = resolve_repo_path(config["dataset"]["manifest"])
    if runs_dir is None:
        runs_dir = resolve_repo_path(config["runs_dir"])

    python_version = platform.python_version()
    python_ok = sys.version_info >= (3, 12)
    numpy_info: dict[str, Any] = {"available": False, "version": None}
    try:
        import numpy  # noqa: PLC0415

        numpy_info = {"available": True, "version": numpy.__version__}
    except Exception as exc:  # noqa: BLE001
        numpy_info["error"] = f"{type(exc).__name__}: {exc}"

    manifest_info: dict[str, Any]
    if manifest_path.is_file():
        try:
            loaded = load_manifest(manifest_path)
            manifest_info = {
                "path": display_path(manifest_path),
                "exists": True,
                "sha256": loaded["sha256"],
                "expected_sha256": EXPECTED_MANIFEST_SHA256,
                "matches_expected": loaded["sha256"] == EXPECTED_MANIFEST_SHA256,
                "rows": len(loaded["rows"]),
                "integrity_errors": len(loaded["integrity_errors"]),
                "ok": True,
            }
        except InventoryError as exc:
            manifest_info = {
                "path": display_path(manifest_path),
                "exists": True,
                "sha256": None,
                "expected_sha256": EXPECTED_MANIFEST_SHA256,
                "matches_expected": False,
                "rows": None,
                "integrity_errors": None,
                "ok": False,
                "error": str(exc),
            }
    else:
        manifest_info = {
            "path": display_path(manifest_path),
            "exists": False,
            "sha256": None,
            "expected_sha256": EXPECTED_MANIFEST_SHA256,
            "matches_expected": False,
            "rows": None,
            "integrity_errors": None,
            "ok": False,
        }

    dataset_dir = manifest_path.parent
    audio_dir = dataset_dir / "audio"
    dataset_exists = dataset_dir.is_dir()
    audio_exists = audio_dir.is_dir()
    audio_files = len(list(audio_dir.iterdir())) if audio_exists else 0
    runs_exists, runs_writable = _target_writable(runs_dir)

    ffmpeg = ffmpeg_info()
    ffprobe = ffprobe_info()
    report = {
        "tool": "mita.audit.doctor",
        "ok": bool(python_ok and numpy_info["available"] and manifest_info["ok"]),
        "network": "not_used",
        "python": {"version": python_version, "executable": sys.executable, "ok": python_ok},
        "numpy": numpy_info,
        "ffmpeg": ffmpeg,
        "ffprobe": ffprobe,
        "manifest": manifest_info,
        "directories": {
            "dataset_dir": {
                "path": display_path(dataset_dir),
                "exists": dataset_exists,
                "readable": os.access(dataset_dir, os.R_OK) if dataset_exists else False,
            },
            "audio_dir": {
                "path": display_path(audio_dir),
                "exists": audio_exists,
                "readable": os.access(audio_dir, os.R_OK) if audio_exists else False,
                "entries": audio_files if audio_exists else None,
            },
            "runs_dir": {
                "path": display_path(runs_dir),
                "exists": runs_exists,
                "writable": runs_writable,
            },
        },
        "checks": {
            "core_ready": bool(python_ok and numpy_info["available"] and manifest_info["ok"]),
            "lufs_ready": bool(ffmpeg["available"] and ffmpeg["ebur128"]),
        },
    }
    return report


def format_doctor(report: dict[str, Any]) -> str:
    lines: list[str] = []
    mark = lambda ok: "OK" if ok else "WARN"  # noqa: E731

    python = report["python"]
    lines.append(f"[{mark(python['ok'])}] python {python['version']} ({python['executable']})")
    numpy_info = report["numpy"]
    lines.append(f"[{mark(numpy_info['available'])}] numpy {numpy_info.get('version') or 'missing'}")
    ffmpeg = report["ffmpeg"]
    lufs_ok = ffmpeg["available"] and ffmpeg["ebur128"]
    lines.append(
        f"[{mark(lufs_ok)}] ffmpeg {ffmpeg.get('version') or 'missing'} "
        f"(ebur128 filter: {'yes' if ffmpeg.get('ebur128') else 'no'})"
    )
    ffprobe = report["ffprobe"]
    lines.append(f"[{mark(ffprobe['available'])}] ffprobe {ffprobe.get('version') or 'missing'}")
    manifest = report["manifest"]
    if manifest["exists"]:
        match = "matches expected" if manifest["matches_expected"] else "differs from expected"
        lines.append(
            f"[{mark(manifest['ok'])}] manifest {manifest['path']}: rows={manifest['rows']} "
            f"sha256={manifest.get('sha256')} ({match}) integrity_errors={manifest['integrity_errors']}"
        )
    else:
        lines.append(f"[WARN] manifest {manifest['path']}: missing")
    dirs = report["directories"]
    for name in ("dataset_dir", "audio_dir"):
        info = dirs[name]
        state = "readable" if info["readable"] else ("missing" if not info["exists"] else "not readable")
        suffix = f" entries={info['entries']}" if "entries" in info else ""
        lines.append(f"[{mark(info['readable'])}] {name} {info['path']}: {state}{suffix}")
    runs = dirs["runs_dir"]
    lines.append(
        f"[{mark(runs['writable'])}] runs_dir {runs['path']}: "
        f"{'exists' if runs['exists'] else 'will be created'}, "
        f"{'writable' if runs['writable'] else 'not writable'}"
    )
    lines.append(
        f"core_ready={report['checks']['core_ready']} "
        f"lufs_ready={report['checks']['lufs_ready']} network=none"
    )
    return "\n".join(lines)


def ensure_config_paths(config: dict[str, Any], manifest_override: str | Path | None = None) -> tuple[Path, Path]:
    try:
        manifest_value = manifest_override if manifest_override is not None else config["dataset"]["manifest"]
        manifest_path = resolve_repo_path(manifest_value)
        runs_dir = resolve_repo_path(config["runs_dir"])
    except (OSError, TypeError, ConfigError) as exc:
        raise InventoryError(f"cannot resolve paths: {exc}") from exc
    return manifest_path, runs_dir
