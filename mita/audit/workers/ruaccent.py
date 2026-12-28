"""Offline RUAccent worker for the Mita corpus audit.

The worker runs in the isolated ``vendor/ruaccent/.venv`` environment and
communicates over UTF-8 JSONL on stdin/stdout. Diagnostics go to stderr only.

Modes:
    default   Read ``{"id": "...", "text": "..."}`` lines and answer with
              ``{"id": "...", "status": "ok", "annotated_text": "..."}``.
    --check   Verify the local resource manifest and installed ``koziev`` copy
              without loading any model.
    --smoke   Load the model offline and annotate a fixed list of phrases.

Offline guarantees:
    * ``HF_HUB_OFFLINE`` / ``TRANSFORMERS_OFFLINE`` are forced before importing
      third-party libraries.
    * Resources are verified against ``manifest.json`` before ``RUAccent.load``.
    * ``ruaccent.ruaccent.HfFileSystem`` and ``hf_hub_download`` are replaced
      with fail-closed stubs raising :class:`OfflineResourceError`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import sqlite3
import sys
from pathlib import Path, PurePosixPath
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_MODEL_SIZE = "turbo3.1"
DEFAULT_DEVICE = "CPU"
MAX_JSON_VALIDATION_BYTES = 32 * 1024 * 1024

SMOKE_PHRASES: tuple[tuple[str, str], ...] = (
    ("smoke-01", "Старинный замок"),
    ("smoke-02", "Закрытый замок"),
    ("smoke-03", "Я плачу от счастья"),
    ("smoke-04", "Я плачу за покупки"),
    ("smoke-05", "Привет, дорогой"),
    ("smoke-06", "Звонит телефон"),
)


class ResourceValidationError(Exception):
    """Raised when local RUAccent resources are incomplete or corrupted."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class OfflineResourceError(RuntimeError):
    """Raised when RUAccent attempts to access Hugging Face in offline mode."""


def _required_resource_files(model_size: str) -> tuple[str, ...]:
    """Return the resource files required for a full offline RUAccent pipeline."""
    return (
        "dictionary/accents.json.gz",
        "dictionary/accents_nn.json.gz",
        "dictionary/omographs.json.gz",
        "dictionary/yo_homographs.json.gz",
        "dictionary/yo_words.json.gz",
        "dictionary/rule_engine/accents.json",
        "dictionary/rule_engine/forms.json",
        "nn/nn_accent/config.json",
        "nn/nn_accent/model.onnx",
        "nn/nn_accent/vocab.txt",
        "nn/nn_stress_usage_predictor/config.json",
        "nn/nn_stress_usage_predictor/model.onnx",
        "nn/nn_stress_usage_predictor/tokenizer.json",
        "nn/nn_stress_usage_predictor/vocab.txt",
        "nn/nn_yo_homograph_resolver/config.json",
        "nn/nn_yo_homograph_resolver/model.onnx",
        "nn/nn_yo_homograph_resolver/tokenizer.json",
        "nn/nn_yo_homograph_resolver/vocab.txt",
        f"nn/nn_omograph/{model_size}/config.json",
        f"nn/nn_omograph/{model_size}/merges.txt",
        f"nn/nn_omograph/{model_size}/model.onnx",
        f"nn/nn_omograph/{model_size}/tokenizer.json",
        f"nn/nn_omograph/{model_size}/vocab.json",
        "koziev/rulemma/rulemma.dat",
        "koziev/rulemma/rulemma.py",
        "koziev/rupostagger/__init__.py",
        "koziev/rupostagger/database/ruword2tags.db",
        "koziev/rupostagger/rupostagger.config",
        "koziev/rupostagger/rupostagger.model",
        "koziev/rupostagger/rupostagger.py",
        "koziev/rupostagger/rusyllab.py",
        "koziev/rupostagger/ruword2tags.dat",
        "koziev/rupostagger/ruword2tags.py",
    )


def _enforce_offline_env() -> None:
    """Force offline settings before any third-party library is imported."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_ignored_cache(parts: tuple[str, ...]) -> bool:
    return "__pycache__" in parts or bool(parts and parts[-1].endswith(".pyc"))


def _safe_relative_path(raw_path: str) -> PurePosixPath:
    if not raw_path or "\\" in raw_path:
        raise ResourceValidationError("manifest_invalid", f"invalid manifest path: {raw_path!r}")
    rel = PurePosixPath(raw_path)
    if rel.is_absolute() or any(part in ("", ".", "..") for part in rel.parts):
        raise ResourceValidationError("manifest_invalid", f"unsafe manifest path: {raw_path!r}")
    return rel


def _load_manifest(resources: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    if not resources.exists() or not resources.is_dir():
        raise ResourceValidationError("resources_missing", f"resource directory does not exist: {resources}")
    manifest_path = resources / "manifest.json"
    if not manifest_path.is_file():
        raise ResourceValidationError("manifest_missing", f"manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ResourceValidationError("manifest_invalid", f"cannot parse manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ResourceValidationError("manifest_invalid", "manifest root must be a JSON object")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ResourceValidationError(
            "manifest_invalid",
            f"unsupported manifest schema_version: {manifest.get('schema_version')!r}",
        )
    if not isinstance(manifest.get("revision"), str) or not manifest["revision"]:
        raise ResourceValidationError("manifest_invalid", "manifest revision must be a non-empty string")
    raw_files = manifest.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise ResourceValidationError("manifest_invalid", "manifest files must be a non-empty list")

    entries: dict[str, dict[str, Any]] = {}
    for entry in raw_files:
        if not isinstance(entry, dict):
            raise ResourceValidationError("manifest_invalid", "manifest file entry must be an object")
        raw_path = entry.get("path")
        size = entry.get("size")
        sha256 = entry.get("sha256")
        if not isinstance(raw_path, str):
            raise ResourceValidationError("manifest_invalid", "manifest entry path must be a string")
        rel = _safe_relative_path(raw_path).as_posix()
        if rel in entries:
            raise ResourceValidationError("manifest_invalid", f"duplicate manifest path: {rel}")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ResourceValidationError("manifest_invalid", f"invalid size for {rel}")
        if not isinstance(sha256, str) or len(sha256) != 64:
            raise ResourceValidationError("manifest_invalid", f"invalid sha256 for {rel}")
        try:
            int(sha256, 16)
        except ValueError as exc:
            raise ResourceValidationError("manifest_invalid", f"invalid sha256 for {rel}") from exc
        entries[rel] = {"path": rel, "size": size, "sha256": sha256.lower()}
    return manifest, entries


def _validate_json_file(path: Path, display_path: str) -> None:
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ResourceValidationError("resource_corrupt", f"invalid JSON in {display_path}: {exc}") from exc


def _validate_gzip_header(path: Path, display_path: str) -> None:
    try:
        with path.open("rb") as raw:
            if raw.read(2) != b"\x1f\x8b":
                raise ResourceValidationError("resource_corrupt", f"not a gzip file: {display_path}")
        with gzip.open(path, "rb") as handle:
            handle.read(1)
    except (OSError, EOFError) as exc:
        raise ResourceValidationError("resource_corrupt", f"cannot read gzip {display_path}: {exc}") from exc


def _validate_sqlite_database(path: Path, display_path: str) -> None:
    try:
        connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise ResourceValidationError("resource_corrupt", f"cannot open sqlite {display_path}: {exc}") from exc
    try:
        connection.execute("SELECT 1 FROM word_tagsets LIMIT 1").fetchone()
    except sqlite3.Error as exc:
        raise ResourceValidationError("resource_corrupt", f"invalid sqlite {display_path}: {exc}") from exc
    finally:
        connection.close()


def _verify_resources(resources: Path, model_size: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    manifest, entries = _load_manifest(resources)
    required = _required_resource_files(model_size)
    missing_required = [rel for rel in required if rel not in entries]
    if missing_required:
        raise ResourceValidationError(
            "resource_missing",
            "manifest lacks required files: " + ", ".join(missing_required),
        )

    for rel, entry in sorted(entries.items()):
        target = resources.joinpath(*PurePosixPath(rel).parts)
        if target.is_symlink():
            raise ResourceValidationError("resource_symlink", f"resource must not be a symlink: {rel}")
        if not target.is_file():
            raise ResourceValidationError("resource_missing", f"resource file missing: {rel}")
        actual_size = target.stat().st_size
        if actual_size != entry["size"]:
            raise ResourceValidationError(
                "resource_hash_mismatch",
                f"size mismatch for {rel}: expected {entry['size']}, got {actual_size}",
            )
        actual_sha = _sha256_file(target)
        if actual_sha != entry["sha256"]:
            raise ResourceValidationError(
                "resource_hash_mismatch",
                f"sha256 mismatch for {rel}: expected {entry['sha256']}, got {actual_sha}",
            )

    entry_paths = set(entries)
    for path in sorted(resources.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(resources).as_posix()
        if rel == "manifest.json" or _is_ignored_cache(tuple(rel.split("/"))):
            continue
        if rel not in entry_paths:
            raise ResourceValidationError("resource_unexpected", f"unexpected file not in manifest: {rel}")

    for rel in sorted(entries):
        target = resources.joinpath(*PurePosixPath(rel).parts)
        if rel.endswith(".json.gz"):
            _validate_gzip_header(target, rel)
        elif rel.endswith(".json") and entries[rel]["size"] <= MAX_JSON_VALIDATION_BYTES:
            _validate_json_file(target, rel)
    _validate_sqlite_database(
        resources / "koziev" / "rupostagger" / "database" / "ruword2tags.db",
        "koziev/rupostagger/database/ruword2tags.db",
    )
    return manifest, entries


def _find_ruaccent_package_dir() -> Path:
    spec = importlib.util.find_spec("ruaccent")
    if spec is None or spec.origin is None:
        raise ResourceValidationError(
            "ruaccent_not_installed",
            "ruaccent package is not installed in the current Python environment",
        )
    return Path(spec.origin).resolve().parent


def _verify_installed_koziev(entries: dict[str, dict[str, Any]]) -> tuple[Path, int]:
    package_dir = _find_ruaccent_package_dir()
    koziev_dir = package_dir / "koziev"
    if koziev_dir.is_symlink() or koziev_dir.is_junction():
        raise ResourceValidationError("koziev_missing", f"installed koziev must be a real directory: {koziev_dir}")
    if not koziev_dir.is_dir():
        raise ResourceValidationError("koziev_missing", f"installed ruaccent package lacks koziev: {koziev_dir}")

    expected = {rel.removeprefix("koziev/"): entry for rel, entry in entries.items() if rel.startswith("koziev/")}
    if not expected:
        raise ResourceValidationError("resource_missing", "manifest has no koziev entries")

    for rel, entry in sorted(expected.items()):
        target = koziev_dir.joinpath(*PurePosixPath(rel).parts)
        if target.is_symlink():
            raise ResourceValidationError("koziev_mismatch", f"installed koziev file is a symlink: {rel}")
        if not target.is_file():
            raise ResourceValidationError("koziev_missing", f"installed koziev file missing: {rel}")
        if target.stat().st_size != entry["size"]:
            raise ResourceValidationError(
                "koziev_mismatch",
                f"installed koziev size mismatch for {rel}",
            )
        if _sha256_file(target) != entry["sha256"]:
            raise ResourceValidationError("koziev_mismatch", f"installed koziev sha256 mismatch for {rel}")

    for path in sorted(koziev_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(koziev_dir).as_posix()
        if _is_ignored_cache(tuple(rel.split("/"))):
            continue
        if rel not in expected:
            raise ResourceValidationError("koziev_mismatch", f"unexpected file in installed koziev: {rel}")
    return koziev_dir, len(expected)


def validate_resources(resources: Path, model_size: str = DEFAULT_MODEL_SIZE) -> dict[str, Any]:
    """Verify local resources and the installed ``koziev`` copy.

    Returns a report dictionary on success and raises
    :class:`ResourceValidationError` otherwise.
    """
    manifest, entries = _verify_resources(resources, model_size)
    koziev_dir, koziev_files = _verify_installed_koziev(entries)
    return {
        "revision": manifest["revision"],
        "model_size": model_size,
        "files_verified": len(entries),
        "total_bytes": sum(entry["size"] for entry in entries.values()),
        "koziev_dir": str(koziev_dir),
        "koziev_files_verified": koziev_files,
    }


def _validate_resources_only(resources: Path, model_size: str) -> dict[str, Any]:
    """Verify resources without requiring the installed ``ruaccent`` package."""
    manifest, entries = _verify_resources(resources, model_size)
    return {
        "revision": manifest["revision"],
        "model_size": model_size,
        "files_verified": len(entries),
        "total_bytes": sum(entry["size"] for entry in entries.values()),
    }


class _BlockedHfFileSystem:
    """Fail-closed replacement for ``huggingface_hub.HfFileSystem``.

    Construction must succeed because ``RUAccent.__init__`` creates one
    unconditionally. Any attribute or method access raises
    :class:`OfflineResourceError`.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args
        self._kwargs = kwargs

    def __getattr__(self, name: str) -> Any:
        raise OfflineResourceError(
            f"offline mode: HfFileSystem.{name} is disabled; local RUAccent resources are incomplete"
        )


def _blocked_hf_hub_download(*args: Any, **kwargs: Any) -> Any:
    raise OfflineResourceError("offline mode: hf_hub_download is disabled; local RUAccent resources are incomplete")


def _load_accentizer(resources: Path, model_size: str, device: str) -> Any:
    _enforce_offline_env()
    import ruaccent.ruaccent as ruaccent_module  # pyright: ignore[reportMissingImports]

    ruaccent_module.HfFileSystem = _BlockedHfFileSystem
    ruaccent_module.hf_hub_download = _blocked_hf_hub_download

    try:
        import huggingface_hub
    except ImportError:
        pass
    else:
        huggingface_hub.HfFileSystem = _BlockedHfFileSystem
        huggingface_hub.hf_hub_download = _blocked_hf_hub_download

    accentizer = ruaccent_module.RUAccent()
    accentizer.load(
        omograph_model_size=model_size,
        use_dictionary=True,
        device=device,
        workdir=str(resources),
        tiny_mode=False,
    )
    return accentizer


def _write_json(stream: Any, payload: dict[str, Any]) -> None:
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    stream.write(line.encode("utf-8"))
    stream.flush()


def _error_payload(
    request_id: Any,
    status: str,
    code: str,
    message: str,
) -> dict[str, Any]:
    return {"id": request_id, "status": status, "code": code, "message": message}


def _load_or_error(
    resources: Path,
    model_size: str,
    device: str,
) -> tuple[Any | None, tuple[str, str, str] | None]:
    """Validate resources and load RUAccent; return (accentizer, (status, code, message))."""
    try:
        validate_resources(resources, model_size)
    except ResourceValidationError as exc:
        return None, ("not_run", exc.code, exc.message)
    try:
        return _load_accentizer(resources, model_size, device), None
    except OfflineResourceError as exc:
        return None, ("not_run", "offline_resource_required", str(exc))
    except Exception as exc:  # noqa: BLE001 - surface any loader failure as structured error
        return None, ("error", "load_failed", f"{type(exc).__name__}: {exc}")


def _run_check(resources: Path, model_size: str) -> int:
    try:
        report = validate_resources(resources, model_size)
    except ResourceValidationError as exc:
        payload = {
            "status": "not_run",
            "code": exc.code,
            "message": exc.message,
            "resources": str(resources),
            "model_size": model_size,
        }
        _write_json(sys.stdout.buffer, payload)
        print(f"ruaccent check failed: {exc.code}: {exc.message}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - structured failure for unexpected errors
        payload = {
            "status": "error",
            "code": "check_failed",
            "message": f"{type(exc).__name__}: {exc}",
            "resources": str(resources),
            "model_size": model_size,
        }
        _write_json(sys.stdout.buffer, payload)
        print(f"ruaccent check error: {payload['message']}", file=sys.stderr)
        return 1
    payload = {"status": "ok", "code": None, "message": None, "resources": str(resources), **report}
    _write_json(sys.stdout.buffer, payload)
    return 0


def _annotate(accentizer: Any, text: str) -> str:
    annotated = accentizer.process_all(text)
    if not isinstance(annotated, str):
        raise TypeError(f"RUAccent.process_all returned {type(annotated).__name__}, expected str")
    return annotated


def _run_smoke(resources: Path, model_size: str, device: str) -> int:
    accentizer, load_error = _load_or_error(resources, model_size, device)
    if accentizer is None or load_error is not None:
        status, code, message = load_error or ("error", "load_failed", "accentizer unavailable")
        payload = {
            "status": status,
            "code": code,
            "message": message,
            "resources": str(resources),
            "model_size": model_size,
            "device": device,
            "results": [],
        }
        _write_json(sys.stdout.buffer, payload)
        print(f"ruaccent smoke failed: {code}: {message}", file=sys.stderr)
        return 1

    results: list[dict[str, Any]] = []
    any_error = False
    for phrase_id, text in SMOKE_PHRASES:
        try:
            annotated = _annotate(accentizer, text)
        except Exception as exc:  # noqa: BLE001 - keep smoke running and report item error
            any_error = True
            results.append(
                {
                    "id": phrase_id,
                    "text": text,
                    "status": "error",
                    "code": "process_error",
                    "message": f"{type(exc).__name__}: {exc}",
                }
            )
        else:
            results.append(
                {
                    "id": phrase_id,
                    "text": text,
                    "status": "ok",
                    "annotated_text": annotated,
                }
            )
    payload = {
        "status": "error" if any_error else "ok",
        "code": "smoke_processing_error" if any_error else None,
        "message": "one or more smoke phrases failed" if any_error else None,
        "resources": str(resources),
        "model_size": model_size,
        "device": device,
        "results": results,
    }
    _write_json(sys.stdout.buffer, payload)
    return 1 if any_error else 0


def _parse_request(raw_line: bytes) -> tuple[dict[str, Any] | None, tuple[Any, str, str] | None]:
    try:
        line = raw_line.decode("utf-8")
    except UnicodeDecodeError as exc:
        return None, (None, "invalid_utf8", f"request line is not valid UTF-8: {exc}")
    stripped = line.strip()
    if not stripped:
        return None, None
    try:
        request = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return None, (None, "invalid_json", f"request line is not valid JSON: {exc}")
    if not isinstance(request, dict):
        return None, (None, "invalid_request", "request must be a JSON object")
    request_id = request.get("id")
    if not isinstance(request_id, str) or not request_id:
        return None, (None, "invalid_request", "request 'id' must be a non-empty string")
    text = request.get("text")
    if not isinstance(text, str):
        return None, (request_id, "invalid_text", "request 'text' must be a string")
    if not text.strip():
        return None, (request_id, "empty_text", "request 'text' must not be empty")
    return {"id": request_id, "text": text}, None


def _run_jsonl(resources: Path, model_size: str, device: str) -> int:
    accentizer, load_error = _load_or_error(resources, model_size, device)
    if load_error is not None:
        status, code, message = load_error
        print(f"ruaccent worker unavailable: {status}/{code}: {message}", file=sys.stderr)
    out = sys.stdout.buffer
    for raw_line in sys.stdin.buffer:
        request, parse_error = _parse_request(raw_line)
        if parse_error is not None:
            err_id, code, message = parse_error
            _write_json(out, _error_payload(err_id, "error", code, message))
            continue
        if request is None:
            continue
        request_id = request["id"]
        if load_error is not None:
            status, code, message = load_error
            _write_json(out, _error_payload(request_id, status, code, message))
            continue
        assert accentizer is not None
        try:
            annotated = _annotate(accentizer, request["text"])
        except Exception as exc:  # noqa: BLE001 - one bad request must not stop the batch
            message = f"{type(exc).__name__}: {exc}"
            print(f"ruaccent process error for id={request_id!r}: {message}", file=sys.stderr)
            _write_json(out, _error_payload(request_id, "error", "process_error", message))
        else:
            _write_json(out, {"id": request_id, "status": "ok", "annotated_text": annotated})
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline RUAccent worker (JSONL stdin/stdout).")
    parser.add_argument("--resources", required=True, help="Path to local resources/<revision> directory.")
    parser.add_argument("--model-size", default=DEFAULT_MODEL_SIZE, help="RUAccent omograph model size.")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="RUAccent ONNX device (CPU or CUDA).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify resources/manifest without loading models.")
    mode.add_argument("--smoke", action="store_true", help="Run fixed offline smoke phrases.")
    return parser


def main(argv: list[str] | None = None) -> int:
    _enforce_offline_env()
    parser = _build_parser()
    args = parser.parse_args(argv)
    resources = Path(args.resources).expanduser().resolve()
    model_size = args.model_size
    device = args.device.upper()
    if device not in ("CPU", "CUDA"):
        parser.error(f"--device must be CPU or CUDA, got {args.device!r}")
    if args.check:
        return _run_check(resources, model_size)
    if args.smoke:
        return _run_smoke(resources, model_size, device)
    return _run_jsonl(resources, model_size, device)


if __name__ == "__main__":
    raise SystemExit(main())
