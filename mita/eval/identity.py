"""Read-only evaluation identity linkage (ADR-0003 step 4).

Stdlib-only helpers derive the optional ``evaluation_identity`` block from evaluation generation
metadata, validate it against generation metadata, and check consistency across runs of one
variant. Build identity is path-derived under the builds root; adopted audio and legacy metadata
never infer build identity from current default paths.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mita import paths
from mita.model import build_manifest as bm

SCHEMA_VERSION = 1
KIND_BUILD = "build"
KIND_CHECKPOINT = "checkpoint"
KIND_STANDALONE = "standalone"
KINDS = (KIND_BUILD, KIND_CHECKPOINT, KIND_STANDALONE)

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_GGUF_BASE_FILES = (bm.GGUF_BASE_F16, bm.GGUF_BASE_Q8, bm.GGUF_BASE_Q4)
_BUILD_MODEL_LAYOUTS = (bm.MODELS, bm.PRUNED)
_BUILD_PAYLOAD_LAYOUTS = (bm.MODELS, bm.PRUNED, bm.GGUF)


class IdentityError(RuntimeError):
    """Expected evaluation identity resolution/validation failure."""


# ---------------------------------------------------------------- scalar / path helpers
def _normalize_sha(value: object) -> str | None:
    if isinstance(value, str) and _SHA256_RE.fullmatch(value):
        return value.lower()
    return None


def _require_sha(value: object, label: str) -> str:
    normalized = _normalize_sha(value)
    if normalized is None:
        raise IdentityError(f"{label}: expected a 64-hex sha256 string, got {value!r}")
    return normalized


def _require_bytes(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise IdentityError(f"{label}: expected a non-negative integer, got {value!r}")
    return value


def _optional_bytes(value: object, label: str) -> int | None:
    if value is None:
        return None
    return _require_bytes(value, label)


def _is_nonneg_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_under(child: Path, root: Path) -> bool:
    try:
        child.relative_to(root)
    except ValueError:
        return False
    return True


def _lexically_under(child: Path, root: Path) -> bool:
    c = os.path.normcase(os.path.abspath(str(child)))
    r = os.path.normcase(os.path.abspath(str(root)))
    return c == r or c.startswith(r + os.sep)


def _looks_under_root(path_text: str | Path, root: Path) -> bool:
    p = Path(str(path_text))
    if ".." in p.parts:
        idx = p.parts.index("..")
        prefix = Path(*p.parts[:idx])
        prefix_abs = prefix if prefix.is_absolute() else Path(os.path.abspath(str(prefix)))
        if _lexically_under(prefix_abs, root):
            return True
    try:
        resolved = p.resolve()
    except OSError:
        resolved = Path(os.path.abspath(str(p)))
    return _is_under(resolved, root)


def _model_weights_path(model_text: str) -> Path:
    p = Path(model_text)
    return p if p.suffix == ".safetensors" else p / "model.safetensors"


def _same_path_or_ref(a: object, b: object) -> bool:
    if not isinstance(a, str) or not isinstance(b, str):
        return False
    if a == b:
        return True
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return False


def _payload_rel_error(rel: object) -> str | None:
    if not isinstance(rel, str) or not rel:
        return f"expected a non-empty path string, got {rel!r}"
    if "\\" in rel or "\x00" in rel or rel.startswith("/") or ":" in rel:
        return f"unsafe or non-POSIX path {rel!r}"
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return f"path {rel!r} contains empty or dot segments"
    if any(part.endswith((".", " ")) for part in parts):
        return f"path {rel!r} has a component ending in '.' or space"
    if parts[0] not in _BUILD_PAYLOAD_LAYOUTS:
        return f"path {rel!r} is outside the build model layouts"
    return None


def _check_role_layout(role: str, payload_parts: tuple[str, ...], payload_rel: str, raw_path: object) -> None:
    if role == "model":
        allowed = {f"{bm.MODELS}/model.safetensors", f"{bm.PRUNED}/model.safetensors"}
        if payload_rel not in allowed:
            raise IdentityError(f"evaluated model file is not a build model payload: {raw_path!r}")
    elif role == "base_gguf":
        if (
            len(payload_parts) != 2
            or payload_parts[0] != bm.GGUF
            or payload_parts[1] not in _GGUF_BASE_FILES
        ):
            raise IdentityError(f"evaluated base GGUF is not a build GGUF payload: {raw_path!r}")
    elif role == "codec_gguf":
        if payload_rel != f"{bm.GGUF}/{bm.GGUF_TOKENIZER}":
            raise IdentityError(f"evaluated codec GGUF is not a build GGUF tokenizer payload: {raw_path!r}")
    else:
        raise IdentityError(f"unsupported evaluated build file role {role!r}")


# ---------------------------------------------------------------- resolvers
def resolve_build_identity(
    evaluated_files: Mapping[str, Mapping[str, Any]],
    *,
    builds_root: Path | None = None,
) -> dict[str, Any] | None:
    """Resolve a build identity block from role -> evaluated file facts (path/sha256/bytes).

    Returns ``None`` when no evaluated path lies under the builds root. Raises ``IdentityError``
    for paths in the builds root that fail build validation, or for mixed build/external files.
    """
    if not isinstance(evaluated_files, Mapping):
        raise IdentityError("evaluated_files must be a mapping of role -> file fact")
    if not evaluated_files:
        return None
    root = (Path(builds_root) if builds_root is not None else paths.builds_root()).resolve()
    inside: dict[str, tuple[str, str, str, int]] = {}
    outside_roles: list[str] = []
    for role, fact in evaluated_files.items():
        if not isinstance(role, str) or not role:
            raise IdentityError(f"evaluated file role must be a non-empty string, got {role!r}")
        if not isinstance(fact, Mapping):
            raise IdentityError(f"evaluated file fact for role {role!r} must be an object")
        raw_path = fact.get("path")
        if not isinstance(raw_path, (str, Path)) or not str(raw_path):
            raise IdentityError(f"evaluated file fact for role {role!r} is missing a path")
        path_text = str(raw_path)
        p = Path(path_text)
        looks_build = _looks_under_root(path_text, root)
        if ".." in p.parts:
            if looks_build:
                raise IdentityError(f"evaluated file path for role {role!r} escapes the build dir: {path_text!r}")
            outside_roles.append(role)
            continue
        try:
            raw_abs = Path(os.path.abspath(path_text))
            resolved = raw_abs.resolve()
        except OSError as exc:
            raise IdentityError(f"cannot resolve evaluated file path for role {role!r}: {path_text!r}: {exc}") from exc
        raw_under = _lexically_under(raw_abs, root)
        res_under = _is_under(resolved, root)
        if raw_under != res_under:
            raise IdentityError(
                f"evaluated file path for role {role!r} escapes or enters the builds root via a link: {path_text!r}"
            )
        if not res_under:
            outside_roles.append(role)
            continue
        rel = resolved.relative_to(root)
        parts = rel.parts
        if len(parts) < 2:
            raise IdentityError(f"evaluated file path is not inside a build directory: {path_text!r}")
        build_id = parts[0]
        try:
            paths.validate_build_id(build_id)
        except ValueError as exc:
            raise IdentityError(f"invalid build id {build_id!r} in evaluated file path: {exc}") from exc
        payload_rel = "/".join(parts[1:])
        _check_role_layout(role, parts[1:], payload_rel, path_text)
        sha = _require_sha(fact.get("sha256"), f"evaluated file {role!r} sha256")
        size = _require_bytes(fact.get("bytes"), f"evaluated file {role!r} bytes")
        inside[role] = (build_id, payload_rel, sha, size)
    if not inside:
        return None
    if outside_roles:
        raise IdentityError(f"mixed build and external evaluated files; outside builds root: {sorted(outside_roles)}")
    build_ids = {value[0] for value in inside.values()}
    if len(build_ids) > 1:
        raise IdentityError(f"evaluated files belong to different builds: {sorted(build_ids)}")
    build_id = build_ids.pop()
    build_dir = root / build_id
    try:
        on_disk = {entry.name for entry in root.iterdir() if entry.is_dir()}
    except OSError as exc:
        raise IdentityError(f"cannot read builds root {root}: {exc}") from exc
    if build_id not in on_disk:
        raise IdentityError(f"build directory not found for build id {build_id!r} under {root}")
    mpath = bm.manifest_path(build_dir)
    if not mpath.is_file():
        raise IdentityError(f"build manifest missing for build {build_id!r}: {mpath}")
    try:
        raw = mpath.read_bytes()
    except OSError as exc:
        raise IdentityError(f"cannot read build manifest for build {build_id!r}: {mpath}: {exc}") from exc
    manifest_sha = hashlib.sha256(raw).hexdigest()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IdentityError(f"build manifest is not valid JSON for build {build_id!r}: {mpath}: {exc}") from exc
    problems = bm.validate_manifest_doc(doc, build_dir, require_complete=False)
    if problems:
        raise IdentityError(f"invalid build manifest for build {build_id!r}: " + "; ".join(problems))
    files = doc["files"]
    mismatches: list[str] = []
    for role in sorted(inside):
        _, rel_path, sha, size = inside[role]
        entry = files.get(rel_path)
        if not isinstance(entry, dict):
            raise IdentityError(
                f"evaluated file {rel_path!r} for role {role!r} is not listed in build {build_id!r} inventory"
            )
        if entry.get("sha256") != sha:
            mismatches.append(f"{role} ({rel_path}) sha256 differs from manifest")
        if entry.get("bytes") != size:
            mismatches.append(f"{role} ({rel_path}) bytes differ from manifest")
    if mismatches:
        raise IdentityError(f"evaluated files do not match build {build_id!r} inventory: " + "; ".join(mismatches))
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND_BUILD,
        "build_id": build_id,
        "build_manifest_sha256": manifest_sha,
        "build_status": doc["status"],
        "payload": {role: inside[role][1] for role in sorted(inside)},
    }


def resolve_checkpoint_identity(generation: Mapping[str, Any]) -> dict[str, Any] | None:
    """Resolve a checkpoint identity block from run_eval generation metadata, or None."""
    if not isinstance(generation, Mapping):
        raise IdentityError("generation metadata must be an object")
    lora = generation.get("lora_adapter")
    if not lora:
        return None
    if not isinstance(lora, str):
        raise IdentityError(f"generation.lora_adapter must be a string, got {lora!r}")
    adapter_sha_raw = generation.get("adapter_sha256")
    if adapter_sha_raw is None:
        return None
    adapter: dict[str, Any] = {}
    path_resolved = generation.get("adapter_path_resolved")
    if path_resolved is not None:
        if not isinstance(path_resolved, str) or not path_resolved:
            raise IdentityError("generation.adapter_path_resolved must be a non-empty string")
        adapter["path_resolved"] = path_resolved
    adapter["sha256"] = _require_sha(adapter_sha_raw, "generation.adapter_sha256")
    adapter_bytes = _optional_bytes(generation.get("adapter_bytes"), "generation.adapter_bytes")
    if adapter_bytes is not None:
        adapter["bytes"] = adapter_bytes
    block: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND_CHECKPOINT,
        "adapter": adapter,
    }
    base_model = generation.get("base_model")
    if base_model is not None:
        if not isinstance(base_model, str) or not base_model:
            raise IdentityError("generation.base_model must be a non-empty string when present")
        base: dict[str, Any] = {"model": base_model}
        base_sha_raw = generation.get("base_model_sha256")
        if base_sha_raw is not None:
            base["sha256"] = _require_sha(base_sha_raw, "generation.base_model_sha256")
        base_bytes = _optional_bytes(generation.get("base_model_bytes"), "generation.base_model_bytes")
        if base_bytes is not None:
            base["bytes"] = base_bytes
        block["base_model"] = base
    return block


def resolve_standalone_identity(evaluated_files: Mapping[str, Mapping[str, Any]]) -> dict[str, Any] | None:
    """Resolve a standalone identity block from role -> file facts with content fingerprints."""
    if not isinstance(evaluated_files, Mapping):
        raise IdentityError("evaluated_files must be a mapping of role -> file fact")
    if not evaluated_files:
        return None
    payload: dict[str, dict[str, Any]] = {}
    for role in sorted(evaluated_files):
        fact = evaluated_files[role]
        if not isinstance(role, str) or not role:
            raise IdentityError(f"evaluated file role must be a non-empty string, got {role!r}")
        if not isinstance(fact, Mapping):
            raise IdentityError(f"evaluated file fact for role {role!r} must be an object")
        raw_path = fact.get("path")
        if not isinstance(raw_path, (str, Path)) or not str(raw_path):
            raise IdentityError(f"evaluated file fact for role {role!r} is missing a path")
        raw_sha = fact.get("sha256")
        raw_bytes = fact.get("bytes")
        if raw_sha is None or raw_bytes is None:
            return None
        sha = _require_sha(raw_sha, f"evaluated file {role!r} sha256")
        size = _require_bytes(raw_bytes, f"evaluated file {role!r} bytes")
        try:
            resolved = Path(str(raw_path)).resolve()
        except OSError as exc:
            raise IdentityError(f"cannot resolve evaluated file path role {role!r}: {raw_path!r}: {exc}") from exc
        payload[role] = {"path": str(resolved), "sha256": sha, "bytes": size}
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND_STANDALONE,
        "payload": payload,
    }


def _required_gen_field(block: Mapping[str, Any], key: str, role: str) -> Any:
    value = block.get(key)
    if value is None:
        raise IdentityError(f"generation.model.{key} is required to verify build GGUF role {role!r}")
    return value


def _resolve_gguf_generation(
    model: Mapping[str, Any],
    root: Path,
    *,
    allow_missing_fingerprints: bool = False,
) -> dict[str, Any] | None:
    base_path = model.get("base_gguf")
    codec_path = model.get("codec_gguf")
    if base_path is None and codec_path is None:
        return None
    for label, value in (("base_gguf", base_path), ("codec_gguf", codec_path)):
        if not isinstance(value, str) or not value:
            raise IdentityError(f"generation.model.{label} must be a non-empty string path")
    base_looks = _looks_under_root(base_path, root)
    codec_looks = _looks_under_root(codec_path, root)
    if base_looks or codec_looks:
        if not (base_looks and codec_looks):
            raise IdentityError("GGUF base/codec pair mixes a build file with an external file")
        if allow_missing_fingerprints and any(
            model.get(key) is None
            for key in ("base_sha256", "base_bytes", "codec_sha256", "codec_bytes")
        ):
            return None
        facts = {
            "base_gguf": {
                "path": base_path,
                "sha256": _required_gen_field(model, "base_sha256", "base_gguf"),
                "bytes": _required_gen_field(model, "base_bytes", "base_gguf"),
            },
            "codec_gguf": {
                "path": codec_path,
                "sha256": _required_gen_field(model, "codec_sha256", "codec_gguf"),
                "bytes": _required_gen_field(model, "codec_bytes", "codec_gguf"),
            },
        }
        block = resolve_build_identity(facts, builds_root=root)
        if block is None:
            raise IdentityError("GGUF paths are inside the builds root but not in a valid build")
        return block
    if any(
        model.get(key) is None
        for key in ("base_sha256", "base_bytes", "codec_sha256", "codec_bytes")
    ):
        return None
    return resolve_standalone_identity(
        {
            "base_gguf": {
                "path": base_path,
                "sha256": model["base_sha256"],
                "bytes": model["base_bytes"],
            },
            "codec_gguf": {
                "path": codec_path,
                "sha256": model["codec_sha256"],
                "bytes": model["codec_bytes"],
            },
        }
    )


def resolve_evaluation_identity(
    generation: Mapping[str, Any],
    *,
    builds_root: Path | None = None,
    allow_missing_fingerprints: bool = False,
) -> dict[str, Any] | None:
    """Resolve the optional evaluation identity block for one generation metadata document.

    ``allow_missing_fingerprints`` lets historical reuse metadata omit unverifiable build linkage
    when a build-under-root path lacks recorded hashes; it never downgrades failed build checks.
    """
    if not isinstance(generation, Mapping):
        raise IdentityError("generation metadata must be an object")
    root = (Path(builds_root) if builds_root is not None else paths.builds_root()).resolve()
    model = generation.get("model")
    if isinstance(model, Mapping):
        return _resolve_gguf_generation(model, root, allow_missing_fingerprints=allow_missing_fingerprints)
    lora = generation.get("lora_adapter")
    if lora not in (None, ""):
        return resolve_checkpoint_identity(generation)
    if model is None:
        return None
    if not isinstance(model, str):
        raise IdentityError(f"generation.model must be a string or GGUF object, got {type(model).__name__}")
    if not model.strip():
        return None
    model_sha = generation.get("model_sha256")
    model_bytes = generation.get("model_bytes")
    if _looks_under_root(model, root):
        if model_sha is None or model_bytes is None:
            if allow_missing_fingerprints:
                return None
            raise IdentityError(
                f"generation model path {model!r} is inside the builds root but model_sha256/model_bytes are missing"
            )
        facts = {"model": {"path": str(_model_weights_path(model)), "sha256": model_sha, "bytes": model_bytes}}
        block = resolve_build_identity(facts, builds_root=root)
        if block is None:
            raise IdentityError(f"model path {model!r} is inside the builds root but not in a valid build")
        return block
    if model_sha is None or model_bytes is None:
        return None
    return resolve_standalone_identity(
        {"model": {"path": str(Path(model).resolve()), "sha256": model_sha, "bytes": model_bytes}}
    )


# ---------------------------------------------------------------- validation
def _validate_bytes_field(value: object, label: str, problems: list[str]) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        problems.append(f"{label}: expected a non-negative integer, got {value!r}")


def validate_identity_block(identity: object) -> list[str]:
    """Structural validation of an ``evaluation_identity`` block (no generation comparison)."""
    if not isinstance(identity, Mapping):
        return ["evaluation_identity: expected a JSON object"]
    problems: list[str] = []
    version = identity.get("schema_version")
    if isinstance(version, bool) or version != SCHEMA_VERSION:
        problems.append(f"schema_version: unsupported value {version!r} (expected {SCHEMA_VERSION})")
    kind = identity.get("kind")
    if kind not in KINDS:
        return [*problems, f"kind: expected one of {list(KINDS)}, got {kind!r}"]
    if kind == KIND_BUILD:
        try:
            paths.validate_build_id(identity.get("build_id"))
        except ValueError as exc:
            problems.append(f"build_id: {exc}")
        if _normalize_sha(identity.get("build_manifest_sha256")) is None:
            problems.append(f"build_manifest_sha256: invalid sha256 {identity.get('build_manifest_sha256')!r}")
        status = identity.get("build_status")
        if status not in bm.STATUSES:
            problems.append(f"build_status: expected one of {list(bm.STATUSES)}, got {status!r}")
        payload = identity.get("payload")
        if not isinstance(payload, Mapping) or not payload:
            problems.append("payload: expected a non-empty object mapping role -> build-relative path")
        else:
            for role, rel in payload.items():
                if not isinstance(role, str) or not role:
                    problems.append(f"payload: invalid role {role!r}")
                    continue
                err = _payload_rel_error(rel)
                if err:
                    problems.append(f"payload.{role}: {err}")
    elif kind == KIND_CHECKPOINT:
        if "build_id" in identity:
            problems.append("build_id: must not be present in a checkpoint identity")
        adapter = identity.get("adapter")
        if not isinstance(adapter, Mapping):
            problems.append("adapter: expected an object")
        else:
            if _normalize_sha(adapter.get("sha256")) is None:
                problems.append(f"adapter.sha256: invalid sha256 {adapter.get('sha256')!r}")
            if "bytes" in adapter:
                _validate_bytes_field(adapter.get("bytes"), "adapter.bytes", problems)
            if "path_resolved" in adapter and (
                not isinstance(adapter.get("path_resolved"), str) or not adapter.get("path_resolved")
            ):
                problems.append("adapter.path_resolved: expected a non-empty string")
        base = identity.get("base_model")
        if base is not None:
            if not isinstance(base, Mapping):
                problems.append("base_model: expected an object")
            else:
                if not isinstance(base.get("model"), str) or not base.get("model"):
                    problems.append("base_model.model: expected a non-empty string")
                if "sha256" in base and _normalize_sha(base.get("sha256")) is None:
                    problems.append(f"base_model.sha256: invalid sha256 {base.get('sha256')!r}")
                if "bytes" in base:
                    _validate_bytes_field(base.get("bytes"), "base_model.bytes", problems)
    else:
        if "build_id" in identity:
            problems.append("build_id: must not be present in a standalone identity")
        payload = identity.get("payload")
        if not isinstance(payload, Mapping) or not payload:
            problems.append("payload: expected a non-empty object mapping role -> file fact")
        else:
            for role, entry in payload.items():
                if not isinstance(role, str) or not role:
                    problems.append(f"payload: invalid role {role!r}")
                    continue
                if not isinstance(entry, Mapping):
                    problems.append(f"payload.{role}: expected an object")
                    continue
                if not isinstance(entry.get("path"), str) or not entry.get("path"):
                    problems.append(f"payload.{role}.path: expected a non-empty string")
                if _normalize_sha(entry.get("sha256")) is None:
                    problems.append(f"payload.{role}.sha256: invalid sha256 {entry.get('sha256')!r}")
                _validate_bytes_field(entry.get("bytes"), f"payload.{role}.bytes", problems)
    return problems


def _derive_build_ref_from_model_path(model_text: str, root: Path) -> tuple[str, str] | None:
    if not _looks_under_root(model_text, root):
        return None
    try:
        resolved = Path(model_text).resolve()
    except OSError:
        return None
    try:
        rel = resolved.relative_to(root)
    except ValueError:
        return None
    parts = rel.parts
    if not parts:
        return None
    build_id = parts[0]
    sub_parts = list(parts[1:])
    if len(sub_parts) == 1 and sub_parts[0] in _BUILD_MODEL_LAYOUTS:
        return build_id, f"{sub_parts[0]}/model.safetensors"
    return build_id, "/".join(sub_parts)


def _derive_build_ref_from_file_path(path_text: str, root: Path) -> tuple[str, str] | None:
    if not _looks_under_root(path_text, root):
        return None
    try:
        resolved = Path(path_text).resolve()
    except OSError:
        return None
    try:
        rel = resolved.relative_to(root)
    except ValueError:
        return None
    parts = rel.parts
    if not parts:
        return None
    return parts[0], "/".join(parts[1:])


def _compare_identity_to_generation(
    problems: list[str],
    *,
    label: str,
    identity_value: object,
    identity_present: bool,
    generation_value: object,
    generation_label: str,
    sha: bool = False,
    bytes_field: bool = False,
    path: bool = False,
) -> None:
    if generation_value is None:
        if identity_present and identity_value is not None:
            problems.append(f"identity {label} has a value not recorded in {generation_label}")
        return
    if not identity_present or identity_value is None:
        problems.append(f"identity {label} is missing but {generation_label} is recorded")
        return
    if sha:
        gen_norm = _normalize_sha(generation_value)
        if gen_norm is None:
            problems.append(f"{generation_label} invalid sha256: {generation_value!r}")
        elif _normalize_sha(identity_value) != gen_norm:
            problems.append(f"identity {label} {identity_value!r} != {generation_label} {generation_value!r}")
    elif bytes_field:
        if not _is_nonneg_int(generation_value):
            problems.append(f"{generation_label} invalid bytes: {generation_value!r}")
        elif identity_value != generation_value:
            problems.append(f"identity {label} {identity_value!r} != {generation_label} {generation_value!r}")
    elif path:
        if not isinstance(generation_value, str) or not generation_value:
            problems.append(f"{generation_label} invalid path: {generation_value!r}")
        elif not _same_path_or_ref(identity_value, generation_value):
            problems.append(f"identity {label} {identity_value!r} != {generation_label} {generation_value!r}")
    elif not _same_path_or_ref(identity_value, generation_value):
        problems.append(f"identity {label} {identity_value!r} != {generation_label} {generation_value!r}")


def _validate_build_against_generation(
    identity: Mapping[str, Any], generation: Mapping[str, Any], root: Path
) -> list[str]:
    problems: list[str] = []
    payload = identity["payload"]
    if generation.get("lora_adapter"):
        problems.append("identity kind 'build' contradicts generation.lora_adapter")
    model_raw = generation.get("model")
    if isinstance(model_raw, Mapping):
        if "model" in payload:
            problems.append("identity.payload.model contradicts GGUF build generation")
        role_keys = {
            "base_gguf": ("base_gguf", "base_sha256", "base_bytes"),
            "codec_gguf": ("codec_gguf", "codec_sha256", "codec_bytes"),
        }
        for role, (path_key, sha_key, bytes_key) in role_keys.items():
            if role not in payload:
                problems.append(f"identity.payload.{role} is missing for a GGUF build generation")
                continue
            raw_path = model_raw.get(path_key)
            if not isinstance(raw_path, str) or not raw_path:
                problems.append(f"generation.model.{path_key} missing/invalid for build identity")
            else:
                derived = _derive_build_ref_from_file_path(raw_path, root)
                if derived is None:
                    problems.append(f"generation.model.{path_key} {raw_path!r} is not under builds root {root}")
                else:
                    build_id, rel_path = derived
                    if identity.get("build_id") != build_id:
                        problems.append(
                            f"identity.build_id {identity.get('build_id')!r} != generation model build {build_id!r}"
                        )
                    if payload[role] != rel_path:
                        problems.append(
                            f"identity.payload.{role} {payload[role]!r} != generation model path {rel_path!r}"
                        )
            if _normalize_sha(model_raw.get(sha_key)) is None:
                problems.append(f"generation.model.{sha_key} missing/invalid for build identity")
            if not _is_nonneg_int(model_raw.get(bytes_key)):
                problems.append(f"generation.model.{bytes_key} missing/invalid for build identity")
    elif isinstance(model_raw, str) and model_raw:
        if "model" not in payload:
            problems.append("identity.payload.model is missing for a model build generation")
        elif _looks_under_root(model_raw, root):
            derived = _derive_build_ref_from_model_path(model_raw, root)
            if derived is None:
                problems.append(f"generation.model {model_raw!r} is not inside a valid build directory")
            else:
                build_id, rel_path = derived
                if identity.get("build_id") != build_id:
                    problems.append(
                        f"identity.build_id {identity.get('build_id')!r} != generation model build {build_id!r}"
                    )
                if payload["model"] != rel_path:
                    problems.append(
                        f"identity.payload.model {payload['model']!r} != generation model path {rel_path!r}"
                    )
        else:
            problems.append(f"generation.model {model_raw!r} is not under builds root {root} for a build identity")
        if _normalize_sha(generation.get("model_sha256")) is None:
            problems.append("generation.model_sha256 missing/invalid for build identity")
        if not _is_nonneg_int(generation.get("model_bytes")):
            problems.append("generation.model_bytes missing/invalid for build identity")
    else:
        problems.append("generation.model missing/unsupported for build identity")
    return problems


def _validate_checkpoint_against_generation(
    identity: Mapping[str, Any], generation: Mapping[str, Any]
) -> list[str]:
    problems: list[str] = []
    if not generation.get("lora_adapter"):
        problems.append("identity kind 'checkpoint' contradicts generation without lora_adapter")
        return problems
    adapter = identity["adapter"]
    _compare_identity_to_generation(
        problems,
        label="adapter.sha256",
        identity_value=adapter.get("sha256"),
        identity_present=True,
        generation_value=generation.get("adapter_sha256"),
        generation_label="generation.adapter_sha256",
        sha=True,
    )
    _compare_identity_to_generation(
        problems,
        label="adapter.bytes",
        identity_value=adapter.get("bytes"),
        identity_present="bytes" in adapter,
        generation_value=generation.get("adapter_bytes"),
        generation_label="generation.adapter_bytes",
        bytes_field=True,
    )
    _compare_identity_to_generation(
        problems,
        label="adapter.path_resolved",
        identity_value=adapter.get("path_resolved"),
        identity_present="path_resolved" in adapter,
        generation_value=generation.get("adapter_path_resolved"),
        generation_label="generation.adapter_path_resolved",
        path=True,
    )
    base = identity.get("base_model")
    gen_base = generation.get("base_model")
    if base is not None and not gen_base:
        problems.append("identity.base_model is present but generation.base_model is absent")
    elif gen_base and base is None:
        problems.append("identity.base_model is missing but generation.base_model is recorded")
    elif isinstance(base, Mapping) and gen_base:
        _compare_identity_to_generation(
            problems,
            label="base_model.model",
            identity_value=base.get("model"),
            identity_present=True,
            generation_value=gen_base,
            generation_label="generation.base_model",
        )
        _compare_identity_to_generation(
            problems,
            label="base_model.sha256",
            identity_value=base.get("sha256"),
            identity_present="sha256" in base,
            generation_value=generation.get("base_model_sha256"),
            generation_label="generation.base_model_sha256",
            sha=True,
        )
        _compare_identity_to_generation(
            problems,
            label="base_model.bytes",
            identity_value=base.get("bytes"),
            identity_present="bytes" in base,
            generation_value=generation.get("base_model_bytes"),
            generation_label="generation.base_model_bytes",
            bytes_field=True,
        )
    return problems


def _validate_standalone_against_generation(
    identity: Mapping[str, Any], generation: Mapping[str, Any]
) -> list[str]:
    problems: list[str] = []
    if generation.get("lora_adapter"):
        problems.append("identity kind 'standalone' contradicts generation.lora_adapter")
    payload = identity["payload"]
    model_raw = generation.get("model")
    if isinstance(model_raw, Mapping):
        if "model" in payload:
            problems.append("identity.payload.model contradicts GGUF generation")
        role_keys = {
            "base_gguf": ("base_gguf", "base_sha256", "base_bytes"),
            "codec_gguf": ("codec_gguf", "codec_sha256", "codec_bytes"),
        }
        for role, (path_key, sha_key, bytes_key) in role_keys.items():
            entry = payload.get(role)
            if not isinstance(entry, Mapping):
                problems.append(f"identity.payload.{role} is missing for a GGUF generation")
                continue
            _compare_identity_to_generation(
                problems,
                label=f"payload.{role}.path",
                identity_value=entry.get("path"),
                identity_present=True,
                generation_value=model_raw.get(path_key),
                generation_label=f"generation.model.{path_key}",
                path=True,
            )
            _compare_identity_to_generation(
                problems,
                label=f"payload.{role}.sha256",
                identity_value=entry.get("sha256"),
                identity_present=True,
                generation_value=model_raw.get(sha_key),
                generation_label=f"generation.model.{sha_key}",
                sha=True,
            )
            _compare_identity_to_generation(
                problems,
                label=f"payload.{role}.bytes",
                identity_value=entry.get("bytes"),
                identity_present=True,
                generation_value=model_raw.get(bytes_key),
                generation_label=f"generation.model.{bytes_key}",
                bytes_field=True,
            )
    elif isinstance(model_raw, str) and model_raw:
        if "base_gguf" in payload or "codec_gguf" in payload:
            problems.append("identity.payload GGUF roles contradict non-GGUF generation")
        entry = payload.get("model")
        if not isinstance(entry, Mapping):
            problems.append("identity.payload.model is missing for a model generation")
        else:
            _compare_identity_to_generation(
                problems,
                label="payload.model.path",
                identity_value=entry.get("path"),
                identity_present=True,
                generation_value=model_raw,
                generation_label="generation.model",
                path=True,
            )
            _compare_identity_to_generation(
                problems,
                label="payload.model.sha256",
                identity_value=entry.get("sha256"),
                identity_present=True,
                generation_value=generation.get("model_sha256"),
                generation_label="generation.model_sha256",
                sha=True,
            )
            _compare_identity_to_generation(
                problems,
                label="payload.model.bytes",
                identity_value=entry.get("bytes"),
                identity_present=True,
                generation_value=generation.get("model_bytes"),
                generation_label="generation.model_bytes",
                bytes_field=True,
            )
    else:
        problems.append("generation.model missing/unsupported for standalone identity")
    return problems


def validate_identity_against_generation(
    identity: Mapping[str, Any] | None,
    generation: Mapping[str, Any],
    *,
    builds_root: Path | None = None,
) -> list[str]:
    """Validate an identity block against embedded generation metadata.

    Returns a list of problems (empty = consistent). A missing identity block returns an empty
    list: absence is unavailable/partial evidence, not a contradiction.
    """
    if identity is None:
        return []
    problems = validate_identity_block(identity)
    if not isinstance(generation, Mapping):
        return [*problems, "generation: expected an object"]
    if problems:
        return problems
    root = (Path(builds_root) if builds_root is not None else paths.builds_root()).resolve()
    kind = identity["kind"]
    if kind == KIND_BUILD:
        problems.extend(_validate_build_against_generation(identity, generation, root))
    elif kind == KIND_CHECKPOINT:
        problems.extend(_validate_checkpoint_against_generation(identity, generation))
    else:
        problems.extend(_validate_standalone_against_generation(identity, generation))
    return problems


# ---------------------------------------------------------------- cross-run consistency
def _record_ref(record: Mapping[str, Any], index: int) -> dict[str, Any]:
    ref: dict[str, Any] = {"index": index}
    for key in ("variant", "seed", "dir"):
        if key in record:
            ref[key] = record[key]
    return ref


def _issue(code: str, detail: str, refs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {"code": code, "detail": detail, "runs": list(refs)}


def _compare_values(
    conflicts: list[dict[str, Any]],
    code: str,
    label: str,
    entries: Sequence[tuple[dict[str, Any], Any]],
    *,
    same_path: bool = False,
) -> bool:
    known = [(ref, value) for ref, value in entries if value is not None]
    if len(known) < 2:
        return False
    first = known[0][1]
    if same_path:
        differs = any(not _same_path_or_ref(first, value) for _, value in known[1:])
    else:
        differs = any(first != value for _, value in known[1:])
    if not differs:
        return False
    described = "; ".join(f"run {ref.get('index')}: {value!r}" for ref, value in known)
    conflicts.append(_issue(code, f"{label} differs across runs: {described}", [ref for ref, _ in known]))
    return True


def _generation_payload_facts(
    generation: Mapping[str, Any], identity: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    payload = identity.get("payload")
    if not isinstance(payload, Mapping):
        return {}
    model_raw = generation.get("model")
    facts: dict[str, dict[str, Any]] = {}
    if isinstance(model_raw, Mapping):
        role_keys = {"base_gguf": ("base_sha256", "base_bytes"), "codec_gguf": ("codec_sha256", "codec_bytes")}
        for role, (sha_key, bytes_key) in role_keys.items():
            if role not in payload:
                continue
            size = model_raw.get(bytes_key)
            facts[role] = {
                "sha256": _normalize_sha(model_raw.get(sha_key)),
                "bytes": size if _is_nonneg_int(size) else None,
            }
    elif "model" in payload:
        size = generation.get("model_bytes")
        facts["model"] = {
            "sha256": _normalize_sha(generation.get("model_sha256")),
            "bytes": size if _is_nonneg_int(size) else None,
        }
    return facts


def _check_build_group(
    items: Sequence[tuple[dict[str, Any], Mapping[str, Any], Mapping[str, Any] | None]],
    conflicts: list[dict[str, Any]],
    linkage_drift: list[dict[str, Any]],
) -> None:
    refs = [ref for ref, _, _ in items]
    build_id_conflict = _compare_values(
        conflicts,
        "build_id_conflict",
        "identity.build_id",
        [(ref, identity.get("build_id")) for ref, identity, _ in items],
    )
    role_sets = [set(identity["payload"]) for _, identity, _ in items]
    payload_conflict = False
    if len({frozenset(roles) for roles in role_sets}) > 1:
        conflicts.append(
            _issue("payload_roles_conflict", f"build payload roles differ: {[sorted(r) for r in role_sets]}", refs)
        )
        payload_conflict = True
    common_roles = set.intersection(*role_sets) if role_sets else set()
    for role in sorted(common_roles):
        if _compare_values(
            conflicts,
            "payload_path_conflict",
            f"build payload path for role {role!r}",
            [(ref, identity["payload"][role]) for ref, identity, _ in items],
        ):
            payload_conflict = True
    weight_conflict = False
    role_hashes: dict[str, list[tuple[dict[str, Any], Any]]] = {}
    role_bytes: dict[str, list[tuple[dict[str, Any], Any]]] = {}
    for ref, identity, generation in items:
        if generation is None:
            continue
        facts = _generation_payload_facts(generation, identity)
        for role, fact in facts.items():
            if fact["sha256"] is not None:
                role_hashes.setdefault(role, []).append((ref, fact["sha256"]))
            if fact["bytes"] is not None:
                role_bytes.setdefault(role, []).append((ref, fact["bytes"]))
    for role in sorted(set(role_hashes) | set(role_bytes)):
        if _compare_values(
            conflicts,
            "payload_weight_conflict",
            f"evaluated payload sha256 for role {role!r}",
            role_hashes.get(role, []),
        ):
            weight_conflict = True
        if _compare_values(
            conflicts,
            "payload_bytes_conflict",
            f"evaluated payload bytes for role {role!r}",
            role_bytes.get(role, []),
        ):
            weight_conflict = True
    manifest_shas = [(ref, identity["build_manifest_sha256"]) for ref, identity, _ in items]
    statuses = [(ref, identity["build_status"]) for ref, identity, _ in items]
    distinct_manifest_shas = {sha for _, sha in manifest_shas}
    distinct_statuses = {status for _, status in statuses}
    if len(distinct_manifest_shas) > 1:
        if not (build_id_conflict or payload_conflict or weight_conflict):
            described = "; ".join(f"run {ref.get('index')}: {sha}" for ref, sha in manifest_shas)
            detail = (
                "same build_id and evaluated payload differ only by build manifest bytes: " + described
            )
            if len(distinct_statuses) > 1:
                detail += f"; build_status differs: {sorted(distinct_statuses)}"
            linkage_drift.append(_issue("build_manifest_changed", detail, refs))
    elif len(distinct_statuses) > 1:
        conflicts.append(
            _issue(
                "build_status_conflict",
                f"same build_manifest_sha256 but build_status differs: {sorted(distinct_statuses)}",
                refs,
            )
        )


def _check_checkpoint_group(
    items: Sequence[tuple[dict[str, Any], Mapping[str, Any], Mapping[str, Any] | None]],
    conflicts: list[dict[str, Any]],
) -> None:
    refs = [ref for ref, _, _ in items]
    _compare_values(
        conflicts,
        "adapter_sha256_conflict",
        "checkpoint adapter.sha256",
        [(ref, _normalize_sha(identity["adapter"].get("sha256"))) for ref, identity, _ in items],
    )
    _compare_values(
        conflicts,
        "adapter_bytes_conflict",
        "checkpoint adapter.bytes",
        [(ref, identity["adapter"].get("bytes")) for ref, identity, _ in items],
    )
    _compare_values(
        conflicts,
        "adapter_path_conflict",
        "checkpoint adapter.path_resolved",
        [(ref, identity["adapter"].get("path_resolved")) for ref, identity, _ in items],
        same_path=True,
    )
    base_present = [identity.get("base_model") is not None for _, identity, _ in items]
    if any(base_present) and not all(base_present):
        conflicts.append(_issue("base_model_conflict", "checkpoint base_model presence differs across runs", refs))
    base_models: list[tuple[dict[str, Any], Any]] = []
    base_shas: list[tuple[dict[str, Any], Any]] = []
    base_bytes: list[tuple[dict[str, Any], Any]] = []
    for ref, identity, _ in items:
        base = identity.get("base_model")
        if isinstance(base, Mapping):
            base_models.append((ref, base.get("model")))
            base_shas.append((ref, _normalize_sha(base.get("sha256"))))
            base_bytes.append((ref, base.get("bytes")))
    _compare_values(
        conflicts, "base_model_conflict", "checkpoint base_model.model", base_models, same_path=True
    )
    _compare_values(conflicts, "base_model_sha256_conflict", "checkpoint base_model.sha256", base_shas)
    _compare_values(conflicts, "base_model_bytes_conflict", "checkpoint base_model.bytes", base_bytes)


def _check_standalone_group(
    items: Sequence[tuple[dict[str, Any], Mapping[str, Any], Mapping[str, Any] | None]],
    conflicts: list[dict[str, Any]],
) -> None:
    refs = [ref for ref, _, _ in items]
    payloads = [identity["payload"] for _, identity, _ in items]
    role_sets = [set(payload) for payload in payloads]
    if len({frozenset(roles) for roles in role_sets}) > 1:
        conflicts.append(
            _issue("payload_roles_conflict", f"standalone payload roles differ: {[sorted(r) for r in role_sets]}", refs)
        )
    common_roles = set.intersection(*role_sets) if role_sets else set()
    for role in sorted(common_roles):
        entries = [(ref, identity["payload"][role]) for ref, identity, _ in items]
        _compare_values(
            conflicts,
            "payload_path_conflict",
            f"standalone payload path for role {role!r}",
            [(ref, entry.get("path")) for ref, entry in entries],
            same_path=True,
        )
        _compare_values(
            conflicts,
            "payload_weight_conflict",
            f"standalone payload sha256 for role {role!r}",
            [(ref, _normalize_sha(entry.get("sha256"))) for ref, entry in entries],
        )
        _compare_values(
            conflicts,
            "payload_bytes_conflict",
            f"standalone payload bytes for role {role!r}",
            [(ref, entry.get("bytes")) for ref, entry in entries],
        )


def check_identity_consistency(
    records: Sequence[Mapping[str, Any]],
    *,
    builds_root: Path | None = None,
) -> dict[str, Any]:
    """Check evaluation identity consistency across runs of one variant.

    Each record is a mapping with ``identity`` (an ``evaluation_identity`` block or None) and
    optional ``generation`` (embedded generation metadata), plus optional ``variant``/``seed``/
    ``dir`` labels copied into issue refs. Missing identity is unavailable/partial, never a
    conflict. Same build_id and evaluated payload with a different ``build_manifest_sha256`` is
    reported under ``linkage_drift`` rather than ``conflicts``.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise IdentityError("records must be a sequence of mappings")
    conflicts: list[dict[str, Any]] = []
    linkage_drift: list[dict[str, Any]] = []
    missing_refs: list[dict[str, Any]] = []
    available: list[tuple[dict[str, Any], Mapping[str, Any], Mapping[str, Any] | None]] = []
    n_records = len(records)
    for idx, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise IdentityError(f"record {idx} must be an object")
        ref = _record_ref(record, idx)
        identity = record.get("identity")
        generation = record.get("generation")
        if identity is None:
            missing_refs.append(ref)
            continue
        schema_problems = validate_identity_block(identity)
        if schema_problems:
            for problem in schema_problems:
                conflicts.append(_issue("invalid_identity", problem, [ref]))
            continue
        if generation is not None and not isinstance(generation, Mapping):
            conflicts.append(_issue("invalid_generation", "record generation must be an object or None", [ref]))
            generation = None
        gen_map = generation if isinstance(generation, Mapping) else None
        if gen_map is not None:
            for problem in validate_identity_against_generation(identity, gen_map, builds_root=builds_root):
                conflicts.append(_issue("identity_generation_contradiction", problem, [ref]))
        available.append((ref, identity, gen_map))
    by_kind: dict[str, list[tuple[dict[str, Any], Mapping[str, Any], Mapping[str, Any] | None]]] = {}
    for item in available:
        by_kind.setdefault(item[1]["kind"], []).append(item)
    if len(by_kind) > 1:
        kinds = sorted(by_kind)
        conflicts.append(
            _issue(
                "identity_kind_conflict",
                f"identity kinds differ across runs: {kinds}",
                [item[0] for item in available],
            )
        )
    if len(by_kind.get(KIND_BUILD, [])) >= 2:
        _check_build_group(by_kind[KIND_BUILD], conflicts, linkage_drift)
    if len(by_kind.get(KIND_CHECKPOINT, [])) >= 2:
        _check_checkpoint_group(by_kind[KIND_CHECKPOINT], conflicts)
    if len(by_kind.get(KIND_STANDALONE, [])) >= 2:
        _check_standalone_group(by_kind[KIND_STANDALONE], conflicts)
    n_available = len(available)
    if conflicts:
        status = "conflict"
    elif linkage_drift:
        status = "drift"
    elif n_available == 0:
        status = "unavailable"
    elif missing_refs:
        status = "partial"
    else:
        status = "ok"
    return {
        "status": status,
        "available": n_available > 0,
        "complete": n_available == n_records and n_records > 0,
        "consistent": not conflicts and not linkage_drift,
        "weights_consistent": not conflicts,
        "conflicts": conflicts,
        "linkage_drift": linkage_drift,
        "missing": missing_refs,
        "n_runs": n_records,
    }
