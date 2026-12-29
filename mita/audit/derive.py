"""Derive a cleaned, policy-governed corpus view from an approved audit run.

The derive step is read-only with respect to the source run, the canonical
``artifacts/inputs/dataset/`` manifest and all WAV files: it never copies audio, never edits
the source manifest and never changes existing runs. A new derived run directory
``artifacts/runs/data_quality/<UTC>-derived/`` is created only with ``--yes``.
"""

from __future__ import annotations

import copy
import math
import platform
import re
import shutil
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

from mita.audit import __version__, artifacts
from mita.audit.inventory import display_path, resolve_repo_path
from mita.audit.review.decisions import DecisionJournal
from mita.audit.schema import (
    is_sha256,
    json_dumps_line,
    json_dumps_pretty,
    sha256_bytes,
    sha256_file,
    sha256_text,
    strict_json_loads,
    utc_compact,
    utc_now,
    validate_safe_id,
)

DERIVED_SUFFIX = "derived"
DERIVED_RUN_FILES = {
    "run": "run.json",
    "policy": "policy.json",
    "dispositions": "dispositions.jsonl",
    "text_overrides": "text_overrides.jsonl",
    "manifest": "manifest.jsonl",
    "split": "split.json",
    "report": "report.md",
}
VERDICT_KEYS = ("keep", "fix_text", "review", "exclude_candidate", "regenerate", "unreviewed")
ALLOWED_ACTIONS = frozenset({"include", "exclude", "pending", "separate_pool"})
ALLOWED_SPLITS = frozenset({"train", "dev"})
_SEPARATE_POOL_RE = re.compile(r"^separate_pool:([A-Za-z0-9][A-Za-z0-9._-]*)$")
_CLASS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_CLIP_ID_RE = re.compile(r"^[^\x00-\x1f/\\]+$")
TRAILING_RULE = "trailing_punctuation_replacement"
TRAILING_RULE_VERSION = 2
ALLOWED_TAIL_CHARS = frozenset({")", "(", ",", ":"})
OLD_TRAILING_STRIP_CHARS = frozenset({",", ":", ")", "("})
DEFAULT_TRAILING_REPLACEMENTS = {
    "brackets": ".",
    "comma": "...",
    "colon": "keep",
}
ALLOWED_TRAILING_REPLACEMENT_VALUES = {
    "brackets": frozenset({".", "keep"}),
    "comma": frozenset({"...", "keep"}),
    "colon": frozenset({"keep"}),
}

DEFAULT_POLICY: dict[str, Any] = {
    "schema_version": 1,
    "audio_root": "artifacts/inputs/dataset",
    "teacher_policy": "follow_verdict",
    "preserve_split": True,
    "verdict_rules": {
        "keep": "include",
        "fix_text": "include",
        "review": "pending",
        "exclude_candidate": "pending",
        "regenerate": "pending",
        "unreviewed": "pending",
    },
    "exclusion_classes": {
        "default": "manual_exceptions",
        "keep": "manual_exceptions",
        "fix_text": "manual_exceptions",
        "review": "manual_exceptions",
        "exclude_candidate": "game_processed_voice",
        "regenerate": "manual_exceptions",
        "unreviewed": "manual_exceptions",
    },
    "excluded_classes": ["game_processed_voice", "alternate_delivery", "manual_exceptions"],
    "voice_groups": {"game": "game", "teacher": "teacher"},
    "text_policy": {
        "allow_keep_text_edits": False,
        "require_fix_text_override": False,
        "trailing_replacement_enabled": False,
        "trailing_bracket_replacement": ".",
        "trailing_comma_replacement": "...",
        "trailing_colon_replacement": "keep",
    },
    "text_overrides": {},
    "clip_overrides": {},
    "split_overrides": {},
    "notes": {},
}


class DeriveError(Exception):
    """Fatal derivation/policy/input error."""


def _validate_action(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise DeriveError(f"{label} must be a string action")
    if value in ALLOWED_ACTIONS:
        return value
    if _SEPARATE_POOL_RE.fullmatch(value):
        return value
    raise DeriveError(
        f"{label} must be one of include/exclude/pending/separate_pool "
        f"or separate_pool:<name>, got {value!r}"
    )


def _validate_class(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _CLASS_RE.fullmatch(value):
        raise DeriveError(f"{label} must be a safe class name, got {value!r}")
    return value


def _validate_clip_id(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or not _CLIP_ID_RE.fullmatch(value):
        raise DeriveError(f"{label} must be a non-empty clip_id without slashes/control characters")
    return value


def _validate_audio_root(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DeriveError("audio_root must be a non-empty relative path")
    if value.startswith(("/", "\\")):
        raise DeriveError("audio_root must be a relative path without '..'")
    path = Path(value)
    if path.is_absolute() or path.drive or any(part == ".." for part in path.parts):
        raise DeriveError("audio_root must be a relative path without '..'")
    normalized = path.as_posix().strip("/")
    if not normalized:
        raise DeriveError("audio_root must be a non-empty relative path")
    return normalized


def _resolve_text_override(clip_id: str, raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise DeriveError(f"text_overrides[{clip_id!r}] must be a table/object")
    allowed = {"text", "status", "note", "needs_confirmation", "original_text"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise DeriveError(f"unknown key(s) in text_overrides[{clip_id!r}]: {', '.join(unknown)}")
    status = raw.get("status")
    if status is None:
        status = "applied" if "text" in raw else "pending_confirmation"
    if status not in {"applied", "pending_confirmation"}:
        raise DeriveError(
            f"text_overrides[{clip_id!r}].status must be applied or pending_confirmation, got {status!r}"
        )
    text = raw.get("text")
    note = raw.get("note", "")
    if not isinstance(note, str):
        raise DeriveError(f"text_overrides[{clip_id!r}].note must be a string")
    needs = raw.get("needs_confirmation")
    if needs is not None and not isinstance(needs, bool):
        raise DeriveError(f"text_overrides[{clip_id!r}].needs_confirmation must be a boolean")
    original = raw.get("original_text")
    if original is not None and not isinstance(original, str):
        raise DeriveError(f"text_overrides[{clip_id!r}].original_text must be a string")
    if status == "applied":
        if not isinstance(text, str) or not text.strip():
            raise DeriveError(f"text_overrides[{clip_id!r}] applied override requires non-empty text")
        if "\n" in text or "\r" in text:
            raise DeriveError(f"text_overrides[{clip_id!r}].text must not contain newlines")
        resolved_text: str | None = text
        resolved_needs = bool(needs) if needs is not None else False
    else:
        if text is not None:
            raise DeriveError(
                f"text_overrides[{clip_id!r}] pending_confirmation must not set text "
                "(no invented replacement)"
            )
        resolved_text = None
        resolved_needs = True if needs is None else bool(needs)
    return {
        "status": status,
        "text": resolved_text,
        "original_text": original,
        "note": note,
        "needs_confirmation": resolved_needs,
    }


def resolve_policy(raw: Any) -> dict[str, Any]:
    """Validate a raw policy mapping and return the fully resolved policy."""
    if not isinstance(raw, dict):
        raise DeriveError("policy must be a table/object")
    unknown_top = sorted(set(raw) - set(DEFAULT_POLICY))
    if unknown_top:
        raise DeriveError(f"unknown policy key(s): {', '.join(unknown_top)}")
    policy = copy.deepcopy(DEFAULT_POLICY)

    if "schema_version" in raw:
        version = raw["schema_version"]
        if isinstance(version, bool) or not isinstance(version, int) or version != 1:
            raise DeriveError("policy.schema_version must be 1")
    if "audio_root" in raw:
        policy["audio_root"] = _validate_audio_root(raw["audio_root"])
    if "teacher_policy" in raw:
        teacher_policy = raw["teacher_policy"]
        if teacher_policy not in {"follow_verdict", "owner_bulk_keep"}:
            raise DeriveError(
                "policy.teacher_policy must be 'follow_verdict' or 'owner_bulk_keep'"
            )
        policy["teacher_policy"] = teacher_policy
    if "preserve_split" in raw:
        preserve = raw["preserve_split"]
        if not isinstance(preserve, bool):
            raise DeriveError("policy.preserve_split must be a boolean")
        if preserve is not True:
            raise DeriveError("policy.preserve_split=false is not supported in V1; splits must be preserved")

    if "verdict_rules" in raw:
        rules = raw["verdict_rules"]
        if not isinstance(rules, dict):
            raise DeriveError("policy.verdict_rules must be a table/object")
        unknown = sorted(set(rules) - set(VERDICT_KEYS))
        if unknown:
            raise DeriveError(f"unknown verdict_rules key(s): {', '.join(unknown)}")
        for verdict, action in rules.items():
            policy["verdict_rules"][verdict] = _validate_action(action, f"verdict_rules.{verdict}")

    if "exclusion_classes" in raw:
        classes = raw["exclusion_classes"]
        if not isinstance(classes, dict):
            raise DeriveError("policy.exclusion_classes must be a table/object")
        unknown = sorted(set(classes) - {"default", *VERDICT_KEYS})
        if unknown:
            raise DeriveError(f"unknown exclusion_classes key(s): {', '.join(unknown)}")
        for key, value in classes.items():
            policy["exclusion_classes"][key] = _validate_class(value, f"exclusion_classes.{key}")

    if "excluded_classes" in raw:
        values = raw["excluded_classes"]
        if not isinstance(values, list):
            raise DeriveError("policy.excluded_classes must be a list")
        validated: list[str] = []
        for index, value in enumerate(values):
            name = _validate_class(value, f"excluded_classes[{index}]")
            if name in validated:
                raise DeriveError(f"duplicate excluded class {name!r}")
            validated.append(name)
        policy["excluded_classes"] = validated

    if "voice_groups" in raw:
        groups = raw["voice_groups"]
        if not isinstance(groups, dict):
            raise DeriveError("policy.voice_groups must be a table/object")
        for source, group in groups.items():
            if not isinstance(source, str) or not source or not isinstance(group, str) or not group.strip():
                raise DeriveError("policy.voice_groups entries must map non-empty strings to non-empty strings")
            policy["voice_groups"][source] = group

    if "text_policy" in raw:
        text_policy = raw["text_policy"]
        if not isinstance(text_policy, dict):
            raise DeriveError("policy.text_policy must be a table/object")
        old_keys = sorted(set(text_policy) & {"trailing_strip_enabled", "trailing_strip_chars"})
        if old_keys:
            raise DeriveError(
                "text_policy.trailing_strip_* is no longer supported; use "
                "trailing_replacement_enabled and trailing_bracket_replacement / "
                "trailing_comma_replacement / trailing_colon_replacement"
            )
        allowed = {
            "allow_keep_text_edits",
            "require_fix_text_override",
            "trailing_replacement_enabled",
            "trailing_bracket_replacement",
            "trailing_comma_replacement",
            "trailing_colon_replacement",
        }
        unknown = sorted(set(text_policy) - allowed)
        if unknown:
            raise DeriveError(f"unknown text_policy key(s): {', '.join(unknown)}")
        for key in ("allow_keep_text_edits", "require_fix_text_override", "trailing_replacement_enabled"):
            if key in text_policy:
                value = text_policy[key]
                if not isinstance(value, bool):
                    raise DeriveError(f"text_policy.{key} must be a boolean")
                policy["text_policy"][key] = value
        for key, kind in (
            ("trailing_bracket_replacement", "brackets"),
            ("trailing_comma_replacement", "comma"),
            ("trailing_colon_replacement", "colon"),
        ):
            if key not in text_policy:
                continue
            value = text_policy[key]
            if not isinstance(value, str) or value not in ALLOWED_TRAILING_REPLACEMENT_VALUES[kind]:
                allowed_values = ", ".join(
                    repr(item) for item in sorted(ALLOWED_TRAILING_REPLACEMENT_VALUES[kind])
                )
                raise DeriveError(
                    f"text_policy.{key} must be one of {allowed_values}, got {value!r}"
                )
            policy["text_policy"][key] = value

    if "text_overrides" in raw:
        overrides = raw["text_overrides"]
        if not isinstance(overrides, dict):
            raise DeriveError("policy.text_overrides must be a table/object")
        resolved_overrides: dict[str, Any] = {}
        for clip_id, spec in overrides.items():
            cid = _validate_clip_id(clip_id, "text_overrides key")
            resolved_overrides[cid] = _resolve_text_override(cid, spec)
        policy["text_overrides"] = resolved_overrides

    if "clip_overrides" in raw:
        clip_overrides = raw["clip_overrides"]
        if not isinstance(clip_overrides, dict):
            raise DeriveError("policy.clip_overrides must be a table/object")
        resolved_clip_overrides: dict[str, str] = {}
        for clip_id, action in clip_overrides.items():
            cid = _validate_clip_id(clip_id, "clip_overrides key")
            resolved_clip_overrides[cid] = _validate_action(action, f"clip_overrides.{cid}")
        policy["clip_overrides"] = resolved_clip_overrides

    if "split_overrides" in raw:
        split_overrides = raw["split_overrides"]
        if not isinstance(split_overrides, dict):
            raise DeriveError("policy.split_overrides must be a table/object")
        resolved_split_overrides: dict[str, str] = {}
        for clip_id, target_split in split_overrides.items():
            cid = _validate_clip_id(clip_id, "split_overrides key")
            if not isinstance(target_split, str) or target_split not in ALLOWED_SPLITS:
                raise DeriveError(
                    f"split_overrides[{cid!r}] must be 'train' or 'dev', got {target_split!r}"
                )
            resolved_split_overrides[cid] = target_split
        policy["split_overrides"] = resolved_split_overrides

    if "notes" in raw:
        notes = raw["notes"]
        if not isinstance(notes, dict):
            raise DeriveError("policy.notes must be a table/object")
        resolved_notes: dict[str, str] = {}
        for clip_id, note in notes.items():
            cid = _validate_clip_id(clip_id, "notes key")
            if not isinstance(note, str) or not note.strip():
                raise DeriveError(f"notes[{cid!r}] must be a non-empty string")
            resolved_notes[cid] = note
        policy["notes"] = resolved_notes

    return policy


def load_policy(path: Path) -> tuple[dict[str, Any], str]:
    """Load and resolve a TOML/JSON policy; returns (resolved_policy, sha256)."""
    if not path.is_file():
        raise DeriveError(f"policy file not found: {path}")
    try:
        raw_bytes = path.read_bytes()
        text = raw_bytes.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DeriveError(f"cannot read policy {path}: {exc}") from exc
    suffix = path.suffix.lower()
    try:
        if suffix == ".toml":
            parsed = tomllib.loads(text)
        elif suffix == ".json":
            parsed = strict_json_loads(text)
        else:
            raise DeriveError(f"policy file must be .toml or .json: {path}")
    except (tomllib.TOMLDecodeError, ValueError) as exc:
        raise DeriveError(f"invalid policy {path}: {exc}") from exc
    return resolve_policy(parsed), sha256_bytes(raw_bytes)


def _action_inclusion(action: str) -> str:
    if action.startswith("separate_pool"):
        return "separate_pool"
    return action


def _separate_pool_name(action: str) -> str | None:
    if action == "separate_pool":
        return "separate_pool"
    match = _SEPARATE_POOL_RE.fullmatch(action)
    return match.group(1) if match else None


def _legacy_strip_trailing(text: str) -> str:
    """Old strip rule (used only to classify manual overrides superseded by the new rule)."""
    end = len(text)
    while end > 0 and (text[end - 1] in (" ", "\t") or text[end - 1] in OLD_TRAILING_STRIP_CHARS):
        end -= 1
    if end == 0:
        return text
    return text[:end]


def replace_trailing_punctuation(
    text: str,
    bracket_replacement: str = ".",
    comma_replacement: str = "...",
    colon_replacement: str = "keep",
) -> tuple[str, dict[str, Any]]:
    """Replace phrase-final punctuation according to the owner rule (version 2).

    Only the trailing run of ``) ( , :`` (after trailing spaces/tabs) is touched:
    brackets become ``"."`` (or are removed if a sentence-ending sign is already
    present), a comma becomes ``"..."`` (or is removed after existing ``...``/``…``),
    a colon is kept unchanged. Internal punctuation is never changed.
    """
    meta: dict[str, Any] = {
        "changed": False,
        "kind": None,
        "original_tail": "",
        "replacement": "",
        "bracket_tail": False,
        "comma_tail": False,
        "colon_kept": False,
        "mixed_tail": False,
        "brackets_to_period": False,
        "brackets_removed_existing_end": False,
        "commas_to_ellipsis": False,
        "commas_deduped_existing_ellipsis": False,
    }
    stripped = text.rstrip(" \t")
    if not stripped:
        return text, meta
    trailing_ws = text[len(stripped):]
    base = stripped
    index = len(base)
    while index > 0 and base[index - 1] in ALLOWED_TAIL_CHARS:
        index -= 1
    tail = base[index:]
    prefix = base[:index]
    if not tail:
        if trailing_ws:
            meta.update({
                "changed": True,
                "kind": "whitespace",
                "original_tail": trailing_ws,
                "replacement": "",
            })
            return stripped, meta
        return text, meta

    if ":" in tail:
        meta["colon_kept"] = True
        meta["mixed_tail"] = any(ch in "()" for ch in tail) or "," in tail
        if colon_replacement == "keep":
            kept = ":" * tail.count(":")
            result = prefix + kept
            meta.update({
                "kind": "colon",
                "original_tail": tail,
                "replacement": kept,
            })
            if result == text:
                return text, meta
            meta["changed"] = True
            return result, meta
        meta.update({"kind": "colon", "original_tail": tail, "replacement": colon_replacement})
        result = prefix + colon_replacement
        meta["changed"] = result != text
        return (result if meta["changed"] else text), meta

    has_bracket = any(ch in "()" for ch in tail)
    has_comma = "," in tail
    meta["bracket_tail"] = has_bracket
    meta["comma_tail"] = has_comma
    meta["mixed_tail"] = has_bracket and has_comma

    if has_comma:
        if comma_replacement == "keep":
            result = base
            meta.update({"kind": "comma_keep", "original_tail": tail, "replacement": "keep"})
            meta["changed"] = result != text
            return (result if meta["changed"] else text), meta
        if prefix.endswith("...") or prefix.endswith("…"):
            result = prefix
            meta.update({
                "kind": "comma_deduped",
                "original_tail": tail,
                "replacement": "",
                "commas_deduped_existing_ellipsis": True,
            })
        else:
            result = prefix + comma_replacement
            meta.update({
                "kind": "comma",
                "original_tail": tail,
                "replacement": comma_replacement,
                "commas_to_ellipsis": True,
            })
        meta["changed"] = result != text
        return result, meta

    if bracket_replacement == "keep":
        result = base
        meta.update({"kind": "bracket_keep", "original_tail": tail, "replacement": "keep"})
        meta["changed"] = result != text
        return (result if meta["changed"] else text), meta
    if prefix and prefix[-1] in ".!?…":
        result = prefix
        meta.update({
            "kind": "bracket_removed",
            "original_tail": tail,
            "replacement": "",
            "brackets_removed_existing_end": True,
        })
    else:
        result = prefix + bracket_replacement
        meta.update({
            "kind": "bracket",
            "original_tail": tail,
            "replacement": bracket_replacement,
            "brackets_to_period": True,
        })
    meta["changed"] = result != text
    return result, meta


def _point_in_time(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DeriveError(f"{label} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DeriveError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise DeriveError(f"{label} must be a finite number")
    return number


def _read_source_manifest(
    source_meta: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], Path, str]:
    inputs = source_meta.get("inputs") or {}
    manifest_value = inputs.get("manifest")
    if not isinstance(manifest_value, str) or not manifest_value.strip():
        raise DeriveError("source run.json has no inputs.manifest path")
    manifest_path = resolve_repo_path(manifest_value)
    if not manifest_path.is_file():
        raise DeriveError(f"source manifest not found: {manifest_path}")
    actual_sha = sha256_file(manifest_path)
    expected_sha = inputs.get("manifest_sha256")
    if not isinstance(expected_sha, str) or not is_sha256(expected_sha):
        raise DeriveError("source run.json has no valid inputs.manifest_sha256")
    if expected_sha != actual_sha:
        raise DeriveError(
            f"source manifest sha256 mismatch: run.json has {expected_sha}, file has {actual_sha}"
        )
    try:
        rows = artifacts.read_jsonl(manifest_path)
    except artifacts.ArtifactError as exc:
        raise DeriveError(f"cannot read source manifest: {exc}") from exc
    by_id: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows, start=1):
        clip_id = row.get("clip_id")
        if not isinstance(clip_id, str) or not clip_id:
            raise DeriveError(f"source manifest row {index}: missing clip_id")
        if clip_id in by_id:
            raise DeriveError(f"source manifest row {index}: duplicate clip_id {clip_id!r}")
        by_id[clip_id] = row
    return rows, by_id, manifest_path, actual_sha


def _manifest_requirements(row: dict[str, Any], clip_id: str) -> dict[str, Any]:
    required_strings = ("phrase_id", "split", "pool", "source", "text", "audio")
    for field in required_strings:
        if not isinstance(row.get(field), str):
            raise DeriveError(f"source manifest {clip_id}: field {field!r} must be a string")
    take = row.get("take")
    if isinstance(take, bool) or not isinstance(take, int):
        raise DeriveError(f"source manifest {clip_id}: field 'take' must be an integer")
    duration = _point_in_time(row.get("duration_s"), f"source manifest {clip_id}.duration_s")
    if duration <= 0:
        raise DeriveError(f"source manifest {clip_id}.duration_s must be > 0")
    sample_rate = row.get("sample_rate")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise DeriveError(f"source manifest {clip_id}.sample_rate must be a positive integer")
    wav_sha = row.get("wav_sha256")
    if not is_sha256(wav_sha):
        raise DeriveError(f"source manifest {clip_id}.wav_sha256 must be 64 lowercase hex characters")
    audio = row["audio"]
    audio_path = Path(audio)
    if audio_path.is_absolute() or audio_path.drive or any(part == ".." for part in audio_path.parts):
        raise DeriveError(f"source manifest {clip_id}: unsafe audio path {audio!r}")
    return {
        "phrase_id": row["phrase_id"],
        "take": take,
        "split": row["split"],
        "pool": row["pool"],
        "source": row["source"],
        "text": row["text"],
        "audio": audio,
        "duration_s": round(duration, 6),
        "sample_rate": sample_rate,
        "wav_sha256": wav_sha,
    }


def _build_notes(*parts: str) -> str:
    result: list[str] = []
    for part in parts:
        text = part.strip()
        if text and text not in result:
            result.append(text)
    return " | ".join(result)


def _latest_decisions(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for event in events:
        clip_id = event.get("clip_id")
        if not isinstance(clip_id, str):
            continue
        current = latest.get(clip_id)
        if current is None or int(event.get("revision", 0)) > int(current.get("revision", 0)):
            latest[clip_id] = event
    return latest


def build_derivation(source_dir: Path, policy_path: Path) -> dict[str, Any]:
    """Validate inputs/policy and build all derived data in memory (no writes)."""
    policy, policy_sha = load_policy(policy_path)
    try:
        run_data = artifacts.load_run(source_dir)
    except artifacts.ArtifactError as exc:
        raise DeriveError(str(exc)) from exc
    meta = run_data["meta"]
    clips_by_id = run_data["clips_by_id"]
    manifest_rows, manifest_by_id, manifest_path, manifest_sha = _read_source_manifest(meta)
    if set(manifest_by_id) != set(clips_by_id):
        missing = sorted(set(manifest_by_id) - set(clips_by_id))
        extra = sorted(set(clips_by_id) - set(manifest_by_id))
        raise DeriveError(
            f"source manifest/clips mismatch: missing in clips={missing[:5]}, extra in clips={extra[:5]}"
        )
    manifest_req: dict[str, dict[str, Any]] = {}
    for row in manifest_rows:
        clip_id = row["clip_id"]
        requirements = _manifest_requirements(row, clip_id)
        source_clip = clips_by_id[clip_id]
        if source_clip.get("text") != requirements["text"]:
            raise DeriveError(f"{clip_id}: source clip text differs from source manifest text")
        source_wav_sha = source_clip.get("wav_sha256")
        if source_wav_sha is not None and not is_sha256(source_wav_sha):
            raise DeriveError(f"{clip_id}: source clip wav_sha256 must be 64 lowercase hex characters")
        manifest_req[clip_id] = requirements

    decisions_path = source_dir / artifacts.RUN_FILES["decisions"]
    decisions_sha = sha256_file(decisions_path) if decisions_path.is_file() else sha256_bytes(b"")
    try:
        journal = DecisionJournal(decisions_path, clips_by_id)
        events = journal.all_events()
    except Exception as exc:  # noqa: BLE001
        raise DeriveError(f"invalid source decisions journal: {exc}") from exc
    latest = _latest_decisions(events)
    unknown_decision_clips = sorted(set(latest) - set(manifest_req))
    if unknown_decision_clips:
        sample = ", ".join(unknown_decision_clips[:5])
        raise DeriveError(
            f"decisions.jsonl references clip_id(s) missing from source manifest "
            f"({len(unknown_decision_clips)}): {sample}"
        )

    for clip_id in policy["notes"]:
        if clip_id not in manifest_req:
            raise DeriveError(f"policy.notes references unknown clip_id {clip_id!r}")
    for clip_id in policy["clip_overrides"]:
        if clip_id not in manifest_req:
            raise DeriveError(f"policy.clip_overrides references unknown clip_id {clip_id!r}")
    for clip_id in policy["text_overrides"]:
        if clip_id not in manifest_req:
            raise DeriveError(f"policy.text_overrides references unknown clip_id {clip_id!r}")
    for clip_id in policy["split_overrides"]:
        if clip_id not in manifest_req:
            raise DeriveError(f"policy.split_overrides references unknown clip_id {clip_id!r}")

    # Validate text overrides against the latest manual decisions.
    for clip_id, spec in policy["text_overrides"].items():
        event = latest.get(clip_id)
        if event is None:
            raise DeriveError(f"text override for {clip_id} has no manual decision event")
        verdict = event.get("verdict")
        original = manifest_req[clip_id]["text"]
        if spec["original_text"] is not None and spec["original_text"] != original:
            raise DeriveError(f"text override for {clip_id}: original_text does not match source text")
        if verdict == "keep":
            if not policy["text_policy"]["allow_keep_text_edits"]:
                raise DeriveError(
                    f"text override for {clip_id}: keep-verdict edits are disabled by policy.text_policy"
                )
        elif verdict != "fix_text":
            raise DeriveError(
                f"text override for {clip_id}: verdict {verdict!r} does not allow text overrides"
            )
        if spec["status"] == "applied" and spec["text"] == original:
            raise DeriveError(f"text override for {clip_id}: applied text equals original text")

    # Effective overrides, including any fix_text clip not covered by the policy.
    effective_overrides: dict[str, dict[str, Any]] = {}
    for clip_id, spec in policy["text_overrides"].items():
        original = manifest_req[clip_id]["text"]
        event = latest[clip_id]
        overridden = spec["text"] if spec["status"] == "applied" else original
        effective_overrides[clip_id] = {
            "clip_id": clip_id,
            "original_text": original,
            "overridden_text": overridden,
            "status": spec["status"],
            "comment": str(event.get("comment") or ""),
            "decision_event_id": event.get("event_id"),
            "note": spec["note"],
            "needs_confirmation": spec["needs_confirmation"],
        }
    missing_fix_text = sorted(
        clip_id
        for clip_id, event in latest.items()
        if event.get("verdict") == "fix_text" and clip_id not in effective_overrides
    )
    if missing_fix_text and policy["text_policy"]["require_fix_text_override"]:
        raise DeriveError(
            "fix_text clips are missing policy.text_overrides: " + ", ".join(missing_fix_text)
        )
    for clip_id in missing_fix_text:
        original = manifest_req[clip_id]["text"]
        event = latest[clip_id]
        effective_overrides[clip_id] = {
            "clip_id": clip_id,
            "original_text": original,
            "overridden_text": original,
            "status": "pending_confirmation",
            "comment": str(event.get("comment") or ""),
            "decision_event_id": event.get("event_id"),
            "note": "missing_policy_override",
            "needs_confirmation": True,
        }

    text_policy = policy["text_policy"]
    trailing_enabled = bool(text_policy["trailing_replacement_enabled"])
    bracket_replacement = text_policy["trailing_bracket_replacement"]
    comma_replacement = text_policy["trailing_comma_replacement"]
    colon_replacement = text_policy["trailing_colon_replacement"]
    manual_superseded: dict[str, bool] = {}
    for clip_id, entry in effective_overrides.items():
        superseded = False
        if trailing_enabled and entry["status"] == "applied":
            original = entry["original_text"]
            manual_text = entry["overridden_text"]
            if manual_text != original and manual_text == _legacy_strip_trailing(original):
                superseded = True
        manual_superseded[clip_id] = superseded

    manual_entries: list[dict[str, Any]] = []
    for clip_id in sorted(effective_overrides):
        entry = dict(effective_overrides[clip_id])
        superseded = manual_superseded[clip_id]
        entry.update({
            "source": "manual",
            "rule": None,
            "rule_version": None,
            "removed_chars": None,
            "original_tail": None,
            "replacement": None,
            "superseded_by_trailing_rule": superseded,
            "effective": bool(entry["status"] == "applied" and not superseded),
        })
        manual_entries.append(entry)

    dispositions: list[dict[str, Any]] = []
    manifest_out: list[dict[str, Any]] = []
    rule_entries: list[dict[str, Any]] = []
    included_durations: dict[str, float] = {}
    source_counts: Counter[str] = Counter()
    source_split_counts: Counter[tuple[str, str]] = Counter()
    inclusion_counts: Counter[str] = Counter()
    inclusion_by_source: Counter[tuple[str, str]] = Counter()
    inclusion_by_split: Counter[tuple[str, str]] = Counter()
    inclusion_by_pool: Counter[str] = Counter()
    pending_reasons: Counter[str] = Counter()
    pending_by_source_split: Counter[tuple[str, str]] = Counter()
    excluded_by_class: dict[str, list[dict[str, Any]]] = {}
    separate_pool_by_name: dict[str, list[dict[str, Any]]] = {}
    separate_pool_by_split: dict[str, Counter[str]] = {}
    separate_pool_by_source: dict[str, Counter[str]] = {}
    rule_changed_by_source: Counter[str] = Counter()
    manifest_changed_by_source: Counter[str] = Counter()
    rule_stats: Counter[str] = Counter()
    rule_kinds: Counter[str] = Counter()
    split_lists: dict[str, dict[str, list[str]]] = {
        "included": {"train": [], "dev": []},
        "excluded": {"train": [], "dev": []},
        "pending": {"train": [], "dev": []},
    }
    applied_split_overrides: dict[str, dict[str, str]] = {}
    used_excluded_classes: set[str] = set(policy["excluded_classes"])

    for row in manifest_rows:
        clip_id = row["clip_id"]
        req = manifest_req[clip_id]
        source_clip = clips_by_id[clip_id]
        original_text = req["text"]
        event = latest.get(clip_id)
        verdict = event.get("verdict") if event else None
        verdict_key = verdict if verdict in VERDICT_KEYS else "unreviewed"
        source = req["source"]
        split = req["split"]
        pool = req["pool"]
        source_counts[source] += 1
        source_split_counts[(source, split)] += 1

        decision_event_id: str | None = None
        decision_source: str
        reason: str
        note_parts: list[str] = [policy["notes"].get(clip_id, "")]
        if clip_id in policy["clip_overrides"]:
            action = policy["clip_overrides"][clip_id]
            inclusion = _action_inclusion(action)
            decision_source = "pending" if inclusion == "pending" else "owner_bulk_policy"
            decision_event_id = event.get("event_id") if event else None
            reason = "policy_clip_override"
        elif source == "teacher" and policy["teacher_policy"] == "owner_bulk_keep":
            action = "include"
            inclusion = "include"
            decision_source = "owner_bulk_policy"
            decision_event_id = None
            reason = "owner_bulk_keep"
            if event is not None and (verdict != "keep" or str(event.get("comment") or "").strip()):
                comment = str(event.get("comment") or "").strip()
                observation = f"manual observation: {verdict} {event.get('event_id')}: {comment}".strip()
                note_parts.append(observation)
        else:
            action = policy["verdict_rules"][verdict_key]
            inclusion = _action_inclusion(action)
            default_action = DEFAULT_POLICY["verdict_rules"][verdict_key]
            if event is None:
                decision_source = "pending" if inclusion == "pending" else "owner_bulk_policy"
                decision_event_id = None
                if inclusion == "pending":
                    reason = f"pending_owner_decision_{verdict_key}"
                else:
                    reason = f"policy_{verdict_key}_{inclusion}"
            else:
                decision_source = "pending" if inclusion == "pending" else "manual"
                decision_event_id = event.get("event_id")
                if inclusion == "pending":
                    reason = (
                        f"pending_owner_decision_{verdict_key}"
                        if action == default_action
                        else f"policy_{verdict_key}_{inclusion}"
                    )
                elif inclusion == "include" and action == default_action:
                    if verdict_key == "keep":
                        reason = "manual_keep"
                    elif verdict_key == "fix_text":
                        reason = "manual_fix_text"
                    else:
                        reason = f"manual_{verdict_key}_include"
                else:
                    reason = f"policy_{verdict_key}_{inclusion}"

        split_override = policy["split_overrides"].get(clip_id)
        if split_override is not None:
            if inclusion != "include":
                raise DeriveError(
                    f"{clip_id}: split override requires an included clip, "
                    f"got inclusion {inclusion!r}"
                )
            applied_split_overrides[clip_id] = {"from": split, "to": split_override}
            split = split_override

        override = effective_overrides.get(clip_id)
        if override is not None and inclusion != "include":
            raise DeriveError(
                f"{clip_id}: text override exists but disposition inclusion is {inclusion!r}"
            )
        final_text = original_text
        text_action = "none"
        if inclusion == "include":
            superseded = manual_superseded.get(clip_id, False)
            if override is not None:
                if verdict_key == "keep" and reason == "manual_keep":
                    reason = "manual_keep_text_override"
                note_parts.append(override["note"])
                if override["needs_confirmation"] and not override["note"].strip():
                    note_parts.append("needs_confirmation")
                if superseded:
                    note_parts.append(
                        f"manual override superseded by {TRAILING_RULE} rule"
                    )
                active_manual = override["status"] == "applied" and not superseded
                base_text = override["overridden_text"] if active_manual else original_text
            else:
                active_manual = False
                base_text = original_text
                if (
                    event is not None
                    and verdict == "keep"
                    and str(event.get("comment") or "").strip()
                    and clip_id not in policy["text_overrides"]
                ):
                    note_parts.append(f"manual keep comment: {str(event.get('comment')).strip()}")
            rule_text = base_text
            rule_changed = False
            rule_meta: dict[str, Any] = {}
            if trailing_enabled:
                rule_text, rule_meta = replace_trailing_punctuation(
                    base_text,
                    bracket_replacement=bracket_replacement,
                    comma_replacement=comma_replacement,
                    colon_replacement=colon_replacement,
                )
                rule_changed = rule_text != base_text
                if rule_meta.get("bracket_tail"):
                    rule_stats["bracket_tails"] += 1
                if rule_meta.get("comma_tail"):
                    rule_stats["comma_tails"] += 1
                if rule_meta.get("colon_kept"):
                    rule_stats["colons_kept"] += 1
                if rule_meta.get("mixed_tail"):
                    rule_stats["mixed_tails"] += 1
                if rule_meta.get("brackets_to_period"):
                    rule_stats["brackets_to_period"] += 1
                if rule_meta.get("brackets_removed_existing_end"):
                    rule_stats["brackets_removed_existing_end"] += 1
                if rule_meta.get("commas_to_ellipsis"):
                    rule_stats["commas_to_ellipsis"] += 1
                if rule_meta.get("commas_deduped_existing_ellipsis"):
                    rule_stats["commas_deduped_existing_ellipsis"] += 1
                if rule_meta.get("kind"):
                    rule_kinds[str(rule_meta["kind"])] += 1
            final_text = rule_text
            action_parts: list[str] = []
            if override is not None:
                if override["status"] == "applied":
                    if active_manual:
                        action_parts.append("manual_override")
                else:
                    action_parts.append("manual_pending_confirmation")
            if rule_changed:
                action_parts.append(TRAILING_RULE)
            text_action = "+".join(action_parts) if action_parts else "none"
            if rule_changed:
                tail = str(rule_meta.get("original_tail") or "")
                replacement = str(rule_meta.get("replacement") or "")
                rule_entries.append({
                    "clip_id": clip_id,
                    "original_text": base_text,
                    "overridden_text": final_text,
                    "status": "applied",
                    "comment": "",
                    "decision_event_id": None,
                    "note": (
                        f"global trailing punctuation replacement rule "
                        f"({TRAILING_RULE}, v{TRAILING_RULE_VERSION}, kind={rule_meta.get('kind')})"
                    ),
                    "needs_confirmation": False,
                    "source": TRAILING_RULE,
                    "rule": TRAILING_RULE,
                    "rule_version": TRAILING_RULE_VERSION,
                    "removed_chars": tail,
                    "original_tail": tail,
                    "replacement": replacement,
                    "kind": rule_meta.get("kind"),
                    "superseded_by_trailing_rule": False,
                    "effective": True,
                })
                rule_changed_by_source[source] += 1
            if final_text != original_text:
                manifest_changed_by_source[source] += 1

        voice_group = policy["voice_groups"].get(source, source)
        effective_wav_sha = source_clip.get("wav_sha256") or row.get("wav_sha256") or ""
        if not isinstance(effective_wav_sha, str) or not effective_wav_sha:
            raise DeriveError(f"{clip_id}: cannot determine wav_sha256")
        exclusion_class = None
        separate_pool_name: str | None = None
        if inclusion == "exclude":
            classes = policy["exclusion_classes"]
            exclusion_class = classes.get(verdict_key) or classes.get("default") or "manual_exceptions"
            used_excluded_classes.add(exclusion_class)
        elif inclusion == "separate_pool":
            separate_pool_name = _separate_pool_name(action) or "separate_pool"
        disposition = {
            "schema_version": 1,
            "clip_id": clip_id,
            "source": source,
            "split": split,
            "pool": pool,
            "wav_sha256": effective_wav_sha,
            "text_sha256": sha256_text(original_text),
            "verdict": verdict,
            "inclusion": inclusion,
            "voice_group": voice_group,
            "text_action": text_action,
            "decision_source": decision_source,
            "reason": reason,
            "decision_event_id": decision_event_id,
            "exclusion_class": exclusion_class,
            "separate_pool": separate_pool_name,
            "note": _build_notes(*note_parts),
        }
        dispositions.append(disposition)
        inclusion_counts[inclusion] += 1
        inclusion_by_source[(source, inclusion)] += 1
        inclusion_by_split[(split, inclusion)] += 1
        inclusion_by_pool[pool] += 1 if inclusion == "include" else 0
        if inclusion == "exclude":
            split_lists["excluded"].setdefault(split, []).append(clip_id)
        if inclusion == "include":
            split_lists["included"].setdefault(split, []).append(clip_id)
            included_durations[source] = included_durations.get(source, 0.0) + req["duration_s"]
        elif inclusion == "pending":
            split_lists["pending"].setdefault(split, []).append(clip_id)
            pending_reasons[reason] += 1
            pending_by_source_split[(source, split)] += 1
        elif inclusion == "separate_pool" and separate_pool_name is not None:
            separate_pool_by_name.setdefault(separate_pool_name, []).append(disposition)
            separate_pool_by_split.setdefault(separate_pool_name, Counter())[split] += 1
            separate_pool_by_source.setdefault(separate_pool_name, Counter())[source] += 1
        if inclusion == "exclude" and exclusion_class is not None:
            excluded_by_class.setdefault(exclusion_class, []).append(disposition)
        if inclusion == "include":
            manifest_out.append({
                "clip_id": clip_id,
                "phrase_id": req["phrase_id"],
                "take": req["take"],
                "split": split,
                "pool": pool,
                "source": source,
                "text": final_text,
                "audio": req["audio"],
                "duration_s": req["duration_s"],
                "sample_rate": req["sample_rate"],
                "wav_sha256": effective_wav_sha,
                "original_text": original_text,
                "text_overridden": final_text != original_text,
                "text_action": text_action,
                "voice_group": voice_group,
            })

    # Normalize split lists for every split present in the source, preserving train/dev order.
    all_splits = sorted(
        {split for _source, split in source_split_counts}
        | {info["to"] for info in applied_split_overrides.values()}
    )
    source_split_distribution = {
        split: sum(count for (_source, s), count in source_split_counts.items() if s == split)
        for split in all_splits
    }
    included_split_distribution = {
        split: len(split_lists["included"].get(split, [])) for split in all_splits
    }
    excluded_split_distribution = {
        split: len(split_lists["excluded"].get(split, [])) for split in all_splits
    }
    pending_split_distribution = {
        split: len(split_lists["pending"].get(split, [])) for split in all_splits
    }
    separate_pool_data = {
        pool_name: {
            "count": len(items),
            "by_split": {
                split: separate_pool_by_split.get(pool_name, Counter()).get(split, 0)
                for split in all_splits
            },
            "by_source": dict(sorted(separate_pool_by_source.get(pool_name, Counter()).items())),
            "clip_ids": [item["clip_id"] for item in items],
        }
        for pool_name, items in sorted(separate_pool_by_name.items())
    }
    split_note = (
        "Existing train/dev assignments are preserved without re-splitting or dev compensation; "
        "excluded dev clips are listed separately for diagnostics only; separate_pool clips are "
        "neither included in manifest nor counted as excluded."
    )
    if applied_split_overrides:
        split_note += " Policy split_overrides explicitly move listed included clips."
    split_data: dict[str, Any] = {
        "schema_version": 1,
        "preserve_split": True,
        "dev_compensation": False,
        "source_distribution": source_split_distribution,
        "included_distribution": included_split_distribution,
        "excluded_distribution": excluded_split_distribution,
        "pending_distribution": pending_split_distribution,
        "included": {split: split_lists["included"].get(split, []) for split in all_splits},
        "excluded": {split: split_lists["excluded"].get(split, []) for split in all_splits},
        "pending": {split: split_lists["pending"].get(split, []) for split in all_splits},
        "separate_pool": separate_pool_data,
        "separate_pool_distribution": {
            pool_name: info["count"] for pool_name, info in separate_pool_data.items()
        },
        "excluded_dev": split_lists["excluded"].get("dev", []),
        "pending_game_dev_count": pending_by_source_split[("game", "dev")],
        "note": split_note,
    }
    if applied_split_overrides:
        split_data["split_overrides"] = {
            clip_id: dict(info) for clip_id, info in sorted(applied_split_overrides.items())
        }

    text_overrides_out = sorted(
        manual_entries + rule_entries,
        key=lambda item: (item["clip_id"], 0 if item["source"] == "manual" else 1),
    )
    pending_total = inclusion_counts.get("pending", 0)
    excluded_total = inclusion_counts.get("exclude", 0)
    separate_pool_total = inclusion_counts.get("separate_pool", 0)
    included_total = inclusion_counts.get("include", 0)
    if included_total + excluded_total + pending_total + separate_pool_total != len(dispositions):
        raise DeriveError("internal invariant failed: disposition counts do not sum to source clips")
    decision_source_by_source: dict[str, Counter[str]] = {}
    for item in dispositions:
        decision_source_by_source.setdefault(str(item["source"]), Counter())[
            str(item["decision_source"])
        ] += 1
    pending_by_source_split_reason: Counter[tuple[str, str, str]] = Counter()
    for item in dispositions:
        if item["inclusion"] == "pending":
            pending_by_source_split_reason[
                (str(item["source"]), str(item["split"]), str(item["reason"]))
            ] += 1

    source_manifest_total_duration = sum(manifest_req[clip_id]["duration_s"] for clip_id in manifest_req)
    included_duration_by_source = {
        source: round(included_durations.get(source, 0.0), 6)
        for source in sorted(source_counts)
    }
    included_duration_total = round(sum(included_duration_by_source.values()), 6)
    game_duration = included_duration_by_source.get("game", 0.0)
    manual_counts = Counter(item["status"] for item in manual_entries)
    manual_superseded_count = sum(
        1 for item in manual_entries if item.get("superseded_by_trailing_rule")
    )
    manual_effective_applied = sum(1 for item in manual_entries if item.get("effective"))
    manifest_changed_total = sum(1 for row in manifest_out if row["text_overridden"])
    manifest_sha256 = sha256_bytes(
        "".join(json_dumps_line(row) + "\n" for row in manifest_out).encode("utf-8")
    )
    source_clips_sha = sha256_file(source_dir / artifacts.RUN_FILES["clips"])
    source_run_json_sha = sha256_file(source_dir / artifacts.RUN_FILES["run"])
    included_split_duration: dict[str, float] = {split: 0.0 for split in all_splits}
    for row in manifest_out:
        included_split_duration[row["split"]] += float(row["duration_s"])
    excluded_split_duration: dict[str, float] = {split: 0.0 for split in all_splits}
    pending_split_duration: dict[str, float] = {split: 0.0 for split in all_splits}
    disposition_by_id = {item["clip_id"]: item for item in dispositions}
    for clip_id, req in manifest_req.items():
        inclusion = disposition_by_id[clip_id]["inclusion"]
        if inclusion in ("exclude", "excluded"):
            excluded_split_duration[req["split"]] += req["duration_s"]
        elif inclusion == "pending":
            pending_split_duration[req["split"]] += req["duration_s"]

    counts = {
        "source_clips": len(manifest_rows),
        "dispositions": len(dispositions),
        "included": included_total,
        "excluded": excluded_total,
        "pending": pending_total,
        "separate_pool": separate_pool_total,
        "by_source": dict(sorted(source_counts.items())),
        "inclusion_by_source": {
            f"{source}:{inclusion}": value
            for (source, inclusion), value in sorted(inclusion_by_source.items())
        },
        "inclusion_by_split": {
            f"{split}:{inclusion}": value
            for (split, inclusion), value in sorted(inclusion_by_split.items())
        },
        "included_by_pool": dict(sorted(inclusion_by_pool.items())),
        "included_by_source": {
            source: sum(value for (s, inc), value in inclusion_by_source.items() if s == source and inc == "include")
            for source in sorted(source_counts)
        },
        "included_by_split": dict(sorted(included_split_distribution.items())),
        "source_by_split": dict(sorted(source_split_distribution.items())),
        "pending_by_reason": dict(sorted(pending_reasons.items())),
        "pending_by_source_split": {
            f"{source}:{split}": value
            for (source, split), value in sorted(pending_by_source_split.items())
        },
        "excluded_by_class": {
            class_name: len(items) for class_name, items in sorted(excluded_by_class.items())
        },
        "separate_pool_by_name": {
            pool_name: len(items) for pool_name, items in sorted(separate_pool_by_name.items())
        },
        "separate_pool_by_split": {
            f"{pool_name}:{split}": count
            for pool_name, counter in sorted(separate_pool_by_split.items())
            for split, count in sorted(counter.items())
        },
        "decision_source_by_source": {
            source: dict(sorted(counter.items()))
            for source, counter in sorted(decision_source_by_source.items())
        },
        "pending_by_source_split_reason": {
            f"{source}:{split}:{reason}": count
            for (source, split, reason), count in sorted(pending_by_source_split_reason.items())
        },
        "text_overrides": {
            "total": len(manual_entries),
            "applied": manual_counts.get("applied", 0),
            "pending_confirmation": manual_counts.get("pending_confirmation", 0),
            "superseded": manual_superseded_count,
            "effective_applied": manual_effective_applied,
            "rule_applied": len(rule_entries),
            "records_total": len(text_overrides_out),
            "manifest_changed": manifest_changed_total,
            "manifest_changed_by_source": {
                source: manifest_changed_by_source.get(source, 0) for source in sorted(source_counts)
            },
        },
        "text_rules": {
            TRAILING_RULE: {
                "enabled": trailing_enabled,
                "rule_version": TRAILING_RULE_VERSION,
                "replacements": {
                    "brackets": bracket_replacement,
                    "comma": comma_replacement,
                    "colon": colon_replacement,
                },
                "tail_chars": sorted(ALLOWED_TAIL_CHARS),
                "changed_clips": len(rule_entries),
                "changed_by_source": {
                    source: rule_changed_by_source.get(source, 0) for source in sorted(source_counts)
                },
                "bracket_tails": rule_stats.get("bracket_tails", 0),
                "brackets_to_period": rule_stats.get("brackets_to_period", 0),
                "brackets_removed_existing_end": rule_stats.get("brackets_removed_existing_end", 0),
                "comma_tails": rule_stats.get("comma_tails", 0),
                "commas_to_ellipsis": rule_stats.get("commas_to_ellipsis", 0),
                "commas_deduped_existing_ellipsis": rule_stats.get(
                    "commas_deduped_existing_ellipsis", 0
                ),
                "colons_kept": rule_stats.get("colons_kept", 0),
                "mixed_tails": rule_stats.get("mixed_tails", 0),
                "kind_counts": dict(sorted(rule_kinds.items())),
                "records": len(rule_entries),
            }
        },
    }
    durations = {
        "source_total_s": round(source_manifest_total_duration, 6),
        "included_total_s": included_duration_total,
        "included_by_source_s": included_duration_by_source,
        "included_by_split_s": {split: round(value, 6) for split, value in sorted(included_split_duration.items())},
        "excluded_by_split_s": {split: round(value, 6) for split, value in sorted(excluded_split_duration.items())},
        "pending_by_split_s": {split: round(value, 6) for split, value in sorted(pending_split_duration.items())},
        "game_share_of_included_s": (
            round(game_duration / included_duration_total, 6) if included_duration_total > 0 else None
        ),
    }
    source_info = {
        "run_id": meta.get("run_id"),
        "run_dir": display_path(source_dir),
        "created_at": meta.get("created_at"),
        "status": meta.get("status"),
        "manifest_path": display_path(manifest_path),
        "manifest_sha256": manifest_sha,
        "clips_sha256": source_clips_sha,
        "run_json_sha256": source_run_json_sha,
        "decisions_sha256": decisions_sha,
        "decision_events": len(events),
        "decision_clips": len(latest),
    }
    status_reasons: list[str] = []
    if pending_total > 0:
        status_reasons.append("pending_clips_present")
    if separate_pool_total > 0:
        status_reasons.append("separate_pool_present")
    status = "partial" if status_reasons else "complete"
    return {
        "source_dir": source_dir,
        "source_info": source_info,
        "policy": policy,
        "policy_sha256": policy_sha,
        "policy_path": policy_path,
        "audio_root": policy["audio_root"],
        "status": status,
        "status_reason": "+".join(status_reasons) if status_reasons else None,
        "dispositions": dispositions,
        "text_overrides": text_overrides_out,
        "manifest": manifest_out,
        "split": split_data,
        "started_at": utc_now(),
        "manifest_sha256": manifest_sha256,
        "counts": counts,
        "durations": durations,
        "excluded_by_class": excluded_by_class,
        "excluded_classes": sorted(used_excluded_classes),
        "separate_pools": separate_pool_by_name,
    }


def _render_report(plan: dict[str, Any], run_meta: dict[str, Any]) -> str:
    counts = plan["counts"]
    durations = plan["durations"]
    policy = plan["policy"]
    lines: list[str] = []
    lines.append(f"# Производный корпус Mita — `{run_meta['run_id']}`")
    lines.append("")
    lines.append(f"- Создан (UTC): `{run_meta['created_at']}`")
    lines.append(
        f"- Исходный запуск: `{plan['source_info']['run_id']}` "
        f"(`{plan['source_info']['run_dir']}`), статус `{plan['source_info']['status']}`"
    )
    lines.append(
        f"- Манифест-источник: sha256 `{plan['source_info']['manifest_sha256']}`; "
        f"исходный `decisions.jsonl`: sha256 `{plan['source_info']['decisions_sha256']}`"
    )
    lines.append(
        f"- Политика: `{display_path(plan['policy_path'])}`, sha256 `{plan['policy_sha256']}`"
    )
    status_reason = plan.get("status_reason")
    lines.append(
        f"- Статус derived-запуска: **{run_meta['status']}**"
        + (
            f" (status_reason={status_reason}; pending/separate_pool не включены в manifest)"
            if run_meta["status"] == "partial"
            else ""
        )
    )
    lines.append(f"- `audio_root`: `{plan['audio_root']}` (WAV не копируются, аудио не изменяется)")
    lines.append(
        f"- Split policy: preserve_split={plan['split']['preserve_split']}, "
        f"dev_compensation={plan['split']['dev_compensation']}"
    )
    lines.append("")

    lines.append("## 1. Сводка включения")
    lines.append("")
    lines.append(
        f"- Исходных клипов: **{counts['source_clips']}**; dispositions: {counts['dispositions']}."
    )
    lines.append(
        f"- Включено в `manifest.jsonl`: **{counts['included']}**; "
        f"исключено: {counts['excluded']}; pending: **{counts['pending']}**; "
        f"separate_pool: {counts['separate_pool']}."
    )
    text_counts = counts["text_overrides"]
    rule_stats = counts["text_rules"].get(TRAILING_RULE, {})
    lines.append(
        f"- Ручные text overrides: {text_counts['total']} "
        f"(applied={text_counts['applied']}, "
        f"pending_confirmation={text_counts['pending_confirmation']}, "
        f"superseded={text_counts['superseded']}, "
        f"effective_applied={text_counts['effective_applied']}); "
        f"правило `{TRAILING_RULE}`: изменено {rule_stats.get('changed_clips', 0)} клипов "
        f"(game={rule_stats.get('changed_by_source', {}).get('game', 0)}, "
        f"teacher={rule_stats.get('changed_by_source', {}).get('teacher', 0)}, "
        f"enabled={rule_stats.get('enabled')}; "
        f"скобки→'.': {rule_stats.get('brackets_to_period', 0)}, "
        f"скобки убраны после .!?…: {rule_stats.get('brackets_removed_existing_end', 0)}, "
        f"запятые→'...': {rule_stats.get('commas_to_ellipsis', 0)}, "
        f"запятые убраны после .../…: {rule_stats.get('commas_deduped_existing_ellipsis', 0)}, "
        f"двоеточий оставлено: {rule_stats.get('colons_kept', 0)}); "
        f"всего записей в `text_overrides.jsonl`: {text_counts['records_total']}; "
        f"изменено текстов в manifest: {text_counts['manifest_changed']} "
        f"(game={text_counts['manifest_changed_by_source'].get('game', 0)}, "
        f"teacher={text_counts['manifest_changed_by_source'].get('teacher', 0)})."
    )
    lines.append("")
    sep_by_source: Counter[str] = Counter(
        str(item["source"]) for item in plan["dispositions"] if item["inclusion"] == "separate_pool"
    )
    exc_by_source: Counter[str] = Counter(
        str(item["source"]) for item in plan["dispositions"] if item["inclusion"] == "exclude"
    )
    source_rows = []
    for source in sorted(counts["by_source"]):
        included = counts["included_by_source"].get(source, 0)
        pending = counts["pending_by_source_split"].get(f"{source}:train", 0) + counts[
            "pending_by_source_split"
        ].get(f"{source}:dev", 0)
        source_rows.append([
            source,
            counts["by_source"][source],
            included,
            exc_by_source.get(source, 0),
            pending,
            sep_by_source.get(source, 0),
            f"{durations['included_by_source_s'].get(source, 0.0):.2f}",
        ])
    lines.append(
        _table(
            ["source", "исходных", "включено", "исключено", "pending", "separate_pool", "длит. включ., с"],
            source_rows,
        )
    )
    lines.append("")
    lines.append(
        f"- Суммарная длительность: исходная {durations['source_total_s']:.2f} с; "
        f"включённая {durations['included_total_s']:.2f} с; "
        f"доля game в включённом аудиовремени: "
        + (
            f"{100.0 * durations['game_share_of_included_s']:.1f}%"
            if durations["game_share_of_included_s"] is not None
            else "—"
        )
        + "."
    )
    lines.append("")

    lines.append("## 2. Split (сохранён без пересева и компенсации)")
    lines.append("")
    split = plan["split"]
    split_rows = []
    sep_by_split = Counter(
        str(item["split"]) for item in plan["dispositions"] if item["inclusion"] == "separate_pool"
    )
    for split_name in sorted(split["source_distribution"]):
        split_rows.append([
            split_name,
            split["source_distribution"].get(split_name, 0),
            split["included_distribution"].get(split_name, 0),
            split["excluded_distribution"].get(split_name, 0),
            split["pending_distribution"].get(split_name, 0),
            sep_by_split.get(split_name, 0),
            f"{durations['included_by_split_s'].get(split_name, 0.0):.2f}",
        ])
    lines.append(_table(
        ["split", "исходно", "включено", "исключено", "pending", "separate_pool", "длит. включ., с"],
        split_rows,
    ))
    lines.append("")
    lines.append(
        f"- `excluded_dev`: {len(split['excluded_dev'])} "
        f"({', '.join(split['excluded_dev'][:10]) or 'пусто'})."
    )
    game_dev_pending_detail = ", ".join(
        f"{key.rsplit(':', 1)[1].removeprefix('pending_owner_decision_') or key.rsplit(':', 1)[1]}={value}"
        for key, value in sorted(counts.get("pending_by_source_split_reason", {}).items())
        if key.startswith("game:dev:")
    )
    lines.append(
        f"- Game dev в pending: {split['pending_game_dev_count']} клипов"
        + (f" ({game_dev_pending_detail})" if game_dev_pending_detail else "")
        + "; при подтверждении исключения — отдельный diagnostic набор, не для обучения; "
        "dev не компенсируется."
    )
    lines.append("")
    split_overrides = split.get("split_overrides") or {}
    if split_overrides:
        override_desc = ", ".join(
            f"`{clip_id}` {info['from']}→{info['to']}"
            for clip_id, info in sorted(split_overrides.items())
        )
        lines.append(
            f"- Явные split overrides (`policy.split_overrides`): {len(split_overrides)} клипов "
            f"({override_desc}); train/dev не пересеваются, кроме перечисленных переопределений."
        )
    else:
        lines.append(
            "- Train/dev для всех включённых клипов совпадают с исходными; "
            "train/dev не пересеваются."
        )
    lines.append("")

    lines.append("## 3. Pending (ожидают решения владельца 1–3)")
    lines.append("")
    pending_rows = []
    for reason, count in sorted(counts["pending_by_reason"].items(), key=lambda item: (-item[1], item[0])):
        pending_rows.append([reason, count])
    if pending_rows:
        lines.append(_table(["причина", "клипов"], pending_rows))
        lines.append("")
        lines.append(
            "Pending-клипы не включены в `manifest.jsonl` и не отнесены к excluded; "
            "их решения сохранены в `dispositions.jsonl`."
        )
    else:
        lines.append("Pending-клипов нет.")
    lines.append("")

    lines.append("## 4. Исключённые классы")
    lines.append("")
    if counts["excluded_by_class"]:
        lines.append(_table(
            ["класс", "клипов"],
            [[name, value] for name, value in counts["excluded_by_class"].items()],
        ))
    else:
        lines.append(
            "Подтверждённых исключений пока нет; файлы классов в `excluded/` созданы пустыми "
            f"({', '.join(plan['excluded_classes'])})."
        )
    lines.append("")

    lines.append("## 5. Separate pool (не manifest и не excluded)")
    lines.append("")
    if counts["separate_pool_by_name"]:
        sep_rows = []
        for pool_name, info in sorted(plan["split"]["separate_pool"].items()):
            preview = ", ".join(info["clip_ids"][:10]) + (" …" if len(info["clip_ids"]) > 10 else "")
            sep_rows.append([
                pool_name,
                info["count"],
                ", ".join(f"{k}={v}" for k, v in sorted(info["by_split"].items())),
                ", ".join(f"{k}={v}" for k, v in sorted(info["by_source"].items())),
                preview,
                f"separate_pool/{pool_name}.jsonl",
            ])
        lines.append(_table(
            ["pool", "клипов", "по split", "по source", "clip_id (первые 10)", "файл"],
            sep_rows,
        ))
        lines.append("")
        lines.append(
            "Separate_pool-клипы не включены в `manifest.jsonl`, не отнесены к `excluded` "
            "и записаны в `separate_pool/<pool>.jsonl` и `split.json` → `separate_pool`."
        )
    else:
        lines.append("Separate_pool-клипов нет.")
    lines.append("")

    lines.append("## 6. Политика и текстовые правки")
    lines.append("")
    teacher_total = counts["by_source"].get("teacher", 0)
    teacher_included = counts["included_by_source"].get("teacher", 0)
    teacher_sources = counts.get("decision_source_by_source", {}).get("teacher", {})
    lines.append(
        f"- `teacher_policy = {policy['teacher_policy']}`: teacher включено "
        f"{teacher_included}/{teacher_total}; decision_source по teacher: {teacher_sources}; "
        "bulk-политика не создаёт фиктивных ручных событий в decisions.jsonl."
    )
    text_policy = policy["text_policy"]
    lines.append(
        f"- `text_policy`: allow_keep_text_edits={text_policy['allow_keep_text_edits']}, "
        f"require_fix_text_override={text_policy['require_fix_text_override']}, "
        f"trailing_replacement_enabled={text_policy['trailing_replacement_enabled']} "
        f"(brackets={text_policy['trailing_bracket_replacement']!r}, "
        f"comma={text_policy['trailing_comma_replacement']!r}, "
        f"colon={text_policy['trailing_colon_replacement']!r})."
    )
    lines.append(
        f"- Ручные text overrides: {text_counts['total']} "
        f"(applied={text_counts['applied']}, pending_confirmation={text_counts['pending_confirmation']}, "
        f"superseded_by_trailing_rule={text_counts['superseded']}, "
        f"effective_applied={text_counts['effective_applied']})."
    )
    lines.append(
        f"- Правило `{TRAILING_RULE}` (v{rule_stats.get('rule_version')}): "
        f"изменено {rule_stats.get('changed_clips', 0)} клипов "
        f"(game={rule_stats.get('changed_by_source', {}).get('game', 0)}, "
        f"teacher={rule_stats.get('changed_by_source', {}).get('teacher', 0)}); "
        f"bracket_tails={rule_stats.get('bracket_tails', 0)}, "
        f"brackets→'.'={rule_stats.get('brackets_to_period', 0)}, "
        f"brackets убраны после .!?…={rule_stats.get('brackets_removed_existing_end', 0)}, "
        f"comma_tails={rule_stats.get('comma_tails', 0)}, "
        f"commas→'...'={rule_stats.get('commas_to_ellipsis', 0)}, "
        f"commas убраны после .../…={rule_stats.get('commas_deduped_existing_ellipsis', 0)}, "
        f"colons_kept={rule_stats.get('colons_kept', 0)}, "
        f"mixed_tails={rule_stats.get('mixed_tails', 0)}."
    )
    lines.append(
        f"- Итого изменено текстов в manifest: {text_counts['manifest_changed']} "
        f"(game={text_counts['manifest_changed_by_source'].get('game', 0)}, "
        f"teacher={text_counts['manifest_changed_by_source'].get('teacher', 0)}); "
        f"записей в `text_overrides.jsonl`: {text_counts['records_total']}."
    )
    lines.append("")
    override_rows = []
    for item in plan["text_overrides"]:
        override_rows.append([
            item["clip_id"],
            item.get("source") or "manual",
            item["status"],
            "да" if item.get("superseded_by_trailing_rule") else "нет",
            "да" if item["needs_confirmation"] else "нет",
            item["original_text"],
            item["overridden_text"],
            item.get("original_tail") if item.get("original_tail") is not None else "",
            item.get("replacement") if item.get("replacement") is not None else "",
            item.get("comment") or "",
            item["note"],
        ])
    lines.append(_table(
        [
            "clip_id", "source", "статус", "superseded", "needs_conf.", "было", "стало",
            "tail", "replacement", "комментарий", "note",
        ],
        override_rows,
    ))
    lines.append("")

    lines.append("## 7. Заметки и наблюдения")
    lines.append("")
    noted = [item for item in plan["dispositions"] if item["note"]]
    if noted:
        lines.append(_table(
            ["clip_id", "inclusion", "заметка"],
            [[item["clip_id"], item["inclusion"], item["note"]] for item in noted[:80]],
        ))
        if len(noted) > 80:
            lines.append(f"\nПоказаны первые 80 из {len(noted)} записей с заметками.")
    else:
        lines.append("Заметок нет.")
    lines.append("")

    lines.append("## 8. Ограничения и следующие шаги")
    lines.append("")
    lines.append("- Канонический `artifacts/inputs/dataset/` и исходный запуск не изменены; WAV не копировались.")
    lines.append(
        "- Аудио не редактировалось и не перегенерировалось; правки касаются только текста в manifest."
    )
    lines.append(
        "- Глобальное правило заменяет только завершающий знак(и) в самом конце фразы: "
        "`)`/`(` → `.` (если перед скобкой уже `.`/`!`/`?`/`…`, скобка убирается без дублирования), "
        "`,` → `...` (после уже стоящих `...`/`…` запятая убирается), `:` остаётся как есть; "
        "внутренняя пунктуация, `? ! . … — «»`, `ё` и `U+0301` не изменяются; смешанные хвосты "
        "обрабатываются детерминированно (запятая имеет приоритет над скобкой, двоеточие сохраняется)."
    )
    pending_reason_names = ", ".join(sorted(counts["pending_by_reason"])) or "нет"
    lines.append(
        f"- Pending-классы ({pending_reason_names}) не исключены самовольно: "
        "владелец должен принять решения, после чего достаточно обновить политику и повторить `derive`."
    )
    lines.append(
        "- При подтверждении исключений game dev-клипы остаются отдельным диагностическим набором "
        "`excluded/...`, не для обучения; dev не компенсируется."
    )
    lines.append(
        "- Проверка производного корпуса через `mita.audit scan`/обучение — следующий шаг после "
        "закрытия pending и утверждения политики."
    )
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        cells = [str(cell).replace("|", "\\|").replace("\n", " ") for cell in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def next_derived_run_id(runs_dir: Path) -> str:
    base = f"{utc_compact()}-{DERIVED_SUFFIX}"
    candidate = base
    counter = 2
    while (runs_dir / candidate).exists():
        candidate = f"{base}-{counter}"
        counter += 1
    return candidate


def _serialize_artifacts(plan: dict[str, Any], meta_base: dict[str, Any]) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    files[DERIVED_RUN_FILES["policy"]] = json_dumps_pretty(plan["policy"]).encode("utf-8")
    files[DERIVED_RUN_FILES["dispositions"]] = "".join(
        json_dumps_line(row) + "\n" for row in plan["dispositions"]
    ).encode("utf-8")
    files[DERIVED_RUN_FILES["text_overrides"]] = "".join(
        json_dumps_line(row) + "\n" for row in plan["text_overrides"]
    ).encode("utf-8")
    files[DERIVED_RUN_FILES["manifest"]] = "".join(
        json_dumps_line(row) + "\n" for row in plan["manifest"]
    ).encode("utf-8")
    files[DERIVED_RUN_FILES["split"]] = json_dumps_pretty(plan["split"]).encode("utf-8")
    for class_name in plan["excluded_classes"]:
        rows = plan["excluded_by_class"].get(class_name, [])
        files[f"excluded/{class_name}.jsonl"] = "".join(
            json_dumps_line(row) + "\n" for row in rows
        ).encode("utf-8")
    for pool_name, rows in sorted(plan.get("separate_pools", {}).items()):
        files[f"separate_pool/{pool_name}.jsonl"] = "".join(
            json_dumps_line(row) + "\n" for row in rows
        ).encode("utf-8")

    outputs: dict[str, Any] = {}
    for relative, data in sorted(files.items()):
        outputs[relative] = {"path": relative, "sha256": sha256_bytes(data), "bytes": len(data)}
    outputs[DERIVED_RUN_FILES["manifest"]]["rows"] = len(plan["manifest"])
    outputs[DERIVED_RUN_FILES["dispositions"]]["rows"] = len(plan["dispositions"])
    outputs[DERIVED_RUN_FILES["text_overrides"]]["rows"] = len(plan["text_overrides"])
    outputs[DERIVED_RUN_FILES["split"]]["excluded_dev"] = len(plan["split"]["excluded_dev"])
    outputs[DERIVED_RUN_FILES["split"]]["separate_pool"] = {
        name: info["count"] for name, info in plan["split"]["separate_pool"].items()
    }
    meta = copy.deepcopy(meta_base)
    meta["outputs"] = outputs
    meta["derived_manifest_sha256"] = outputs[DERIVED_RUN_FILES["manifest"]]["sha256"]
    meta["status"] = plan["status"]
    meta["status_reason"] = plan["status_reason"]
    report_text = _render_report(plan, meta)
    report_bytes = report_text.encode("utf-8")
    files[DERIVED_RUN_FILES["report"]] = report_bytes
    outputs[DERIVED_RUN_FILES["report"]] = {
        "path": DERIVED_RUN_FILES["report"],
        "sha256": sha256_bytes(report_bytes),
        "bytes": len(report_bytes),
    }
    meta["outputs"] = outputs
    files[DERIVED_RUN_FILES["run"]] = json_dumps_pretty(meta).encode("utf-8")
    return files


def build_meta_base(plan: dict[str, Any], run_id: str, created_at: str) -> dict[str, Any]:
    source = plan["source_info"]
    return {
        "schema_version": 1,
        "kind": "derived_corpus",
        "run_id": run_id,
        "created_at": created_at,
        "tool": {"name": "mita.audit.derive", "version": __version__},
        "source_run_id": source["run_id"],
        "source_run_dir": source["run_dir"],
        "source_manifest_sha256": source["manifest_sha256"],
        "decisions_sha256": source["decisions_sha256"],
        "policy_file": display_path(plan["policy_path"]),
        "policy_sha256": plan["policy_sha256"],
        "audio_root": plan["audio_root"],
        "split_policy": {
            "preserve_split": True,
            "dev_compensation": False,
            "method": "preserve_source_split",
        },
        "teacher_policy": plan["policy"]["teacher_policy"],
        "source": source,
        "counts": plan["counts"],
        "durations_s": plan["durations"],
        "text_overrides": plan["counts"]["text_overrides"],
        "text_rules": plan["counts"]["text_rules"],
        "pending": {
            "total": plan["counts"]["pending"],
            "by_reason": plan["counts"]["pending_by_reason"],
            "by_source_split": plan["counts"]["pending_by_source_split"],
        },
        "separate_pool": {
            "total": plan["counts"]["separate_pool"],
            "by_name": plan["counts"]["separate_pool_by_name"],
            "by_split": plan["counts"]["separate_pool_by_split"],
        },
        "excluded": {
            "total": plan["counts"]["excluded"],
            "by_class": plan["counts"]["excluded_by_class"],
            "classes": plan["excluded_classes"],
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": _numpy_version(),
            "platform": platform.platform(),
            "tool_version": __version__,
        },
    }


def write_derived_run(plan: dict[str, Any], runs_dir: Path, run_id: str | None = None) -> dict[str, Any]:
    if run_id is not None:
        try:
            validate_safe_id(run_id, "run_id")
        except ValueError as exc:
            raise DeriveError(str(exc)) from exc
    created_dir: Path | None = None
    chosen_id = run_id
    try:
        if run_id is not None:
            created_dir = artifacts.create_run_dir(runs_dir, run_id)
        else:
            for _ in range(100):
                chosen_id = next_derived_run_id(runs_dir)
                try:
                    created_dir = artifacts.create_run_dir(runs_dir, chosen_id)
                    break
                except artifacts.ArtifactError:
                    continue
            if created_dir is None:
                raise DeriveError("cannot allocate a new derived run directory")
        assert chosen_id is not None
        created_at = utc_now()
        meta_base = build_meta_base(plan, chosen_id, created_at)
        files = _serialize_artifacts(plan, meta_base)
        for relative, data in sorted(files.items()):
            artifacts.write_bytes_atomic(created_dir / relative, data)
        meta = artifacts.read_json(created_dir / DERIVED_RUN_FILES["run"])
        return {"run_id": chosen_id, "run_dir": created_dir, "meta": meta}
    except Exception:
        if created_dir is not None:
            shutil.rmtree(created_dir, ignore_errors=True)
        raise


def _numpy_version() -> str | None:
    try:
        import numpy  # noqa: PLC0415

        return numpy.__version__
    except Exception:  # noqa: BLE001
        return None


def format_derive_plan(plan: dict[str, Any], target_dir: Path | None = None) -> str:
    counts = plan["counts"]
    lines = []
    lines.append(
        f"Source run: {plan['source_info']['run_id']} ({plan['source_info']['run_dir']}); "
        f"manifest sha256 {plan['source_info']['manifest_sha256']}"
    )
    lines.append(
        f"Policy: {display_path(plan['policy_path'])}; sha256 {plan['policy_sha256']}; "
        f"teacher_policy={plan['policy']['teacher_policy']}"
    )
    if target_dir is not None:
        lines.append(f"Target derived run: {display_path(target_dir)}")
    lines.append(
        f"Dispositions: {counts['dispositions']} = include {counts['included']} + "
        f"exclude {counts['excluded']} + pending {counts['pending']} + separate_pool {counts['separate_pool']}"
    )
    lines.append(
        f"Status: {plan['status']} (pending={counts['pending']}); "
        f"included duration {plan['durations']['included_total_s']:.2f} s; "
        f"game share {plan['durations']['game_share_of_included_s']}"
    )
    if counts["pending_by_reason"]:
        lines.append("Pending by reason: " + ", ".join(
            f"{reason}={value}" for reason, value in sorted(counts["pending_by_reason"].items())
        ))
    lines.append(
        f"Text overrides: {counts['text_overrides']['total']} "
        f"(applied={counts['text_overrides']['applied']}, "
        f"pending_confirmation={counts['text_overrides']['pending_confirmation']})"
    )
    rule_stats = counts["text_rules"].get(TRAILING_RULE, {})
    lines.append(
        f"Text rule {TRAILING_RULE}: enabled={rule_stats.get('enabled')} "
        f"changed={rule_stats.get('changed_clips', 0)} "
        f"(game={rule_stats.get('changed_by_source', {}).get('game', 0)}, "
        f"teacher={rule_stats.get('changed_by_source', {}).get('teacher', 0)}); "
        f"records_total={counts['text_overrides']['records_total']}"
    )
    split_overrides = plan["split"].get("split_overrides") or {}
    if split_overrides:
        lines.append(
            "Split overrides: "
            + ", ".join(
                f"{clip_id} {info['from']}->{info['to']}"
                for clip_id, info in sorted(split_overrides.items())
            )
        )
    if counts.get("separate_pool", 0):
        lines.append(
            "Separate pool by name: "
            + ", ".join(
                f"{name}={value}" for name, value in sorted(counts.get("separate_pool_by_name", {}).items())
            )
        )
    return "\n".join(lines)


def resolve_policy_path(value: str | Path) -> Path:
    return resolve_repo_path(value)
