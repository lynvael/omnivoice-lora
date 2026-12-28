"""Stress suite: independent stress cases, text-path probe and RUAccent comparison.

Artifacts are written under ``artifacts/runs/data_quality/<run_id>/stress/`` (or an explicit new
``--out`` run directory). Both modes write a self-contained suite folder:

    cases.jsonl        cases with markup formats A-E and expected stresses
    probe.jsonl        real OmniVoice text-path results per format and model
    ruaccent.jsonl     RUAccent candidate stressor output vs manual expectations
    generations.jsonl  optional minimal audio demo (with --with-audio)
    audio/             optional lossless float32 WAV files from the TTS worker
    listening.jsonl    manual listening template (only with audio)
    settings.json      parameters, models/hashes, versions, summaries, manual steps
    run.json           standalone run metadata (not written in --run attach mode)
"""

from __future__ import annotations

import copy
import os
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mita import paths
from mita.audit import __version__, artifacts
from mita.audit.cases import stress_v1
from mita.audit.cases.stress_v1 import ACUTE, FORMAT_DESCRIPTIONS, FORMATS
from mita.audit.inventory import display_path, resolve_repo_path
from mita.audit.schema import SCHEMA_VERSION, sha256_file, utc_now
from mita.audit.suites.common import (
    OFFLINE_ENV,
    TargetError,
    resolve_model_path,
    resolve_runs_dir,
    run_worker_jsonl,
)
from mita.audit.suites.common import resolve_target as resolve_target_common

SUITE_DIR_NAME = "stress"
SUITE_SLUG = "stress"
VENDOR_PYTHON = paths.vendor_root() / "OmniVoice" / ".venv" / "Scripts" / "python.exe"
RUACCENT_PYTHON = paths.vendor_root() / "ruaccent" / ".venv" / "Scripts" / "python.exe"
RUACCENT_REVISION = "b78ae5ea1e62beaf138bed1865cd8c3b0b5ca855"
RUACCENT_RESOURCES = paths.vendor_root() / "ruaccent" / "resources" / RUACCENT_REVISION
RUACCENT_MODEL_SIZE = "turbo3.1"
RUACCENT_DEVICE = "CPU"
BASE_SNAPSHOT_COMMIT = "3fc979d1cd72492cd679c5ac2611e0d7ac047ba1"
BASE_SNAPSHOT_REL = Path("models--k2-fsa--OmniVoice") / "snapshots" / BASE_SNAPSHOT_COMMIT
R32_MODEL_LABEL = "r32-1200"
R32_SKIP_NOTE = (
    "r32-1200 probe model skipped: pass --r32-adapter DIR with an existing r32 LoRA adapter "
    "directory to include it (default checkpoint-1200 was deleted under ADR-0003 retention)"
)
AUDIO_DEMO_CASES = ("hom_dorogoy_a", "hom_dorogoy_b")
AUDIO_MODEL_LABEL = "r16-2400"
PROBE_TIMEOUT_S = 1800
RUACCENT_TIMEOUT_S = 900
TTS_TIMEOUT_S = 1800

PROBE_API_PAYLOAD: dict[str, Any] = {
    "language": "ru",
    "instructions": "mita",
    "seed": 1234,
    "num_step": 64,
    "guidance_scale": 2.0,
    "t_shift": 0.1,
}

AUDIO_PARAMS: dict[str, Any] = {
    "model_path": "models",
    "device": "cuda:0",
    "dtype": "bfloat16",
    "instruct": "mita",
    "language": "ru",
    "num_step": 64,
    "guidance_scale": 2.0,
    "t_shift": 0.1,
    "seed": 1234,
    "speed": 1.0,
    "duration": None,
    "layer_penalty_factor": 5.0,
    "position_temperature": 5.0,
    "class_temperature": 0.0,
    "denoise": True,
    "preprocess_prompt": True,
    "postprocess_output": True,
    "chunk_duration": 15.0,
    "chunk_threshold": 30.0,
}

class StressError(Exception):
    """Fatal stress-suite plan/run error."""


# --------------------------------------------------------------------------- #
#  Model discovery and provenance
# --------------------------------------------------------------------------- #

def default_base_snapshot() -> Path:
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")).expanduser()
    hub_cache = os.environ.get("HF_HUB_CACHE")
    cache_root = Path(hub_cache).expanduser() if hub_cache else hf_home / "hub"
    return cache_root / BASE_SNAPSHOT_REL


def _resolve_r32_adapter(r32_adapter: str | Path | None) -> Path | None:
    if r32_adapter is None:
        return None
    adapter = resolve_repo_path(r32_adapter)
    if not adapter.is_dir():
        raise StressError(
            f"--r32-adapter directory does not exist: {display_path(adapter)}; "
            "pass an existing r32 LoRA adapter directory or omit --r32-adapter to skip the "
            f"{R32_MODEL_LABEL} probe model"
        )
    return adapter


def _skipped_model_fields(specs: list[dict[str, Any]]) -> dict[str, Any]:
    if any(spec["label"] == R32_MODEL_LABEL for spec in specs):
        return {"skipped_models": [], "skipped_models_note": None}
    return {"skipped_models": [R32_MODEL_LABEL], "skipped_models_note": R32_SKIP_NOTE}


def _patched_labels(specs: list[dict[str, Any]]) -> list[str]:
    return [spec["label"] for spec in specs if spec.get("patched_instruct_mode")]


def default_model_specs(
    base_snapshot: str | Path | None = None,
    r32_adapter: str | Path | None = None,
) -> list[dict[str, Any]]:
    base = resolve_repo_path(base_snapshot) if base_snapshot is not None else default_base_snapshot()
    adapter = _resolve_r32_adapter(r32_adapter)
    specs: list[dict[str, Any]] = [
        {
            "label": "r16-2400",
            "role": "merged_full_r16_2400",
            "path": paths.current_full_model_dir(),
            "adapter": None,
            "instruct_mode": "mita",
            "patched_instruct_mode": False,
            "instruct_note": (
                "production Mita model: instruct 'mita' is the intended training/runtime recipe; "
                "the in-memory whitelist patch mirrors mita/runtime"
            ),
        },
        {
            "label": "clean-base",
            "role": "clean_base_snapshot",
            "path": base,
            "adapter": None,
            "instruct_mode": "mita",
            "patched_instruct_mode": True,
            "instruct_note": (
                "clean base snapshot: 'mita' is not a stock base instruct and is accepted only via the "
                "in-memory patch_instruct('mita'); text-path markup check only, "
                "not stock-base behavior or acoustic comparison"
            ),
        },
    ]
    if adapter is not None:
        specs.append(
            {
                "label": R32_MODEL_LABEL,
                "role": "clean_base_plus_r32_lora_adapter",
                "path": base,
                "adapter": adapter,
                "instruct_mode": "mita",
                "patched_instruct_mode": True,
                "instruct_note": (
                    "base snapshot + r32 LoRA adapter: 'mita' is accepted via the in-memory "
                    "patch_instruct('mita'); marked patched_instruct_mode; text-path markup check only, "
                    "not acoustic comparison"
                ),
            }
        )
    return specs


def _file_identity(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"path": display_path(path), "exists": False}
    digest = sha256_file(path)
    return {"path": display_path(path), "exists": True, "sha256": digest, "bytes": path.stat().st_size}


def _instruct_policy(specs: list[dict[str, Any]]) -> dict[str, Any]:
    """Document which probe models rely on the in-memory ``mita`` whitelist patch."""
    patched_labels = _patched_labels(specs)
    note = (
        (
            f"{' and '.join(patched_labels)} probe results are marked patched_instruct_mode=true: "
            "instruct 'mita' is only accepted via the in-memory whitelist patch, so these rows "
            "must not be read as stock-base behavior or used for acoustic comparison"
        )
        if patched_labels
        else "no probed model relies on the in-memory whitelist patch for 'mita'"
    )
    return {
        "mita_whitelist_patch": (
            "patch_instruct('mita') is applied in memory for all probed models "
            "(mita/runtime applies the same patch for production)"
        ),
        "note": note,
        "per_model": {
            spec["label"]: {
                "instruct_mode": spec.get("instruct_mode", "mita"),
                "patched_instruct_mode": bool(spec.get("patched_instruct_mode", False)),
                "instruct_note": spec.get("instruct_note"),
            }
            for spec in specs
        },
    }


def _model_provenance(spec: dict[str, Any], *, with_hashes: bool) -> dict[str, Any]:
    model_dir = Path(spec["path"])
    adapter_dir = Path(spec["adapter"]) if spec.get("adapter") else None
    entry: dict[str, Any] = {
        "label": spec["label"],
        "role": spec["role"],
        "path": display_path(model_dir),
        "exists": model_dir.is_dir(),
        "adapter": display_path(adapter_dir) if adapter_dir else None,
        "adapter_exists": adapter_dir.is_dir() if adapter_dir else None,
        "instruct_mode": spec.get("instruct_mode", "mita"),
        "patched_instruct_mode": bool(spec.get("patched_instruct_mode", False)),
        "instruct_note": spec.get("instruct_note"),
    }
    if with_hashes:
        entry["model_weights"] = _file_identity(model_dir / "model.safetensors")
        entry["tokenizer"] = _file_identity(model_dir / "tokenizer.json")
        if adapter_dir:
            entry["adapter_weights"] = _file_identity(adapter_dir / "adapter_model.safetensors")
            entry["adapter_config"] = _file_identity(adapter_dir / "adapter_config.json")
    return entry


# --------------------------------------------------------------------------- #
#  Target directory resolution
# --------------------------------------------------------------------------- #

def _resolve_runs_dir(runs_dir_override: str | Path | None) -> Path:
    return resolve_runs_dir(runs_dir_override)


def resolve_target(
    *,
    runs_dir: Path,
    run_id: str | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve the target run/suite directory without creating anything."""
    try:
        return resolve_target_common(
            runs_dir=runs_dir,
            suite_dir_name=SUITE_DIR_NAME,
            slug=SUITE_SLUG,
            run_id=run_id,
            out_dir=out_dir,
        )
    except TargetError as exc:
        raise StressError(str(exc)) from exc


# --------------------------------------------------------------------------- #
#  Worker subprocess runners (injectable for tests)
# --------------------------------------------------------------------------- #

def default_probe_runner(requests: list[dict[str, Any]], specs: list[dict[str, Any]]) -> dict[str, Any]:
    cmd = [str(VENDOR_PYTHON), "-B", "-m", "mita.audit.workers.omnivoice_probe"]
    for spec in specs:
        cmd += ["--model", f"{spec['label']}={spec['path']}"]
        if spec.get("adapter"):
            cmd += ["--lora-adapter", f"{spec['label']}={spec['adapter']}"]
    cmd += ["--device", "cpu", "--dtype", "bfloat16"]
    return run_worker_jsonl(cmd, requests, timeout=PROBE_TIMEOUT_S)


def default_ruaccent_runner(requests: list[dict[str, Any]]) -> dict[str, Any]:
    cmd = [
        str(RUACCENT_PYTHON),
        "-B",
        "-m",
        "mita.audit.workers.ruaccent",
        "--resources",
        str(RUACCENT_RESOURCES),
        "--model-size",
        RUACCENT_MODEL_SIZE,
        "--device",
        RUACCENT_DEVICE,
    ]
    return run_worker_jsonl(cmd, requests, timeout=RUACCENT_TIMEOUT_S)


def default_tts_runner(requests: list[dict[str, Any]], audio_dir: Path, params: dict[str, Any]) -> dict[str, Any]:
    model_path = resolve_model_path(params["model_path"])
    cmd = [
        str(VENDOR_PYTHON),
        "-B",
        "-m",
        "mita.audit.workers.omnivoice_tts",
        "--model",
        str(model_path),
        "--audio-dir",
        str(audio_dir),
        "--device",
        str(params["device"]),
        "--dtype",
        str(params["dtype"]),
        "--instruct",
        str(params["instruct"]),
        "--language",
        str(params["language"]),
        "--num-step",
        str(params["num_step"]),
        "--guidance-scale",
        str(params["guidance_scale"]),
        "--t-shift",
        str(params["t_shift"]),
        "--seed",
        str(params["seed"]),
        "--speed",
        str(params["speed"]),
        "--layer-penalty-factor",
        str(params["layer_penalty_factor"]),
        "--position-temperature",
        str(params["position_temperature"]),
        "--class-temperature",
        str(params["class_temperature"]),
        "--chunk-duration",
        str(params["chunk_duration"]),
        "--chunk-threshold",
        str(params["chunk_threshold"]),
    ]
    if params.get("duration") is not None:
        cmd += ["--duration", str(params["duration"])]
    cmd += ["--no-denoise"] if not params["denoise"] else ["--denoise"]
    cmd += ["--no-preprocess-prompt"] if not params["preprocess_prompt"] else ["--preprocess-prompt"]
    return run_worker_jsonl(cmd, requests, timeout=TTS_TIMEOUT_S)


# --------------------------------------------------------------------------- #
#  RUAccent comparison
# --------------------------------------------------------------------------- #

def _empty_comparison(status: str, reason: str | None, expected_stress: str) -> dict[str, Any]:
    analysis = stress_v1.analyze_expected_stress(expected_stress)
    return {
        "status": status,
        "matched": None,
        "reason": reason,
        "expected": {
            "stress": expected_stress,
            "stressed_vowel": analysis["stressed_vowel"],
            "vowel_index": analysis["vowel_index"],
        },
        "observed": None,
        "observed_stress": None,
    }


def build_ruaccent_rows(
    cases: list[dict[str, Any]],
    responses: dict[str, dict[str, Any]],
    diagnostics: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in cases:
        case_id = case["case_id"]
        response = responses.get(case_id)
        base = {
            "case_id": case_id,
            "set": case["pool"],
            "text": case["text"],
            "target_word": case["target_word"],
            "target_sense": case["target_sense"],
            "expected_stress": case["expected_stress"],
            "annotation_source": case["annotation_source"],
            "manually_verified": case["manually_verified"],
        }
        if response is None:
            reason = diagnostics.get("error") or "no response from RUAccent worker"
            rows.append(
                {
                    **base,
                    "status": "error",
                    "code": "missing_response",
                    "message": reason,
                    "annotated_text": None,
                    "comparison": _empty_comparison("error", reason, case["expected_stress"]),
                }
            )
            continue
        status = response.get("status")
        if status == "ok":
            annotated = response.get("annotated_text")
            comparison = stress_v1.compare_ruaccent_output(
                annotated, case["text"], case["target_word"], case["expected_stress"],
                target_occurrence=int(case.get("target_occurrence", 1)),
            )
            rows.append(
                {
                    **base,
                    "status": "ok",
                    "code": None,
                    "message": None,
                    "annotated_text": annotated,
                    "comparison": comparison,
                }
            )
            continue
        code = response.get("code")
        message = response.get("message")
        rows.append(
            {
                **base,
                "status": str(status or "error"),
                "code": code,
                "message": message,
                "annotated_text": None,
                "comparison": _empty_comparison(
                    "not_run" if status == "not_run" else "error",
                    f"{code}: {message}" if code else message,
                    case["expected_stress"],
                ),
            }
        )
    return rows


def summarize_ruaccent(rows: list[dict[str, Any]]) -> dict[str, Any]:
    worker_status = Counter(row["status"] for row in rows)
    comparison_status = Counter(row["comparison"]["status"] for row in rows)
    mismatches = [
        {
            "case_id": row["case_id"],
            "target_word": row["target_word"],
            "expected_stress": row["expected_stress"],
            "observed_stress": row["comparison"].get("observed_stress"),
            "annotated_text": row["annotated_text"],
            "reason": row["comparison"].get("reason"),
        }
        for row in rows
        if row["comparison"]["status"] == "mismatch"
    ]
    return {
        "total_cases": len(rows),
        "worker_status_counts": dict(sorted(worker_status.items())),
        "comparison_status_counts": dict(sorted(comparison_status.items())),
        "matched": comparison_status.get("matched", 0),
        "mismatch": comparison_status.get("mismatch", 0),
        "unmarked": comparison_status.get("unmarked", 0),
        "not_found": comparison_status.get("not_found", 0),
        "invalid": comparison_status.get("invalid", 0),
        "not_run_or_error": comparison_status.get("not_run", 0) + comparison_status.get("error", 0),
        "mismatches": mismatches,
    }


# --------------------------------------------------------------------------- #
#  Probe analysis
# --------------------------------------------------------------------------- #

def build_probe_requests(expanded_cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []
    for case in expanded_cases:
        for fmt in case["formats"]:
            requests.append(
                {
                    "id": f"{case['case_id']}::{fmt['format']}",
                    "payload": {"input": fmt["api_input"], **PROBE_API_PAYLOAD},
                }
            )
    return requests


def analyze_probe_result(
    case: dict[str, Any],
    fmt: str,
    api_input: str,
    model_result: dict[str, Any],
    plain_ids: list[int] | None,
) -> dict[str, Any]:
    """Summarize one (case, format, model) probe result against its plain-form baseline."""
    status = model_result.get("status")
    if status != "ok":
        return {
            "status": status or "error",
            "effective_text_matches_api_input": None,
            "token_ids_equal_plain": None,
            "token_count_delta_vs_plain": None,
            "accent_survives_tokens": None,
            "plus_survives_tokens": None,
            "replacement_chars_decoded": None,
            "api_input_is_substring_of_decoded": None,
            "stressed_vowel_uppercase_in_decoded": None,
        }
    effective_text = model_result.get("effective_text")
    token_ids = model_result.get("text_token_ids") or []
    decoded = model_result.get("decoded_text") or ""
    api_accent = api_input.count(ACUTE)
    decoded_accent = decoded.count(ACUTE)
    api_plus = api_input.count("+")
    decoded_plus = decoded.count("+")
    analysis = stress_v1.analyze_expected_stress(case["expected_stress"])
    upper_vowel = analysis["stressed_vowel"].upper()
    return {
        "status": "ok",
        "effective_text_matches_api_input": effective_text == api_input,
        "effective_text_changed": isinstance(effective_text, str) and effective_text != api_input,
        "token_ids_equal_plain": None if plain_ids is None else token_ids == plain_ids,
        "token_count_delta_vs_plain": None if plain_ids is None else len(token_ids) - len(plain_ids),
        "accent_marks_api_input": api_accent,
        "accent_marks_decoded": decoded_accent,
        "accent_survives_tokens": (decoded_accent >= api_accent) if api_accent else None,
        "plus_marks_api_input": api_plus,
        "plus_marks_decoded": decoded_plus,
        "plus_survives_tokens": (decoded_plus > 0) if api_plus else None,
        "replacement_chars_decoded": decoded.count("\ufffd"),
        "api_input_is_substring_of_decoded": api_input in decoded,
        "stressed_vowel_uppercase_in_decoded": upper_vowel in decoded if fmt == "D" else None,
    }


def build_probe_rows(
    expanded_cases: list[dict[str, Any]],
    specs: list[dict[str, Any]],
    worker_result: dict[str, Any],
) -> list[dict[str, Any]]:
    responses = worker_result.get("responses") or {}
    diagnostics = worker_result.get("error")
    rows: list[dict[str, Any]] = []
    for case in expanded_cases:
        for fmt in case["formats"]:
            req_id = f"{case['case_id']}::{fmt['format']}"
            response = responses.get(req_id)
            row: dict[str, Any] = {
                "case_id": case["case_id"],
                "set": case["pool"],
                "format": fmt["format"],
                "description": FORMAT_DESCRIPTIONS[fmt["format"]],
                "api_input": fmt["api_input"],
                "expected_annotated_text": fmt["annotated_text"],
                "target_word": case["target_word"],
                "expected_stress": case["expected_stress"],
                "models": {},
            }
            for spec in specs:
                label = spec["label"]
                if response is None:
                    result: dict[str, Any] = {
                        "status": "error",
                        "code": "missing_response",
                        "error": diagnostics or "no response from probe worker",
                    }
                elif response.get("status") != "ok":
                    result = {
                        "status": response.get("status", "error"),
                        "code": response.get("code"),
                        "error": response.get("message"),
                    }
                else:
                    raw_result = (response.get("models") or {}).get(label)
                    result: dict[str, Any] = (
                        copy.deepcopy(raw_result) if isinstance(raw_result, dict) else {}
                    )
                    if not result:
                        result = {
                            "status": "error",
                            "code": "missing_model",
                            "error": f"model label {label!r} missing from probe response",
                        }
                result["instruct_mode"] = spec.get("instruct_mode", "mita")
                result["patched_instruct_mode"] = bool(spec.get("patched_instruct_mode", False))
                if spec.get("instruct_note"):
                    result["instruct_note"] = spec["instruct_note"]
                row["models"][label] = result
            rows.append(row)

    plain_ids: dict[tuple[str, str], list[int] | None] = {}
    for row in rows:
        if row["format"] != "A":
            continue
        for label, result in row["models"].items():
            if result.get("status") == "ok":
                plain_ids[(row["case_id"], label)] = result.get("text_token_ids")
            else:
                plain_ids[(row["case_id"], label)] = None
    case_by_id = {case["case_id"]: case for case in expanded_cases}
    for row in rows:
        case = case_by_id[row["case_id"]]
        for label, result in row["models"].items():
            result["analysis"] = analyze_probe_result(
                case,
                row["format"],
                row["api_input"],
                result,
                plain_ids.get((row["case_id"], label)),
            )
    return rows


def summarize_probe(rows: list[dict[str, Any]], specs: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for spec in specs:
        label = spec["label"]
        per_format: dict[str, Any] = {}
        for fmt in FORMATS:
            results = [row["models"][label] for row in rows if row["format"] == fmt]
            status_counts = Counter(str(result.get("status")) for result in results)
            entry: dict[str, Any] = {
                "total": len(results),
                "status_counts": dict(sorted(status_counts.items())),
            }
            analyses = [result.get("analysis") or {} for result in results if result.get("status") == "ok"]
            if analyses:
                entry["effective_text_preserved"] = sum(
                    1 for analysis in analyses if analysis.get("effective_text_matches_api_input")
                )
                entry["token_ids_equal_plain"] = sum(
                    1 for analysis in analyses if analysis.get("token_ids_equal_plain") is True
                )
                entry["token_ids_differ_from_plain"] = sum(
                    1 for analysis in analyses if analysis.get("token_ids_equal_plain") is False
                )
                accent_applicable = [
                    analysis for analysis in analyses if analysis.get("accent_survives_tokens") is not None
                ]
                entry["accent_survives_tokens"] = {
                    "applicable": len(accent_applicable),
                    "true": sum(1 for a in accent_applicable if a["accent_survives_tokens"]),
                    "false": sum(1 for a in accent_applicable if not a["accent_survives_tokens"]),
                }
                plus_applicable = [
                    analysis for analysis in analyses if analysis.get("plus_survives_tokens") is not None
                ]
                entry["plus_survives_tokens"] = {
                    "applicable": len(plus_applicable),
                    "true": sum(1 for a in plus_applicable if a["plus_survives_tokens"]),
                    "false": sum(1 for a in plus_applicable if not a["plus_survives_tokens"]),
                }
                entry["replacement_char_cases"] = sum(
                    1 for analysis in analyses if (analysis.get("replacement_chars_decoded") or 0) > 0
                )
                deltas: list[int] = [
                    int(analysis["token_count_delta_vs_plain"])
                    for analysis in analyses
                    if isinstance(analysis.get("token_count_delta_vs_plain"), int)
                ]
                if deltas:
                    entry["token_count_delta_vs_plain"] = {"min": min(deltas), "max": max(deltas)}
            per_format[fmt] = entry
        summary[label] = per_format
    return summary


# --------------------------------------------------------------------------- #
#  Audio demo (optional minimal listening set)
# --------------------------------------------------------------------------- #

def build_audio_requests(
    expanded_cases: list[dict[str, Any]],
    audio_case_ids: list[str],
) -> list[dict[str, Any]]:
    by_id = {case["case_id"]: case for case in expanded_cases}
    missing = [case_id for case_id in audio_case_ids if case_id not in by_id]
    if missing:
        raise StressError(f"audio cases not found: {missing}")
    requests: list[dict[str, Any]] = []
    for case_id in audio_case_ids:
        for fmt in by_id[case_id]["formats"]:
            requests.append({"id": f"{case_id}__{fmt['format']}", "text": fmt["api_input"]})
    return requests


def build_generation_rows(
    expanded_cases: list[dict[str, Any]],
    audio_case_ids: list[str],
    audio_dir: Path,
    worker_result: dict[str, Any],
) -> list[dict[str, Any]]:
    by_id = {case["case_id"]: case for case in expanded_cases}
    responses = worker_result.get("responses") or {}
    diagnostics = worker_result.get("error")
    rows: list[dict[str, Any]] = []
    for case_id in audio_case_ids:
        case = by_id[case_id]
        for fmt in case["formats"]:
            req_id = f"{case_id}__{fmt['format']}"
            response = responses.get(req_id)
            base = {
                "case_id": case_id,
                "format": fmt["format"],
                "api_input": fmt["api_input"],
                "target_word": case["target_word"],
                "expected_stress": case["expected_stress"],
                "annotation_source": case["annotation_source"],
                "manually_verified": case["manually_verified"],
                "seed": AUDIO_PARAMS["seed"],
                "model_label": AUDIO_MODEL_LABEL,
                "model_path": display_path(resolve_model_path(AUDIO_PARAMS["model_path"])),
                "parameters": AUDIO_PARAMS,
            }
            if response is None:
                rows.append(
                    {
                        **base,
                        "status": "error",
                        "code": "missing_response",
                        "error": diagnostics or "no response from TTS worker",
                        "wav": None,
                        "wav_sha256": None,
                    }
                )
                continue
            if response.get("status") != "ok":
                rows.append(
                    {
                        **base,
                        "status": str(response.get("status", "error")),
                        "code": response.get("code"),
                        "error": response.get("message"),
                        "wav": None,
                        "wav_sha256": None,
                    }
                )
                continue
            filename = response.get("wav")
            wav_path = audio_dir / filename if isinstance(filename, str) else None
            row = {
                **base,
                "status": "ok",
                "code": None,
                "error": None,
                "wav": f"audio/{filename}" if isinstance(filename, str) else None,
                "wav_sha256": response.get("wav_sha256"),
                "wav_bytes": response.get("wav_bytes"),
                "wav_subtype": response.get("wav_subtype"),
                "sample_rate": response.get("sample_rate"),
                "samples": response.get("samples"),
                "duration_s": response.get("duration_s"),
                "rms": response.get("rms"),
                "peak": response.get("peak"),
                "wall_s": response.get("wall_s"),
                "worker_parameters": response.get("parameters"),
                "runtime": response.get("runtime"),
                "cuda_peak_allocated_mb": response.get("cuda_peak_allocated_mb"),
            }
            if wav_path is None or not wav_path.is_file():
                row["status"] = "error"
                row["code"] = "wav_missing"
                row["error"] = f"worker reported wav {filename!r} but file is missing"
            else:
                actual_sha = sha256_file(wav_path)
                if actual_sha != row["wav_sha256"]:
                    row["status"] = "error"
                    row["code"] = "wav_hash_mismatch"
                    row["error"] = f"wav sha256 mismatch: worker {row['wav_sha256']} actual {actual_sha}"
                    row["wav_sha256_actual"] = actual_sha
            rows.append(row)
    return rows


def make_stress_listening_template(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    template = []
    for row in rows:
        if row.get("status") != "ok":
            continue
        template.append(
            {
                "case_id": row["case_id"],
                "format": row["format"],
                "wav": row["wav"],
                "target_word": row["target_word"],
                "expected_stress": row["expected_stress"],
                "target_stress_audible": None,
                "verdict": None,
                "verdict_options": ["keep", "review", "fix_text", "regenerate", "exclude_candidate"],
                "comment": None,
                "listener": None,
                "reviewed_at": None,
            }
        )
    return template


# --------------------------------------------------------------------------- #
#  Plan (dry-run)
# --------------------------------------------------------------------------- #

def _load_cases(cases_path: str | Path | None) -> tuple[list[dict[str, Any]], str]:
    if cases_path is None:
        return stress_v1.builtin_cases(), "builtin:mita.audit.cases.stress_v1"
    try:
        return stress_v1.load_cases_file(cases_path), display_path(resolve_repo_path(cases_path))
    except ValueError as exc:
        raise StressError(str(exc)) from exc


def build_stress_plan(
    *,
    cases_path: str | Path | None = None,
    runs_dir_override: str | Path | None = None,
    run_id: str | None = None,
    out_dir: str | Path | None = None,
    with_audio: bool = False,
    base_snapshot: str | Path | None = None,
    r32_adapter: str | Path | None = None,
    audio_cases: list[str] | None = None,
) -> dict[str, Any]:
    _resolve_r32_adapter(r32_adapter)
    runs_dir = _resolve_runs_dir(runs_dir_override)
    raw_cases, cases_source = _load_cases(cases_path)
    try:
        cases = stress_v1.validate_cases(raw_cases)
    except ValueError as exc:
        raise StressError(str(exc)) from exc
    target = resolve_target(runs_dir=runs_dir, run_id=run_id, out_dir=out_dir)
    specs = default_model_specs(base_snapshot, r32_adapter)
    skipped = _skipped_model_fields(specs)
    pairs = sorted({case["pair_id"] for case in cases if case.get("pair_id")})
    audio_case_ids = list(audio_cases if audio_cases is not None else AUDIO_DEMO_CASES)
    if with_audio:
        known = {case["case_id"] for case in cases}
        missing = [case_id for case_id in audio_case_ids if case_id not in known]
        if missing:
            raise StressError(f"audio cases not in dataset: {missing}")
    pool_counts = Counter(case["pool"] for case in cases)
    return {
        "suite": SUITE_SLUG,
        "dataset_id": stress_v1.DATASET_ID,
        "cases_source": cases_source,
        "cases_count": len(cases),
        "formats": list(FORMATS),
        "probe_requests": len(cases) * len(FORMATS),
        "pool_counts": dict(sorted(pool_counts.items())),
        "homograph_pairs": pairs,
        "target": {
            "mode": target["mode"],
            "run_id": target["run_id"],
            "run_dir": display_path(target["run_dir"]),
            "suite_dir": display_path(target["suite_dir"]),
        },
        "models": [
            {
                "label": spec["label"],
                "role": spec["role"],
                "path": display_path(Path(spec["path"])),
                "exists": Path(spec["path"]).is_dir(),
                "adapter": display_path(Path(spec["adapter"])) if spec.get("adapter") else None,
                "adapter_exists": Path(spec["adapter"]).is_dir() if spec.get("adapter") else None,
                "instruct_mode": spec.get("instruct_mode", "mita"),
                "patched_instruct_mode": bool(spec.get("patched_instruct_mode", False)),
                "instruct_note": spec.get("instruct_note"),
            }
            for spec in specs
        ],
        **skipped,
        "instruct_policy": _instruct_policy(specs),
        "ruaccent": {
            "python": display_path(RUACCENT_PYTHON),
            "python_exists": RUACCENT_PYTHON.is_file(),
            "resources": display_path(RUACCENT_RESOURCES),
            "resources_exist": (RUACCENT_RESOURCES / "manifest.json").is_file(),
            "model_size": RUACCENT_MODEL_SIZE,
            "device": RUACCENT_DEVICE,
        },
        "probe": {
            "python": display_path(VENDOR_PYTHON),
            "python_exists": VENDOR_PYTHON.is_file(),
            "device": "cpu",
            "dtype": "bfloat16",
            "api_payload_defaults": PROBE_API_PAYLOAD,
            "normalize_text": False,
        },
        "audio": {
            "enabled": bool(with_audio),
            "cases": audio_case_ids if with_audio else [],
            "formats": list(FORMATS),
            "model_label": AUDIO_MODEL_LABEL,
            "params": AUDIO_PARAMS,
        },
    }


def format_stress_plan(plan: dict[str, Any]) -> str:
    lines = [
        f"Stress suite ({plan['dataset_id']}): {plan['cases_count']} cases from {plan['cases_source']}",
        f"  pools: {plan['pool_counts']}; homograph pairs: {len(plan['homograph_pairs'])}",
        f"  markup formats: {', '.join(plan['formats'])}; probe requests: {plan['probe_requests']}",
        f"Target: {plan['target']['mode']} run {plan['target']['run_id']} -> {plan['target']['suite_dir']}",
        "Models (text probe, CPU bfloat16):",
    ]
    for model in plan["models"]:
        adapter = f" + adapter {model['adapter']} (exists={model['adapter_exists']})" if model["adapter"] else ""
        marker = " [patched_instruct_mode]" if model.get("patched_instruct_mode") else ""
        lines.append(f"  {model['label']}: {model['path']} (exists={model['exists']}){adapter}{marker}")
    if plan.get("skipped_models_note"):
        lines.append(f"Note: {plan['skipped_models_note']}")
    ruaccent = plan["ruaccent"]
    lines.append(
        f"RUAccent: {ruaccent['python']} (exists={ruaccent['python_exists']}), "
        f"resources {ruaccent['resources']} (exists={ruaccent['resources_exist']})"
    )
    probe = plan["probe"]
    lines.append(
        f"Probe worker: {probe['python']} (exists={probe['python_exists']}), "
        f"device={probe['device']}, dtype={probe['dtype']}"
    )
    audio = plan["audio"]
    if audio["enabled"]:
        lines.append(
            f"Audio demo: {len(audio['cases'])} cases x {len(audio['formats'])} formats on {audio['model_label']} "
            f"(seed {audio['params']['seed']})"
        )
    else:
        lines.append("Audio demo: disabled (pass --with-audio to generate a minimal listening subset)")
    artifacts_line = "Artifacts: cases.jsonl, probe.jsonl, ruaccent.jsonl, settings.json"
    if audio["enabled"]:
        artifacts_line += ", audio/, generations.jsonl, listening.jsonl"
    lines.append(artifacts_line)
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
#  Run
# --------------------------------------------------------------------------- #

def _validate_audio_cases(expanded: list[dict[str, Any]], audio_case_ids: list[str]) -> None:
    known = {case["case_id"] for case in expanded}
    missing = [case_id for case_id in audio_case_ids if case_id not in known]
    if missing:
        raise StressError(f"audio cases not in dataset: {missing}")


def run_stress(
    *,
    cases_path: str | Path | None = None,
    runs_dir_override: str | Path | None = None,
    run_id: str | None = None,
    out_dir: str | Path | None = None,
    with_audio: bool = False,
    base_snapshot: str | Path | None = None,
    r32_adapter: str | Path | None = None,
    audio_cases: list[str] | None = None,
    probe_runner: Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]] | None = None,
    ruaccent_runner: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
    tts_runner: Callable[[list[dict[str, Any]], Path, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    _resolve_r32_adapter(r32_adapter)
    specs = default_model_specs(base_snapshot, r32_adapter)
    skipped = _skipped_model_fields(specs)
    probe_runner = probe_runner or default_probe_runner
    ruaccent_runner = ruaccent_runner or default_ruaccent_runner
    tts_runner = tts_runner or default_tts_runner

    runs_dir = _resolve_runs_dir(runs_dir_override)
    cases, cases_source = _load_cases(cases_path)
    try:
        cases = stress_v1.validate_cases(cases)
    except ValueError as exc:
        raise StressError(str(exc)) from exc
    expanded = stress_v1.expand_cases(cases)
    audio_case_ids = list(audio_cases if audio_cases is not None else AUDIO_DEMO_CASES)
    if with_audio:
        _validate_audio_cases(expanded, audio_case_ids)

    target = resolve_target(runs_dir=runs_dir, run_id=run_id, out_dir=out_dir)
    run_dir: Path = target["run_dir"]
    suite_dir: Path = target["suite_dir"]
    standalone = target["mode"] != "attach"
    created_run_dir = False
    run_meta: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": target["run_id"],
        "suite": SUITE_SLUG,
        "created_at": utc_now(),
        "tool": {"name": "mita.audit", "version": __version__},
        "status": "failed",
        "parameters": {
            "dataset_id": stress_v1.DATASET_ID,
            "cases_source": cases_source,
            "cases_count": len(cases),
            "formats": list(FORMATS),
            "with_audio": bool(with_audio),
            "models": [spec["label"] for spec in specs],
        },
        **skipped,
        "artifacts": {},
    }
    try:
        if standalone:
            if target["mode"] == "standalone_out":
                try:
                    run_dir.mkdir(parents=True, exist_ok=False)
                except FileExistsError as exc:
                    raise StressError(f"output directory already exists, refusing to overwrite: {run_dir}") from exc
            else:
                run_dir = artifacts.create_run_dir(runs_dir, target["run_id"])
            created_run_dir = True
        try:
            suite_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise StressError(f"suite directory already exists, refusing to overwrite: {suite_dir}") from exc

        artifacts.write_jsonl(suite_dir / "cases.jsonl", expanded)

        # 1) RUAccent candidate stressor
        ruaccent_requests = [{"id": case["case_id"], "text": case["text"]} for case in cases]
        ruaccent_diag = ruaccent_runner(ruaccent_requests)
        ruaccent_rows = build_ruaccent_rows(cases, ruaccent_diag.get("responses") or {}, ruaccent_diag)
        artifacts.write_jsonl(suite_dir / "ruaccent.jsonl", ruaccent_rows)
        ruaccent_summary = summarize_ruaccent(ruaccent_rows)

        # 2) Text-path probe
        probe_requests = build_probe_requests(expanded)
        probe_diag = probe_runner(probe_requests, specs)
        probe_rows = build_probe_rows(expanded, specs, probe_diag)
        artifacts.write_jsonl(suite_dir / "probe.jsonl", probe_rows)
        probe_summary = summarize_probe(probe_rows, specs)

        # 3) Optional minimal audio demo
        generation_rows: list[dict[str, Any]] = []
        audio_diag: dict[str, Any] | None = None
        if with_audio:
            audio_dir = suite_dir / "audio"
            audio_dir.mkdir(parents=True, exist_ok=False)
            audio_requests = build_audio_requests(expanded, audio_case_ids)
            audio_diag = tts_runner(audio_requests, audio_dir, AUDIO_PARAMS)
            generation_rows = build_generation_rows(expanded, audio_case_ids, audio_dir, audio_diag)
            artifacts.write_jsonl(suite_dir / "generations.jsonl", generation_rows)
            artifacts.write_jsonl(
                suite_dir / "listening.jsonl",
                make_stress_listening_template(generation_rows),
            )

        issues: list[str] = []
        if ruaccent_diag.get("error"):
            issues.append(f"ruaccent: {ruaccent_diag['error']}")
        if ruaccent_summary["not_run_or_error"]:
            issues.append(f"ruaccent: {ruaccent_summary['not_run_or_error']} case(s) not compared")
        if probe_diag.get("error"):
            issues.append(f"probe: {probe_diag['error']}")
        for label, per_format in probe_summary.items():
            for fmt, entry in per_format.items():
                counts = entry["status_counts"]
                if counts.get("ok", 0) != entry["total"]:
                    issues.append(f"probe {label}/{fmt}: {counts}")
        if with_audio:
            if audio_diag and audio_diag.get("error"):
                issues.append(f"audio: {audio_diag['error']}")
            audio_errors = sum(1 for row in generation_rows if row["status"] != "ok")
            if audio_errors:
                issues.append(f"audio: {audio_errors} generation(s) failed")
        status = "complete" if not issues else "partial"

        patched_labels = _patched_labels(specs)
        patched_join = " and ".join(patched_labels)
        patched_rows_note = (
            f"{patched_join[:1].upper()}{patched_join[1:]} probe rows are marked patched_instruct_mode=true "
            "('mita' is accepted only via the in-memory whitelist patch); do not use them for "
            "stock-base behavior or acoustic comparison. Decide later whether to add a stock-instruct mode."
        )
        model_provenance = [_model_provenance(spec, with_hashes=True) for spec in specs]
        settings = {
            "schema_version": SCHEMA_VERSION,
            "suite": SUITE_SLUG,
            "created_at": utc_now(),
            "dataset_id": stress_v1.DATASET_ID,
            "cases_source": cases_source,
            "cases_count": len(cases),
            "formats": list(FORMATS),
            "format_descriptions": FORMAT_DESCRIPTIONS,
            "annotation_policy": {
                "source": "manual_draft",
                "manually_verified": False,
                "note": (
                    "new stress marks are drafts; owner confirmation is pending. "
                    "RUAccent output never replaces expectations."
                ),
            },
            "models": model_provenance,
            **skipped,
            "probe": {
                "worker": "mita.audit.workers.omnivoice_probe",
                "python": display_path(VENDOR_PYTHON),
                "device": "cpu",
                "dtype": "bfloat16",
                "api_payload_defaults": PROBE_API_PAYLOAD,
                "normalize_text": False,
                "whitelist_patch": "patch_instruct('mita') applied in memory like mita/runtime",
                "instruct_policy": _instruct_policy(specs),
                "offline_env": OFFLINE_ENV,
                "diagnostics": {
                    "error": probe_diag.get("error"),
                    "returncode": probe_diag.get("returncode"),
                    "parse_errors": probe_diag.get("parse_errors", []),
                    "stderr_tail": probe_diag.get("stderr_tail", ""),
                },
                "summary": probe_summary,
            },
            "ruaccent": {
                "worker": "mita.audit.workers.ruaccent",
                "python": display_path(RUACCENT_PYTHON),
                "resources": display_path(RUACCENT_RESOURCES),
                "revision": RUACCENT_REVISION,
                "model_size": RUACCENT_MODEL_SIZE,
                "device": RUACCENT_DEVICE,
                "offline_env": OFFLINE_ENV,
                "diagnostics": {
                    "error": ruaccent_diag.get("error"),
                    "returncode": ruaccent_diag.get("returncode"),
                    "parse_errors": ruaccent_diag.get("parse_errors", []),
                    "stderr_tail": ruaccent_diag.get("stderr_tail", ""),
                },
                "summary": ruaccent_summary,
            },
            "audio": (
                {
                    "enabled": True,
                    "cases": audio_case_ids,
                    "formats": list(FORMATS),
                    "model_label": AUDIO_MODEL_LABEL,
                    "params": AUDIO_PARAMS,
                    "worker": "mita.audit.workers.omnivoice_tts",
                    "wav_subtype": "FLOAT",
                    "generations": len(generation_rows),
                    "ok": sum(1 for row in generation_rows if row["status"] == "ok"),
                    "diagnostics": {
                        "error": audio_diag.get("error") if audio_diag else None,
                        "returncode": audio_diag.get("returncode") if audio_diag else None,
                        "parse_errors": audio_diag.get("parse_errors", []) if audio_diag else [],
                        "stderr_tail": audio_diag.get("stderr_tail", "") if audio_diag else "",
                    },
                }
                if with_audio
                else {"enabled": False, "note": "run with --with-audio to render a minimal listening subset"}
            ),
            "manual_steps": [
                "Confirm manually_verified=false stress annotations (cases.jsonl) against normative Russian stress.",
                (
                    "Listen to stress/audio/*.wav, verify the target word stress in each format and fill "
                    "stress/listening.jsonl (manual step, not automated)."
                    if with_audio
                    else (
                        "Audio listening for formats A-E is a manual step; "
                        "rerun with --with-audio to render a demo subset."
                    )
                ),
                patched_rows_note,
            ],
            "versions": {"mita_audit": __version__, "python": sys.version.split()[0]},
        }
        artifacts.write_json(suite_dir / "settings.json", settings)

        run_meta["status"] = status
        run_meta["finished_at"] = utc_now()
        run_meta["models"] = model_provenance
        run_meta["artifacts"] = {
            "cases": f"{SUITE_DIR_NAME}/cases.jsonl",
            "probe": f"{SUITE_DIR_NAME}/probe.jsonl",
            "ruaccent": f"{SUITE_DIR_NAME}/ruaccent.jsonl",
            "settings": f"{SUITE_DIR_NAME}/settings.json",
            **(
                {
                    "generations": f"{SUITE_DIR_NAME}/generations.jsonl",
                    "listening": f"{SUITE_DIR_NAME}/listening.jsonl",
                    "audio_dir": f"{SUITE_DIR_NAME}/audio",
                }
                if with_audio
                else {}
            ),
        }
        run_meta["summary"] = {
            "probe_models": [spec["label"] for spec in specs],
            **skipped,
            "patched_instruct_mode_models": patched_labels,
            "probe_summary": probe_summary,
            "ruaccent_summary": ruaccent_summary,
            "audio_generated": sum(1 for row in generation_rows if row["status"] == "ok") if with_audio else 0,
            "issues": issues,
        }
        if standalone:
            artifacts.write_json(run_dir / "run.json", run_meta)
        return {
            "suite": SUITE_SLUG,
            "status": status,
            "run_id": target["run_id"],
            "run_dir": run_dir,
            "suite_dir": suite_dir,
            "cases_count": len(cases),
            "probe_summary": probe_summary,
            "ruaccent_summary": ruaccent_summary,
            "audio_generated": run_meta["summary"]["audio_generated"],
            "issues": issues,
            "standalone": standalone,
            "skipped_models": skipped["skipped_models"],
            "skipped_models_note": skipped["skipped_models_note"],
        }
    except Exception as exc:
        run_meta["status"] = "failed"
        run_meta["finished_at"] = utc_now()
        run_meta["error"] = f"{type(exc).__name__}: {exc}"
        if standalone and created_run_dir:
            try:
                artifacts.write_json(run_dir / "run.json", run_meta)
            except OSError:
                pass
        if isinstance(exc, (StressError, artifacts.ArtifactError)):
            raise
        raise StressError(f"stress suite failed: {exc}") from exc
