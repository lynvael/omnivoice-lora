"""Audit pipeline: manifest -> measurements -> checks -> queue -> report artifacts."""

from __future__ import annotations

import copy
import math
import platform
from collections import Counter
from pathlib import Path
from typing import Any

from mita.audit import __version__
from mita.audit.artifacts import (
    RUN_FILES,
    ArtifactError,
    create_run_dir,
    ensure_empty_decisions,
    load_measurements_by_key,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
    write_review_csv,
    write_text,
)
from mita.audit.checks.duplicates import evaluate_duplicates
from mita.audit.checks.technical import (
    evaluate_technical,
    measure_audio,
    technical_compute_key,
)
from mita.audit.checks.text import analyze_text, attach_speech_rate, evaluate_text
from mita.audit.config import (
    TEXT_ALGO_VERSION,
    load_config,
    threshold_metadata,
)
from mita.audit.inventory import (
    InventoryError,
    display_path,
    ffmpeg_info,
    ffprobe_info,
    load_manifest,
    resolve_audio_path,
    resolve_repo_path,
)
from mita.audit.review.queue import build_review_queue
from mita.audit.schema import (
    SCHEMA_VERSION,
    append_flag,
    make_check,
    make_error,
    sha256_file,
    sha256_text,
    utc_compact,
    utc_now,
    validate_safe_id,
)

CORE_CHECKS = ("technical", "duplicates", "text")
RUN_SUFFIX = "core"
LUFS_FAILURE_STATUSES = frozenset({"ffmpeg_unavailable", "error", "timeout", "non_finite"})


class ScanError(Exception):
    """Fatal scan/plan error."""


def prepare_config(
    *,
    config_path: str | Path | None = None,
    manifest_override: str | Path | None = None,
    runs_dir_override: str | Path | None = None,
    profile: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        config = load_config(config_path, overrides)
    except ValueError as exc:
        raise ScanError(str(exc)) from exc
    if profile is not None:
        config["profile"] = profile
    if config["profile"] not in ("core",):
        raise ScanError(f"unsupported profile {config['profile']!r}; only 'core' is available in V1.0")
    manifest_value = manifest_override if manifest_override is not None else config["dataset"]["manifest"]
    manifest_path = resolve_repo_path(manifest_value)
    runs_dir = resolve_repo_path(config["runs_dir"] if runs_dir_override is None else runs_dir_override)
    config["dataset"]["manifest"] = display_path(manifest_path)
    config["runs_dir"] = display_path(runs_dir)
    return config


def _next_available_run_id(runs_dir: Path, suffix: str) -> str:
    base = f"{utc_compact()}-{suffix}"
    candidate = base
    counter = 2
    while (runs_dir / candidate).exists():
        candidate = f"{base}-{counter}"
        counter += 1
    return candidate


def _create_run_dir(runs_dir: Path, run_id: str | None, suffix: str) -> tuple[Path, str]:
    if run_id is not None:
        validate_safe_id(run_id, "run_id")
        try:
            run_dir = create_run_dir(runs_dir, run_id)
        except (ArtifactError, ValueError) as exc:
            raise ScanError(str(exc)) from exc
        return run_dir, run_id
    for _ in range(100):
        candidate = _next_available_run_id(runs_dir, suffix)
        try:
            run_dir = create_run_dir(runs_dir, candidate)
            return run_dir, candidate
        except ArtifactError:
            continue
    raise ScanError("cannot allocate a new run directory")


def load_reuse_data(runs_dir: Path, reuse_run_id: str) -> dict[str, Any]:
    try:
        validate_safe_id(reuse_run_id, "reuse run_id")
    except ValueError as exc:
        raise ScanError(str(exc)) from exc
    reuse_dir = runs_dir / reuse_run_id
    if not reuse_dir.is_dir():
        raise ScanError(f"reuse run not found: {reuse_dir}")
    measurements_path = reuse_dir / RUN_FILES["measurements_technical"]
    clips_path = reuse_dir / RUN_FILES["clips"]
    try:
        technical = load_measurements_by_key(measurements_path)
        text: dict[tuple[str, str], dict[str, Any]] = {}
        if clips_path.is_file():
            for clip in read_jsonl(clips_path):
                metrics = ((clip.get("checks") or {}).get("text") or {}).get("metrics")
                text_sha = clip.get("text_sha256")
                if (
                    isinstance(metrics, dict)
                    and metrics.get("algo_version") == TEXT_ALGO_VERSION
                    and isinstance(text_sha, str)
                ):
                    text[(text_sha, TEXT_ALGO_VERSION)] = copy.deepcopy(metrics)
        meta: dict[str, Any] = {}
        meta_path = reuse_dir / RUN_FILES["run"]
        if meta_path.is_file():
            loaded = read_json(meta_path)
            if isinstance(loaded, dict):
                meta = loaded
    except ArtifactError as exc:
        raise ScanError(f"invalid reuse run {reuse_run_id}: {exc}") from exc
    return {
        "source_run_id": reuse_run_id,
        "source_run_dir": reuse_dir,
        "source_manifest_sha256": ((meta.get("inputs") or {}).get("manifest_sha256") if meta else None),
        "technical": technical,
        "text": text,
    }


def _manifest_row_to_clip(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "clip_id": row["clip_id"],
        "phrase_id": row["phrase_id"],
        "take": row["take"],
        "source": row["source"],
        "split": row["split"],
        "pool": row["pool"],
        "audio": row["audio"],
        "manifest_line": row["manifest_line"],
        "wav_sha256": None,
        "manifest_wav_sha256": row["manifest_wav_sha256"],
        "text": row["text"],
        "text_sha256": row["text_sha256"],
        "duration_manifest_s": row["duration_manifest_s"],
        "duration_actual_s": None,
        "checks": {},
        "flags": [],
        "errors": copy.deepcopy(row["errors"]),
    }


def _clip_duration_for_analysis(clip: dict[str, Any]) -> float | None:
    actual = clip.get("duration_actual_s")
    if isinstance(actual, (int, float)) and not isinstance(actual, bool) and actual > 0:
        return float(actual)
    manifest = clip.get("duration_manifest_s")
    if isinstance(manifest, (int, float)) and not isinstance(manifest, bool) and manifest > 0:
        return float(manifest)
    return None


# --------------------------------------------------------------------------- #
#  Statistical group outliers
# --------------------------------------------------------------------------- #

def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = fraction * (len(sorted_values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def _median(values: list[float]) -> float:
    return _percentile(sorted(values), 0.5)


def _duration_bucket(duration: float | None) -> str:
    if duration is None:
        return "unknown"
    if duration < 1.0:
        return "short"
    if duration < 3.0:
        return "medium"
    return "long"


def _group_statistics(values: list[float], mad_k: float) -> dict[str, Any] | None:
    if not values:
        return None
    ordered = sorted(values)
    median = _median(ordered)
    absolute_deviations = sorted(abs(value - median) for value in ordered)
    mad = _median(absolute_deviations)
    q25 = _percentile(ordered, 0.25)
    q75 = _percentile(ordered, 0.75)
    iqr = q75 - q25
    if mad > 0:
        scale = 1.4826 * mad
        method = "mad"
    elif iqr > 0:
        scale = iqr / 1.349
        method = "iqr"
    else:
        mean_abs_dev = sum(absolute_deviations) / len(absolute_deviations)
        if mean_abs_dev <= 1e-12:
            return None
        scale = mean_abs_dev
        method = "mean_abs_dev"
    return {
        "median": median,
        "mad": mad,
        "iqr": iqr,
        "scale": scale,
        "method": method,
        "size": len(ordered),
        "threshold": mad_k * scale,
    }


def _collect_outlier_values(
    clips: list[dict[str, Any]],
    measurements_by_clip: dict[str, dict[str, Any]],
    text_metrics_by_clip: dict[str, dict[str, Any] | None],
) -> dict[str, dict[str, tuple[dict[str, Any], float]]]:
    result: dict[str, dict[str, tuple[dict[str, Any], float]]] = {
        "speech_rate_cps": {},
        "lufs_integrated": {},
        "rms_dbfs": {},
    }
    for clip in clips:
        clip_id = clip["clip_id"]
        checks = clip.get("checks") or {}
        flags = clip.get("flags") or []
        technical_status = (checks.get("technical") or {}).get("status")
        text_status = (checks.get("text") or {}).get("status")
        is_silent = any(flag.get("code") == "silent_clip" for flag in flags)
        text_metrics = text_metrics_by_clip.get(clip_id)
        if isinstance(text_metrics, dict) and text_status in ("ok", "suspect"):
            rate = text_metrics.get("speech_rate_cps")
            if isinstance(rate, (int, float)) and not isinstance(rate, bool) and math.isfinite(float(rate)):
                result["speech_rate_cps"][clip_id] = (clip, float(rate))
        raw = (measurements_by_clip.get(clip_id) or {}).get("metrics")
        if isinstance(raw, dict) and technical_status in ("ok", "suspect") and not is_silent:
            lufs = raw.get("lufs_integrated")
            if isinstance(lufs, (int, float)) and not isinstance(lufs, bool) and math.isfinite(float(lufs)):
                result["lufs_integrated"][clip_id] = (clip, float(lufs))
            rms = raw.get("rms_dbfs")
            if isinstance(rms, (int, float)) and not isinstance(rms, bool) and math.isfinite(float(rms)):
                result["rms_dbfs"][clip_id] = (clip, float(rms))
    return result


def _group_key(clip: dict[str, Any], text_metrics: dict[str, Any] | None, level: str) -> tuple[Any, ...]:
    source = clip.get("source") if isinstance(clip.get("source"), str) else "unknown"
    duration = _clip_duration_for_analysis(clip)
    bucket = _duration_bucket(duration)
    utype = str(text_metrics.get("utterance_type")) if isinstance(text_metrics, dict) else "unknown"
    if level == "primary":
        return (source, bucket, utype)
    if level == "source_duration":
        return (source, bucket)
    if level == "source":
        return (source,)
    return ()


OUTLIER_LEVELS = ("primary", "source_duration", "source", "all")

OUTLIER_METRICS = (
    {
        "name": "speech_rate_cps",
        "flag_check": "text",
        "code": "speech_rate_outlier",
        "severity": "medium",
        "unit": "chars/s",
        "candidate_defect": "H",
        "description": "speech rate (non-space chars per second)",
    },
    {
        "name": "lufs_integrated",
        "flag_check": "technical",
        "code": "loudness_group_outlier",
        "severity": "low",
        "unit": "LUFS",
        "candidate_defect": None,
        "description": "integrated loudness relative to the group",
    },
    {
        "name": "rms_dbfs",
        "flag_check": "technical",
        "code": "rms_group_outlier",
        "severity": "low",
        "unit": "dBFS",
        "candidate_defect": None,
        "description": "RMS level relative to the group",
    },
)


def apply_group_outliers(
    clips: list[dict[str, Any]],
    measurements_by_clip: dict[str, dict[str, Any]],
    text_metrics_by_clip: dict[str, dict[str, Any] | None],
    thresholds: dict[str, float],
) -> None:
    mad_k = float(thresholds["outlier_mad_k"])
    min_group = int(thresholds["outlier_min_group"])
    values_by_metric = _collect_outlier_values(clips, measurements_by_clip, text_metrics_by_clip)
    text_by_clip = {clip["clip_id"]: text_metrics_by_clip.get(clip["clip_id"]) for clip in clips}

    for metric_def in OUTLIER_METRICS:
        items = values_by_metric[metric_def["name"]]
        if len(items) < min_group:
            continue
        group_values: dict[tuple[str, tuple[Any, ...]], list[float]] = {}
        for clip_id, (clip, value) in items.items():
            for level in OUTLIER_LEVELS:
                key = (level, _group_key(clip, text_by_clip.get(clip_id), level))
                group_values.setdefault(key, []).append(value)
        stats_cache: dict[tuple[str, tuple[Any, ...]], dict[str, Any] | None] = {}
        for key, values in group_values.items():
            if len(values) >= min_group:
                stats_cache[key] = _group_statistics(values, mad_k)
            else:
                stats_cache[key] = None
        for clip_id in sorted(items):
            clip, value = items[clip_id]
            chosen_key = None
            chosen_stats = None
            for level in OUTLIER_LEVELS:
                key = (level, _group_key(clip, text_by_clip.get(clip_id), level))
                stats = stats_cache.get(key)
                if stats is not None and stats["size"] >= min_group:
                    chosen_key = key
                    chosen_stats = stats
                    break
            if chosen_key is None or chosen_stats is None:
                continue
            deviation = abs(value - chosen_stats["median"])
            if deviation <= chosen_stats["threshold"]:
                continue
            sigma = deviation / chosen_stats["scale"]
            duration = _clip_duration_for_analysis(clip) or 0.0
            append_flag(clip, {
                "flag_id": None,
                "clip_id": None,
                "check": metric_def["flag_check"],
                "code": metric_def["code"],
                "severity": metric_def["severity"],
                "start_s": 0.0,
                "end_s": round(float(duration), 6),
                "metric": f"{metric_def['name']}_robust_z",
                "value": round(sigma, 4),
                "unit": "robust_sigma",
                "threshold_id": "outlier_mad_k",
                "threshold_value": round(mad_k, 6),
                "reason": (
                    f"{metric_def['description']} {value:.3f} {metric_def['unit']} is {sigma:.1f} robust sigma "
                    f"from group median {chosen_stats['median']:.3f} "
                    f"(group {chosen_key[0]}={list(chosen_key[1])}, n={chosen_stats['size']}, "
                    f"method={chosen_stats['method']})"
                ),
                "candidate_defect": metric_def["candidate_defect"],
                "details": {
                    "metric_value": round(value, 6),
                    "median": round(chosen_stats["median"], 6),
                    "mad": round(chosen_stats["mad"], 6),
                    "iqr": round(chosen_stats["iqr"], 6),
                    "scale": round(chosen_stats["scale"], 6),
                    "method": chosen_stats["method"],
                    "group_level": chosen_key[0],
                    "group_key": list(chosen_key[1]),
                    "group_size": chosen_stats["size"],
                    "deviation_sigma": round(sigma, 4),
                },
            })


def refresh_check_statuses(clips: list[dict[str, Any]]) -> None:
    for clip in clips:
        flags_by_check: dict[str, list[dict[str, Any]]] = {}
        for flag in clip.get("flags", []):
            flags_by_check.setdefault(flag["check"], []).append(flag)
        for check_name, check in (clip.get("checks") or {}).items():
            check_flags = flags_by_check.get(check_name, [])
            if not check_flags:
                continue
            if check.get("status") == "error":
                continue
            if check.get("status") not in ("suspect",):
                check["status"] = "suspect"
            if not check.get("reason"):
                check["reason"] = "; ".join(sorted({flag["code"] for flag in check_flags}))


# --------------------------------------------------------------------------- #
#  Dry-run plan
# --------------------------------------------------------------------------- #

def build_plan(
    *,
    config_path: str | Path | None = None,
    manifest_override: str | Path | None = None,
    runs_dir_override: str | Path | None = None,
    profile: str | None = None,
    run_id: str | None = None,
    reuse_run_id: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = prepare_config(
        config_path=config_path,
        manifest_override=manifest_override,
        runs_dir_override=runs_dir_override,
        profile=profile,
        overrides=overrides,
    )
    manifest_path = resolve_repo_path(config["dataset"]["manifest"])
    runs_dir = resolve_repo_path(config["runs_dir"])
    try:
        manifest = load_manifest(manifest_path)
    except InventoryError as exc:
        raise ScanError(str(exc)) from exc
    if run_id is not None:
        try:
            validate_safe_id(run_id, "run_id")
        except ValueError as exc:
            raise ScanError(str(exc)) from exc
        if (runs_dir / run_id).exists():
            raise ScanError(f"run already exists, refusing to overwrite: {runs_dir / run_id}")
        target_run_id = run_id
    else:
        target_run_id = _next_available_run_id(runs_dir, RUN_SUFFIX)
    reuse_info: dict[str, Any] | None = None
    if reuse_run_id is not None:
        try:
            validate_safe_id(reuse_run_id, "reuse run_id")
        except ValueError as exc:
            raise ScanError(str(exc)) from exc
        reuse_dir = runs_dir / reuse_run_id
        if not reuse_dir.is_dir():
            raise ScanError(f"reuse run not found: {reuse_dir}")
        reuse_info = {
            "run_id": reuse_run_id,
            "run_dir": display_path(reuse_dir),
        }
    requested = [check for check in CORE_CHECKS if config["checks"].get(check, True)]
    return {
        "profile": config["profile"],
        "manifest": display_path(manifest_path),
        "manifest_sha256": manifest["sha256"],
        "manifest_rows": len(manifest["rows"]),
        "integrity_errors": manifest["integrity_errors"],
        "runs_dir": display_path(runs_dir),
        "target_run_id": target_run_id,
        "target_run_dir": display_path(runs_dir / target_run_id),
        "checks_requested": requested,
        "checks_disabled": [check for check in CORE_CHECKS if check not in requested],
        "thresholds": threshold_metadata(config),
        "config": config,
        "reuse": reuse_info,
        "rewrite_risk": False,
    }


# --------------------------------------------------------------------------- #
#  Scan
# --------------------------------------------------------------------------- #

def run_scan(
    *,
    config_path: str | Path | None = None,
    manifest_override: str | Path | None = None,
    runs_dir_override: str | Path | None = None,
    profile: str | None = None,
    run_id: str | None = None,
    reuse_run_id: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = prepare_config(
        config_path=config_path,
        manifest_override=manifest_override,
        runs_dir_override=runs_dir_override,
        profile=profile,
        overrides=overrides,
    )
    manifest_path = resolve_repo_path(config["dataset"]["manifest"])
    runs_dir = resolve_repo_path(config["runs_dir"])
    try:
        manifest = load_manifest(manifest_path)
    except InventoryError as exc:
        raise ScanError(str(exc)) from exc
    dataset_dir = manifest["dataset_dir"]
    reuse = load_reuse_data(runs_dir, reuse_run_id) if reuse_run_id is not None else None
    reuse_technical = reuse["technical"] if reuse else {}
    reuse_text = reuse["text"] if reuse else {}

    run_dir, actual_run_id = _create_run_dir(runs_dir, run_id, RUN_SUFFIX)
    created_at = utc_now()
    run_meta: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": actual_run_id,
        "created_at": created_at,
        "tool": {"name": "mita.audit", "version": __version__},
        "status": "failed",
        "profile": config["profile"],
        "inputs": {
            "manifest": display_path(manifest_path),
            "manifest_sha256": manifest["sha256"],
            "manifest_expected_sha256": manifest["expected_sha256"],
            "manifest_sha256_matches_expected": manifest["sha256"] == manifest["expected_sha256"],
            "dataset_dir": display_path(dataset_dir),
            "audio_dir": display_path(dataset_dir / "audio"),
            "rows": len(manifest["rows"]),
            "manifest_lines": manifest["line_count"],
            "integrity_errors": manifest["integrity_errors"],
        },
        "config": config,
        "thresholds": threshold_metadata(config),
        "seed": config["review"]["seed"],
        "versions": {},
        "checks": {},
        "artifacts": {},
        "provenance": {},
        "counts": {},
    }
    try:
        return _execute_scan(
            run_dir=run_dir,
            run_meta=run_meta,
            manifest=manifest,
            config=config,
            reuse=reuse,
            reuse_technical=reuse_technical,
            reuse_text=reuse_text,
        )
    except Exception as exc:
        run_meta["status"] = "failed"
        run_meta["error"] = f"{type(exc).__name__}: {exc}"
        try:
            write_json(run_dir / RUN_FILES["run"], run_meta)
        except OSError:
            pass
        if isinstance(exc, ScanError):
            raise
        raise ScanError(f"audit scan failed: {exc}") from exc


def _execute_scan(
    *,
    run_dir: Path,
    run_meta: dict[str, Any],
    manifest: dict[str, Any],
    config: dict[str, Any],
    reuse: dict[str, Any] | None,
    reuse_technical: dict[str, dict[str, Any]],
    reuse_text: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    dataset_dir: Path = manifest["dataset_dir"]
    thresholds: dict[str, float] = config["thresholds"]
    checks_enabled = {name: bool(config["checks"].get(name, True)) for name in CORE_CHECKS}
    clips: list[dict[str, Any]] = [_manifest_row_to_clip(row) for row in manifest["rows"]]
    measurements_by_clip: dict[str, dict[str, Any]] = {}
    measurements_list: list[dict[str, Any]] = []
    text_metrics_by_clip: dict[str, dict[str, Any] | None] = {}
    audio_paths: dict[str, Path | None] = {}

    technical_reused = 0
    technical_computed = 0
    text_reused = 0
    text_computed = 0
    lufs_failure_counts: Counter[str] = Counter()

    for clip in clips:
        clip_id = clip["clip_id"]
        audio_path = resolve_audio_path(dataset_dir, clip.get("audio"))
        audio_paths[clip_id] = audio_path
        actual_sha: str | None = None
        if audio_path is None:
            if clip.get("audio") is not None:
                clip["errors"].append(
                    make_error("invalid_audio_path", "manifest audio path is empty or escapes dataset dir", "inventory")
                )
        elif audio_path.is_file():
            try:
                actual_sha = sha256_file(audio_path)
            except OSError as exc:
                clip["errors"].append(
                    make_error("audio_hash_error", f"cannot hash audio file: {exc}", "inventory")
                )
        clip["wav_sha256"] = actual_sha

        if checks_enabled["technical"]:
            compute_key = technical_compute_key(actual_sha, config)
            reused_measurement = reuse_technical.get(compute_key) if compute_key else None
            if reused_measurement is not None:
                measurement = copy.deepcopy(reused_measurement)
                measurement["clip_id"] = clip_id
                measurement["audio_sha256"] = actual_sha
                measurement["compute_key"] = compute_key
                technical_reused += 1
            else:
                measurement = measure_audio(clip_id, audio_path, actual_sha, config)
                technical_computed += 1
            measurements_by_clip[clip_id] = measurement
            measurements_list.append(measurement)
            read = measurement.get("read") or {}
            status = read.get("status")
            if status in ("ok", "unsupported_format", "empty"):
                clip["duration_actual_s"] = read.get("duration_s")
            lufs_status = (measurement.get("metrics") or {}).get("lufs_status")
            if isinstance(lufs_status, str) and lufs_status in LUFS_FAILURE_STATUSES:
                lufs_failure_counts[lufs_status] += 1
            tech_check, tech_flags, tech_errors = evaluate_technical(clip, measurement, thresholds)
            clip["errors"].extend(tech_errors)
            clip["checks"]["technical"] = tech_check
            for flag in tech_flags:
                append_flag(clip, flag)
        else:
            clip["checks"]["technical"] = make_check("not_run", "disabled_by_config", {})

        text = clip.get("text")
        text_metrics: dict[str, Any] | None = None
        if checks_enabled["text"]:
            if isinstance(text, str) and text.strip():
                text_sha = clip.get("text_sha256")
                cached = reuse_text.get((text_sha, TEXT_ALGO_VERSION)) if isinstance(text_sha, str) else None
                if cached is not None:
                    text_metrics = copy.deepcopy(cached)
                    text_reused += 1
                else:
                    text_metrics = analyze_text(text)
                    text_computed += 1
                attach_speech_rate(text_metrics, _clip_duration_for_analysis(clip))
            else:
                text_metrics = None
                text_computed += 1
            text_metrics_by_clip[clip_id] = text_metrics
            duration_for_text = _clip_duration_for_analysis(clip)
            text_check, text_flags, text_errors = evaluate_text(clip, text_metrics, thresholds, duration_for_text)
            clip["errors"].extend(text_errors)
            clip["checks"]["text"] = text_check
            for flag in text_flags:
                append_flag(clip, flag)
        else:
            clip["checks"]["text"] = make_check("not_run", "disabled_by_config", {})
            text_metrics_by_clip[clip_id] = None

    signature_lines: list[str] = []
    clips_with_hash = 0
    for clip in sorted(clips, key=lambda item: item["clip_id"]):
        actual_sha = clip.get("wav_sha256")
        if isinstance(actual_sha, str) and actual_sha:
            clips_with_hash += 1
            signature_lines.append(f"{clip['clip_id']}:{actual_sha}")
        else:
            signature_lines.append(f"{clip['clip_id']}:missing")
    run_meta["inputs"]["actual_wav_hash_signature"] = {
        "aggregated_sha256": sha256_text("\n".join(signature_lines)),
        "clips_with_hash": clips_with_hash,
        "clips_missing": len(clips) - clips_with_hash,
        "algorithm": "sha256 of sorted 'clip_id:actual_sha256' lines ('missing' when unreadable)",
    }

    if checks_enabled["duplicates"]:
        evaluate_duplicates(clips, measurements_by_clip, audio_paths, thresholds, config)
    else:
        for clip in clips:
            clip["checks"]["duplicates"] = make_check("not_run", "disabled_by_config", {})

    apply_group_outliers(clips, measurements_by_clip, text_metrics_by_clip, thresholds)
    refresh_check_statuses(clips)

    queue_rows = build_review_queue(clips, config)

    skipped: list[dict[str, Any]] = []
    for check in CORE_CHECKS:
        if not checks_enabled[check]:
            skipped.append({"check": check, "component": "check", "reason": "disabled_by_config"})
    if checks_enabled["technical"]:
        for lufs_status, count in sorted(lufs_failure_counts.items()):
            if lufs_status == "ffmpeg_unavailable":
                reason = f"ffmpeg/ebur128 unavailable for {count} clip(s)"
            else:
                reason = f"lufs_status={lufs_status} for {count} clip(s)"
            skipped.append({
                "check": "technical",
                "component": "lufs_ebur128",
                "reason": reason,
                "status": lufs_status,
                "clips": count,
            })
    has_lufs_failures = bool(lufs_failure_counts)
    requested = list(CORE_CHECKS)
    executed = [check for check in CORE_CHECKS if checks_enabled[check]]
    status = "partial" if (manifest["integrity_errors"] or skipped) else "complete"

    counts_by_source: dict[str, int] = {}
    counts_by_split: dict[str, int] = {}
    counts_by_pool: dict[str, int] = {}
    for clip in clips:
        source = str(clip.get("source"))
        split = str(clip.get("split"))
        pool = str(clip.get("pool"))
        counts_by_source[source] = counts_by_source.get(source, 0) + 1
        counts_by_split[split] = counts_by_split.get(split, 0) + 1
        counts_by_pool[pool] = counts_by_pool.get(pool, 0) + 1
    flag_count = sum(len(clip.get("flags", [])) for clip in clips)
    clips_with_flags = sum(1 for clip in clips if clip.get("flags"))
    clips_with_errors = sum(1 for clip in clips if clip.get("errors"))

    run_meta["versions"] = {
        "python": platform.python_version(),
        "numpy": _numpy_version(),
        "ffmpeg": (ffmpeg_info().get("version") or None),
        "ffprobe": (ffprobe_info().get("version") or None),
        "platform": platform.platform(),
    }
    run_meta["checks"] = {
        "requested": requested,
        "available": {"technical": True, "duplicates": True, "text": True},
        "executed": executed,
        "disabled": [check for check in CORE_CHECKS if not checks_enabled[check]],
        "skipped": skipped,
        "details": {
            "technical": {
                "status": "ok" if checks_enabled["technical"] and not has_lufs_failures else (
                    "skipped" if not checks_enabled["technical"] else "partial"
                ),
                "reason": (
                    None
                    if checks_enabled["technical"] and not has_lufs_failures
                    else (
                        "disabled_by_config"
                        if not checks_enabled["technical"]
                        else "lufs failures: "
                        + ", ".join(f"{status}={count}" for status, count in sorted(lufs_failure_counts.items()))
                    )
                ),
                "lufs_status_counts": dict(sorted(lufs_failure_counts.items())),
            },
            "duplicates": {
                "status": "ok" if checks_enabled["duplicates"] else "skipped",
                "reason": None if checks_enabled["duplicates"] else "disabled_by_config",
            },
            "text": {
                "status": "ok" if checks_enabled["text"] else "skipped",
                "reason": None if checks_enabled["text"] else "disabled_by_config",
            },
        },
    }
    run_meta["provenance"] = {
        "tool": "mita.audit",
        "tool_version": __version__,
        "reused_from": reuse["source_run_id"] if reuse else None,
        "reused_source_manifest_sha256": reuse["source_manifest_sha256"] if reuse else None,
        "reuse": {
            "technical_reused": technical_reused,
            "technical_computed": technical_computed,
            "text_reused": text_reused,
            "text_computed": text_computed,
            "policy": (
                "technical measurements keyed by audio_sha256 + algorithm version + compute parameters; "
                "text metrics keyed by text_sha256 + text algorithm version; thresholds are applied "
                "after reuse and never invalidate raw measurements"
            ),
        },
    }
    run_meta["counts"] = {
        "clips": len(clips),
        "by_source": dict(sorted(counts_by_source.items())),
        "by_split": dict(sorted(counts_by_split.items())),
        "by_pool": dict(sorted(counts_by_pool.items())),
        "flags": flag_count,
        "clips_with_flags": clips_with_flags,
        "clips_with_errors": clips_with_errors,
        "review_rows": len(queue_rows),
        "by_queue": {
            str(queue_id): sum(1 for row in queue_rows if row["queue"] == queue_id)
            for queue_id in sorted({row["queue"] for row in queue_rows})
        },
    }
    run_meta["artifacts"] = {
        "run": RUN_FILES["run"],
        "clips": RUN_FILES["clips"],
        "measurements_technical": RUN_FILES["measurements_technical"],
        "review": RUN_FILES["review"],
        "decisions": RUN_FILES["decisions"],
        "report": RUN_FILES["report"],
    }
    run_meta["status"] = status

    write_jsonl(run_dir / RUN_FILES["measurements_technical"], measurements_list)
    write_jsonl(run_dir / RUN_FILES["clips"], clips)
    write_review_csv(run_dir / RUN_FILES["review"], queue_rows)
    ensure_empty_decisions(run_dir / RUN_FILES["decisions"])

    from mita.audit.report import build_report  # local import keeps module graph simple

    report_text = build_report(
        clips=clips,
        run_meta=run_meta,
        config=config,
        review_rows=queue_rows,
        decisions=[],
        measurements=measurements_list,
    )
    write_text(run_dir / RUN_FILES["report"], report_text)
    write_json(run_dir / RUN_FILES["run"], run_meta)

    return {
        "run_id": run_meta["run_id"],
        "run_dir": run_dir,
        "status": status,
        "counts": run_meta["counts"],
        "provenance": run_meta["provenance"],
        "integrity_errors": manifest["integrity_errors"],
    }


def _numpy_version() -> str | None:
    try:
        import numpy  # noqa: PLC0415

        return numpy.__version__
    except Exception:  # noqa: BLE001
        return None
