"""Audit configuration, default thresholds and TOML overrides."""

from __future__ import annotations

import copy
import math
import tomllib
from pathlib import Path
from typing import Any

DEFAULT_PROFILE = "core"
SUPPORTED_PROFILES = ("core",)

TECHNICAL_ALGO_VERSION = "technical-v2"
TEXT_ALGO_VERSION = "text-v1"
DUPLICATES_ALGO_VERSION = "duplicates-v1"

EXPECTED_MANIFEST_SHA256 = "0e5c7cfb5c9c0146ccd82f6fb71a1449b1a9e294a0242fe086aa74033250711b"

# id -> default, unit, kind, description. All thresholds are provisional until
# calibrated against listened samples (see docs/omnivoice-mita-v2-data-quality.md).
THRESHOLD_DEFS: dict[str, dict[str, Any]] = {
    "expected_sample_rate": {
        "default": 22050,
        "unit": "Hz",
        "kind": "invariant",
        "description": "Required WAV sample rate from the canonical dataset format.",
    },
    "expected_channels": {
        "default": 1,
        "unit": "channels",
        "kind": "invariant",
        "description": "Required WAV channel count.",
    },
    "expected_sample_bits": {
        "default": 16,
        "unit": "bits",
        "kind": "invariant",
        "description": "Required PCM sample width.",
    },
    "duration_tolerance_s": {
        "default": 0.05,
        "unit": "s",
        "kind": "invariant",
        "description": "Maximum allowed difference between manifest duration and decoded WAV duration.",
    },
    "checksum_mismatch_allowed": {
        "default": 0,
        "unit": "mismatches",
        "kind": "invariant",
        "description": "Allowed count of manifest/WAV SHA-256 mismatches (zero tolerance).",
    },
    "clipping_ratio": {
        "default": 0.001,
        "unit": "ratio",
        "kind": "absolute",
        "description": "Clipped-sample fraction above which clipping is suspected.",
    },
    "clipping_run_samples": {
        "default": 3,
        "unit": "samples",
        "kind": "absolute",
        "description": "Longest consecutive clipped run above which clipping is suspected.",
    },
    "silent_peak_dbfs": {
        "default": -60.0,
        "unit": "dBFS",
        "kind": "absolute",
        "description": "Peak level at or below which a clip is treated as silent / without voice.",
    },
    "low_peak_dbfs": {
        "default": -20.0,
        "unit": "dBFS",
        "kind": "absolute",
        "description": "Peak level below which a non-silent clip is flagged as very quiet.",
    },
    "low_rms_dbfs": {
        "default": -40.0,
        "unit": "dBFS",
        "kind": "absolute",
        "description": "Overall RMS below which a non-silent clip is flagged as very quiet.",
    },
    "dc_offset_abs": {
        "default": 0.01,
        "unit": "full_scale",
        "kind": "absolute",
        "description": "Absolute mean sample value above which DC offset is suspected.",
    },
    "lufs_low": {
        "default": -30.0,
        "unit": "LUFS",
        "kind": "absolute",
        "description": "Integrated loudness below which a clip is flagged as very quiet.",
    },
    "lufs_high": {
        "default": -10.0,
        "unit": "LUFS",
        "kind": "absolute",
        "description": "Integrated loudness above which a clip is flagged as very loud.",
    },
    "silence_frame_dbfs": {
        "default": -45.0,
        "unit": "dBFS",
        "kind": "absolute",
        "description": "Frame RMS at or below which a 20 ms frame counts as silence.",
    },
    "noise_floor_dbfs": {
        "default": -35.0,
        "unit": "dBFS",
        "kind": "absolute",
        "description": "Estimated noise floor (5th percentile frame RMS) above which a clip is flagged as noisy.",
    },
    "leading_silence_s": {
        "default": 1.5,
        "unit": "s",
        "kind": "absolute",
        "description": "Leading silence longer than this is flagged.",
    },
    "trailing_silence_s": {
        "default": 1.5,
        "unit": "s",
        "kind": "absolute",
        "description": "Trailing silence longer than this is flagged.",
    },
    "internal_silence_s": {
        "default": 1.5,
        "unit": "s",
        "kind": "absolute",
        "description": "Internal silent gap longer than this is flagged.",
    },
    "edge_loud_dbfs": {
        "default": -18.0,
        "unit": "dBFS",
        "kind": "absolute",
        "description": "RMS of the first/last 20 ms above which an abrupt clip edge (possible cut) is suspected.",
    },
    "impulse_delta": {
        "default": 0.35,
        "unit": "amplitude",
        "kind": "absolute",
        "description": "Single-sample absolute derivative above which an impulse/click is suspected.",
    },
    "impulse_ratio": {
        "default": 4.0,
        "unit": "ratio",
        "kind": "absolute",
        "description": "Impulse derivative relative to local RMS above which a click is suspected.",
    },
    "impulse_half_width_ms": {
        "default": 5.0,
        "unit": "ms",
        "kind": "absolute",
        "description": "Half-width of the reported flag interval around an impulse.",
    },
    "energy_jump_db": {
        "default": 25.0,
        "unit": "dB",
        "kind": "absolute",
        "description": "Adjacent 20 ms frame energy jump (both frames above silence) flagged as discontinuity.",
    },
    "spectral_peak_z": {
        "default": 6.0,
        "unit": "z",
        "kind": "absolute",
        "description": "Robust z-score of a spectral flux peak flagged as a spectral structure change.",
    },
    "spectral_flux_min": {
        "default": 0.15,
        "unit": "flux",
        "kind": "absolute",
        "description": "Minimum spectral flux for a spectral-change candidate flag.",
    },
    "spectral_half_width_ms": {
        "default": 40.0,
        "unit": "ms",
        "kind": "absolute",
        "description": "Half-width of the reported flag interval around a spectral anomaly.",
    },
    "hf_ratio_suspect": {
        "default": 0.45,
        "unit": "ratio",
        "kind": "absolute",
        "description": "Fraction of STFT energy above hf_cutoff_hz above which HF excess is flagged.",
    },
    "outlier_mad_k": {
        "default": 4.0,
        "unit": "robust_sigma",
        "kind": "statistical",
        "description": "Robust z-score threshold relative to the source x duration x utterance_type group.",
    },
    "outlier_min_group": {
        "default": 8,
        "unit": "clips",
        "kind": "statistical",
        "description": (
            "Minimum group size for statistical outlier evaluation; smaller groups fall back hierarchically."
        ),
    },
    "near_fingerprint_similarity": {
        "default": 0.97,
        "unit": "cosine",
        "kind": "absolute",
        "description": (
            "Shift-tolerant compact fingerprint cosine similarity required before near-duplicate confirmation."
        ),
    },
    "near_duration_ratio_max": {
        "default": 0.15,
        "unit": "ratio",
        "kind": "absolute",
        "description": "Maximum relative duration difference between near-duplicate candidates.",
    },
    "near_max_lag_s": {
        "default": 0.25,
        "unit": "s",
        "kind": "absolute",
        "description": "Maximum allowed shift when confirming near duplicates by correlation.",
    },
    "near_corr_confirm": {
        "default": 0.95,
        "unit": "correlation",
        "kind": "absolute",
        "description": "Normalized cross-correlation threshold confirming a near duplicate.",
    },
    "near_min_duration_s": {
        "default": 0.25,
        "unit": "s",
        "kind": "absolute",
        "description": (
            "Minimum clip duration for near-duplicate fingerprint/correlation matching; "
            "shorter clips are compared by exact duplicates only."
        ),
    },
    "near_min_overlap_fraction": {
        "default": 0.5,
        "unit": "ratio",
        "kind": "absolute",
        "description": (
            "Minimum overlap fraction of the shorter clip required for shifted correlation confirmation."
        ),
    },
    "repeated_word_adjacent": {
        "default": 2,
        "unit": "occurrences",
        "kind": "text",
        "description": "Minimum adjacent identical word count flagged as a possible text repetition.",
    },
    "text_long_chars": {
        "default": 400,
        "unit": "chars",
        "kind": "text",
        "description": "Text length above which an unusually long utterance is flagged.",
    },
}


def default_config() -> dict[str, Any]:
    return {
        "profile": DEFAULT_PROFILE,
        "runs_dir": "artifacts/runs/data_quality",
        "dataset": {"manifest": "artifacts/inputs/dataset/manifest.jsonl"},
        "checks": {"technical": True, "duplicates": True, "text": True},
        "thresholds": {key: definition["default"] for key, definition in THRESHOLD_DEFS.items()},
        "analysis": {
            "frame_ms": 20.0,
            "edge_window_ms": 20.0,
            "impulse_floor_delta": 0.05,
            "energy_jump_floor_db": 6.0,
            "energy_jump_min_level_dbfs": -60.0,
            "spectral_window_samples": 512,
            "spectral_hop_samples": 256,
            "spectral_peak_min_z": 2.0,
            "spectral_peak_min_flux": 0.02,
            "fingerprint_time_bins": 8,
            "fingerprint_freq_bins": 4,
            "hf_cutoff_hz": 6000.0,
            "lufs_enabled": True,
            "lufs_min_duration_s": 0.4,
            "ffmpeg_timeout_s": 15.0,
        },
        "review": {
            "seed": 20261226,
            "control_per_source": 20,
            "context_pad_s": 0.75,
            "short_original_s": 1.0,
            "long_duration_s": 15.0,
            "reviewer": "local",
            "max_comment_chars": 4000,
        },
    }


class ConfigError(ValueError):
    """Invalid configuration or TOML override."""


_INT_THRESHOLDS = frozenset({
    "expected_sample_rate",
    "expected_channels",
    "expected_sample_bits",
    "clipping_run_samples",
    "outlier_min_group",
    "repeated_word_adjacent",
})
_MIN_ONE_THRESHOLDS = frozenset({
    "expected_sample_rate",
    "expected_channels",
    "expected_sample_bits",
    "clipping_run_samples",
    "outlier_min_group",
    "repeated_word_adjacent",
})
_NONNEGATIVE_THRESHOLDS = frozenset(
    threshold_id for threshold_id, definition in THRESHOLD_DEFS.items() if definition["default"] >= 0
)

_ANALYSIS_RULES: dict[str, tuple[str, float | None, bool]] = {
    "frame_ms": ("float", 0.0, True),
    "edge_window_ms": ("float", 0.0, True),
    "impulse_floor_delta": ("float", 0.0, False),
    "energy_jump_floor_db": ("float", 0.0, False),
    "energy_jump_min_level_dbfs": ("float", None, False),
    "spectral_window_samples": ("int", 16.0, False),
    "spectral_hop_samples": ("int", 1.0, False),
    "spectral_peak_min_z": ("float", 0.0, False),
    "spectral_peak_min_flux": ("float", 0.0, False),
    "fingerprint_time_bins": ("int", 1.0, False),
    "fingerprint_freq_bins": ("int", 1.0, False),
    "hf_cutoff_hz": ("float", 0.0, True),
    "lufs_enabled": ("bool", None, False),
    "lufs_min_duration_s": ("float", 0.0, False),
    "ffmpeg_timeout_s": ("float", 0.0, True),
}


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{label} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise ConfigError(f"{label} must be a finite number")
    return number


def _validate_config(config: dict[str, Any]) -> None:
    profile = config.get("profile")
    if not isinstance(profile, str) or profile not in SUPPORTED_PROFILES:
        raise ConfigError(f"unsupported profile {profile!r}; supported: {', '.join(SUPPORTED_PROFILES)}")
    runs_dir = config.get("runs_dir")
    if not isinstance(runs_dir, str) or not runs_dir.strip():
        raise ConfigError("runs_dir must be a non-empty string")
    dataset = config.get("dataset")
    if not isinstance(dataset, dict) or not isinstance(dataset.get("manifest"), str) or not dataset["manifest"].strip():
        raise ConfigError("dataset.manifest must be a non-empty string")

    checks = config.get("checks")
    if not isinstance(checks, dict) or set(checks) != {"technical", "duplicates", "text"}:
        raise ConfigError("checks must contain technical, duplicates and text")
    for check_name, enabled in checks.items():
        if not isinstance(enabled, bool):
            raise ConfigError(f"checks.{check_name} must be a boolean")

    thresholds = config.get("thresholds")
    if not isinstance(thresholds, dict) or set(thresholds) != set(THRESHOLD_DEFS):
        raise ConfigError("thresholds must contain exactly the known threshold ids")
    for threshold_id, value in thresholds.items():
        number = _finite_number(value, f"thresholds.{threshold_id}")
        if threshold_id in _INT_THRESHOLDS and (isinstance(value, bool) or not isinstance(value, int)):
            raise ConfigError(f"threshold {threshold_id!r} must be an integer")
        if threshold_id in _MIN_ONE_THRESHOLDS and number < 1:
            raise ConfigError(f"threshold {threshold_id!r} must be >= 1")
        if threshold_id in _NONNEGATIVE_THRESHOLDS and number < 0:
            raise ConfigError(f"threshold {threshold_id!r} must be non-negative")
        if threshold_id == "near_min_overlap_fraction" and not (0.0 < number <= 1.0):
            raise ConfigError("threshold 'near_min_overlap_fraction' must be in (0, 1]")

    analysis = config.get("analysis")
    if not isinstance(analysis, dict) or set(analysis) != set(_ANALYSIS_RULES):
        raise ConfigError("analysis must contain exactly the known keys")
    for key, (kind, minimum, strict) in _ANALYSIS_RULES.items():
        value = analysis[key]
        label = f"analysis.{key}"
        if kind == "bool":
            if not isinstance(value, bool):
                raise ConfigError(f"{label} must be a boolean")
            continue
        if kind == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigError(f"{label} must be an integer")
            if minimum is not None and value < minimum:
                raise ConfigError(f"{label} must be >= {int(minimum)}")
            continue
        number = _finite_number(value, label)
        if minimum is not None:
            if strict and number <= minimum:
                raise ConfigError(f"{label} must be > {minimum:g}")
            if not strict and number < minimum:
                raise ConfigError(f"{label} must be >= {minimum:g}")

    review = config.get("review")
    if not isinstance(review, dict):
        raise ConfigError("review must be a table")
    expected_review = {
        "seed", "control_per_source", "context_pad_s", "short_original_s",
        "long_duration_s", "reviewer", "max_comment_chars",
    }
    if set(review) != expected_review:
        raise ConfigError("review must contain exactly the known keys")
    if isinstance(review["seed"], bool) or not isinstance(review["seed"], int):
        raise ConfigError("review.seed must be an integer")
    if (
        isinstance(review["control_per_source"], bool)
        or not isinstance(review["control_per_source"], int)
        or review["control_per_source"] < 0
    ):
        raise ConfigError("review.control_per_source must be an integer >= 0")
    if (
        isinstance(review["max_comment_chars"], bool)
        or not isinstance(review["max_comment_chars"], int)
        or review["max_comment_chars"] < 0
    ):
        raise ConfigError("review.max_comment_chars must be an integer >= 0")
    for key, minimum, strict in (
        ("context_pad_s", 0.0, False),
        ("short_original_s", 0.0, True),
        ("long_duration_s", 0.0, False),
    ):
        number = _finite_number(review[key], f"review.{key}")
        if strict and number <= minimum:
            raise ConfigError(f"review.{key} must be > {minimum:g}")
        if not strict and number < minimum:
            raise ConfigError(f"review.{key} must be >= {minimum:g}")
    reviewer = review["reviewer"]
    if not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer) > 128:
        raise ConfigError("review.reviewer must be a non-empty string (<=128 chars)")


def _merge_section(target: dict[str, Any], overrides: dict[str, Any], allowed: set[str], section: str) -> None:
    for key, value in overrides.items():
        if key not in allowed:
            raise ConfigError(f"unknown config key {section}.{key}")
        target[key] = value


def apply_overrides(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(overrides, dict):
        raise ConfigError("config override must be a mapping")
    allowed_top = {"profile", "runs_dir", "dataset", "checks", "thresholds", "analysis", "review"}
    for key, value in overrides.items():
        if key not in allowed_top:
            raise ConfigError(f"unknown config section {key!r}")
        if key in {"profile", "runs_dir"}:
            config[key] = value
        elif key == "dataset":
            if not isinstance(value, dict):
                raise ConfigError("dataset must be a table")
            _merge_section(config["dataset"], value, set(config["dataset"]), "dataset")
        elif key == "checks":
            if not isinstance(value, dict):
                raise ConfigError("checks must be a table")
            for check, enabled in value.items():
                if check not in config["checks"]:
                    raise ConfigError(f"unknown check {check!r}")
                if not isinstance(enabled, bool):
                    raise ConfigError(f"checks.{check} must be a boolean")
                config["checks"][check] = enabled
        elif key == "thresholds":
            if not isinstance(value, dict):
                raise ConfigError("thresholds must be a table")
            for threshold_id, threshold_value in value.items():
                if threshold_id not in THRESHOLD_DEFS:
                    raise ConfigError(f"unknown threshold {threshold_id!r}")
                if isinstance(threshold_value, bool) or not isinstance(threshold_value, (int, float)):
                    raise ConfigError(f"threshold {threshold_id!r} must be numeric")
                if threshold_id in {
                    "expected_sample_rate",
                    "expected_channels",
                    "expected_sample_bits",
                    "clipping_run_samples",
                    "outlier_min_group",
                    "repeated_word_adjacent",
                }:
                    if not isinstance(threshold_value, int):
                        raise ConfigError(f"threshold {threshold_id!r} must be an integer")
                if (
                    threshold_id in {"expected_sample_rate", "expected_channels", "expected_sample_bits"}
                    and threshold_value <= 0
                ):
                    raise ConfigError(f"threshold {threshold_id!r} must be positive")
                config["thresholds"][threshold_id] = threshold_value
        elif key == "analysis":
            if not isinstance(value, dict):
                raise ConfigError("analysis must be a table")
            _merge_section(config["analysis"], value, set(config["analysis"]), "analysis")
        elif key == "review":
            if not isinstance(value, dict):
                raise ConfigError("review must be a table")
            _merge_section(config["review"], value, set(config["review"]), "review")
    _validate_config(config)
    return config


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    config = default_config()
    if path is not None:
        config_path = Path(path)
        try:
            raw = config_path.read_bytes()
        except OSError as exc:
            raise ConfigError(f"cannot read config {config_path}: {exc}") from exc
        try:
            parsed = tomllib.loads(raw.decode("utf-8"))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
            raise ConfigError(f"invalid TOML config {config_path}: {exc}") from exc
        apply_overrides(config, parsed)
    if overrides:
        apply_overrides(config, overrides)
    _validate_config(config)
    return copy.deepcopy(config)


def threshold_metadata(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Threshold table stored in run.json with units and calibration status."""
    result: dict[str, dict[str, Any]] = {}
    for threshold_id, definition in THRESHOLD_DEFS.items():
        result[threshold_id] = {
            "value": config["thresholds"][threshold_id],
            "unit": definition["unit"],
            "kind": definition["kind"],
            "description": definition["description"],
            "calibration": "provisional",
        }
    return result
