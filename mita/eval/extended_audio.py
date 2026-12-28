"""Extended flat audio metrics for eval v2.

Public contract (Morney)::

    metrics = AudioMetrics(f0=..., speaker_dir=..., nisqa_dir=...)
    flat, flags, errors, embedding = metrics.measure(path)
    meta = metrics.metadata()

``flat`` always contains every key from ``METRIC_KEYS`` with a finite ``float``
or ``None``. Unavailable backends, runtime failures and not-applicable inputs
are distinguished by ``errors`` strings prefixed with ``unavailable:``,
``error:`` and ``not_applicable:`` respectively. Technical measurements and
candidate flags come from ``mita.audit.checks.technical``.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from mita.audit import config as audit_config
from mita.audit.checks import technical
from mita.audit.schema import sha256_file, to_jsonable
from mita.eval import extended_common as common
from mita.eval import extended_f0, extended_mos, extended_speaker

EXTENDED_ALGO_VERSION = "extended-audio-v1"
PAUSE_MIN_DURATION_S = 0.1

_TECHNICAL_FLAT_KEYS = (
    "duration_s",
    "sample_rate",
    "channels",
    "sample_width_bytes",
    "peak_dbfs",
    "peak_abs",
    "rms_dbfs",
    "dc_offset",
    "clipped_samples",
    "clipped_ratio",
    "longest_clip_run",
    "lufs_integrated",
    "noise_floor_dbfs",
    "frame_rms_p50_dbfs",
    "frame_rms_p90_dbfs",
    "leading_silence_s",
    "trailing_silence_s",
    "longest_internal_silence_s",
    "pause_ratio",
    "edge_first_rms_dbfs",
    "edge_last_rms_dbfs",
    "first_sample_abs",
    "last_sample_abs",
    "hf_ratio",
    "spectral_flux_mean",
    "spectral_flux_max",
    "impulse_candidate_count",
    "flagged_impulse_count",
)

_EXTRA_TECHNICAL_KEYS = (
    "energy_jump_candidate_count",
    "spectral_peak_candidate_count",
)

METRIC_KEYS: tuple[str, ...] = (
    *_TECHNICAL_FLAT_KEYS,
    *_EXTRA_TECHNICAL_KEYS,
    *extended_f0.F0_METRIC_KEYS,
    *extended_speaker.SPEAKER_METRIC_KEYS,
    *extended_mos.NISQA_METRIC_KEYS,
)

TECHNICAL_FLAG_CODES = (
    "silent_clip",
    "low_peak",
    "low_rms",
    "clipping",
    "dc_offset",
    "loudness_low",
    "loudness_high",
    "long_leading_silence",
    "long_trailing_silence",
    "long_internal_silence",
    "high_noise_floor",
    "abrupt_start",
    "abrupt_end",
    "impulse_click",
    "energy_discontinuity",
    "spectral_change",
    "high_frequency_excess",
)

FLAG_CODES: tuple[str, ...] = (
    *TECHNICAL_FLAG_CODES,
    *extended_f0.F0_FLAG_CODES,
    *extended_speaker.SPEAKER_FLAG_CODES,
)

FLAG_FIELDS = (
    "flag_id",
    "clip_id",
    "check",
    "component",
    "code",
    "severity",
    "start_s",
    "end_s",
    "metric",
    "value",
    "unit",
    "threshold_id",
    "threshold_value",
    "reason",
    "candidate_defect",
    "details",
)

_LUFS_STATUS_REASONS: dict[str, tuple[str, str]] = {
    "disabled": ("unavailable", "lufs:disabled"),
    "not_applicable_short": ("not_applicable", "lufs:short"),
    "ffmpeg_unavailable": ("unavailable", "lufs:ffmpeg_unavailable"),
    "timeout": ("error", "lufs:timeout"),
    "error": ("error", "lufs:error"),
    "non_finite": ("error", "lufs:non_finite"),
}


def _path_str(path: Path | None) -> str | None:
    return path.as_posix() if path is not None else None


class AudioMetrics:
    """Measure one audio file with technical metrics and optional backends."""

    def __init__(
        self,
        *,
        f0: bool,
        speaker_dir: Path | None,
        nisqa_dir: Path | None,
    ) -> None:
        if not isinstance(f0, bool):
            raise TypeError("f0 must be a bool")
        self.f0 = f0
        self.speaker_dir = self._coerce_dir(speaker_dir, "speaker_dir")
        self.nisqa_dir = self._coerce_dir(nisqa_dir, "nisqa_dir")
        self._technical_config = audit_config.default_config()
        self._technical_thresholds = dict(self._technical_config["thresholds"])
        self._fingerprint_cache: dict[Path, dict[str, Any] | None] = {}
        self._speaker = extended_speaker.SpeakerBackend(self.speaker_dir, fingerprint=self._fingerprint)
        self._nisqa = extended_mos.NisqaBackend(self.nisqa_dir, fingerprint=self._fingerprint)

    @staticmethod
    def _coerce_dir(value: Path | str | None, label: str) -> Path | None:
        if value is None:
            return None
        if isinstance(value, Path):
            return value
        if isinstance(value, str):
            return Path(value)
        raise TypeError(f"{label} must be a Path or None")

    def _fingerprint(self, path: Path) -> dict[str, Any] | None:
        key = path
        if key not in self._fingerprint_cache:
            self._fingerprint_cache[key] = common.file_fingerprint(path)
        return self._fingerprint_cache[key]

    def measure(
        self,
        path: Path,
    ) -> tuple[dict[str, float | None], list[dict[str, Any]], list[str], list[float] | None]:
        audio_path = Path(path)
        metrics: dict[str, float | None] = {key: None for key in METRIC_KEYS}
        flags: list[dict[str, Any]] = []
        errors: list[str] = []
        embedding: list[float] | None = None

        measurement = self._measure_technical(audio_path, metrics, flags, errors)
        read = measurement.get("read") or {}
        status = str(read.get("status", "error"))
        raw_metrics = measurement.get("metrics") if isinstance(measurement.get("metrics"), dict) else None

        if raw_metrics is not None:
            lufs_status = raw_metrics.get("lufs_status")
            if isinstance(lufs_status, str) and lufs_status in _LUFS_STATUS_REASONS:
                kind, reason = _LUFS_STATUS_REASONS[lufs_status]
                if kind == "unavailable":
                    errors.append(common.unavailable("technical", reason))
                elif kind == "not_applicable":
                    errors.append(common.not_applicable("technical", reason))
                else:
                    errors.append(common.failed("technical", reason))
            energy_jumps = raw_metrics.get("energy_jump_candidates") or []
            metrics["energy_jump_candidate_count"] = common.num(len(energy_jumps))
            spectral = raw_metrics.get("spectral") or {}
            metrics["spectral_peak_candidate_count"] = common.num(len(spectral.get("peak_candidates") or []))

        waveform = None
        sr = None
        if status == "ok" and audio_path.is_file():
            try:
                waveform, sr = technical.read_wav_samples_float(audio_path)
            except (ValueError, OSError) as exc:
                errors.append(common.failed("technical", f"decode_failed:{common.exception_reason(exc)}"))
                waveform = None
                sr = None
        duration_s: float | None = None
        if waveform is not None and sr:
            duration_value = metrics.get("duration_s")
            duration_s = float(duration_value) if duration_value is not None else len(waveform) / float(sr)

        # F0
        if not self.f0:
            errors.append(common.unavailable("f0", "disabled"))
        elif waveform is None or sr is None:
            if status == "empty":
                errors.append(common.not_applicable("f0", "empty_audio"))
            elif not common.module_available("parselmouth"):
                errors.append(common.unavailable("f0", "package_missing:parselmouth"))
            else:
                errors.append(common.failed("f0", "audio_unreadable"))
        else:
            try:
                f0_metrics, f0_flags, f0_errors = extended_f0.measure_f0(waveform, int(sr))
            except Exception as exc:
                errors.append(common.failed("f0", f"unexpected:{common.exception_reason(exc)}"))
            else:
                metrics.update(f0_metrics)
                flags.extend(f0_flags)
                errors.extend(f0_errors)

        # Speaker embeddings and drift
        if waveform is None or sr is None:
            if self.speaker_dir is None:
                errors.append(common.unavailable("speaker", "disabled"))
            elif status == "empty":
                errors.append(common.not_applicable("speaker", "empty_audio"))
            else:
                preflight = self._speaker.preflight_error()
                errors.append(preflight if preflight is not None else common.failed("speaker", "audio_unreadable"))
        else:
            try:
                speaker_metrics, speaker_flags, speaker_errors, speaker_embedding = self._speaker.measure(
                    waveform, int(sr), float(duration_s or 0.0)
                )
            except Exception as exc:
                errors.append(common.failed("speaker", f"unexpected:{common.exception_reason(exc)}"))
            else:
                metrics.update(speaker_metrics)
                flags.extend(speaker_flags)
                errors.extend(speaker_errors)
                if speaker_embedding is not None:
                    embedding = speaker_embedding

        # NISQA
        if waveform is None or sr is None:
            if self.nisqa_dir is None:
                errors.append(common.unavailable("nisqa", "disabled"))
            elif status == "empty":
                errors.append(common.not_applicable("nisqa", "empty_audio"))
            else:
                preflight = self._nisqa.preflight_error()
                errors.append(preflight if preflight is not None else common.failed("nisqa", "audio_unreadable"))
        else:
            try:
                nisqa_metrics, nisqa_flags, nisqa_errors = self._nisqa.measure(
                    waveform, int(sr), float(duration_s or 0.0)
                )
            except Exception as exc:
                errors.append(common.failed("nisqa", f"unexpected:{common.exception_reason(exc)}"))
            else:
                metrics.update(nisqa_metrics)
                flags.extend(nisqa_flags)
                errors.extend(nisqa_errors)

        clean_metrics = {
            key: (common.num(metrics.get(key)) if metrics.get(key) is not None else None)
            for key in METRIC_KEYS
        }
        return clean_metrics, flags, errors, embedding

    def _measure_technical(
        self,
        audio_path: Path,
        metrics: dict[str, float | None],
        flags: list[dict[str, Any]],
        errors: list[str],
    ) -> dict[str, Any]:
        audio_sha = None
        if audio_path.is_file():
            try:
                audio_sha = sha256_file(audio_path)
            except OSError as exc:
                errors.append(common.failed("technical", f"hash_failed:{common.exception_reason(exc)}"))
        try:
            measurement = technical.measure_audio(
                audio_path.name or "audio",
                audio_path,
                audio_sha,
                self._technical_config,
            )
        except Exception as exc:
            errors.append(common.failed("technical", f"measure_failed:{common.exception_reason(exc)}"))
            return {"read": {"status": "error"}, "metrics": None}

        read = measurement.get("read") or {}
        fmt = read.get("format") or {}
        thresholds = dict(self._technical_thresholds)
        # Dataset-audit format invariants do not apply to arbitrary eval audio.
        if isinstance(fmt.get("sample_rate"), int) and fmt["sample_rate"] > 0:
            thresholds["expected_sample_rate"] = fmt["sample_rate"]
        if isinstance(fmt.get("channels"), int) and fmt["channels"] > 0:
            thresholds["expected_channels"] = fmt["channels"]
        if isinstance(fmt.get("sample_width_bytes"), int) and fmt["sample_width_bytes"] > 0:
            thresholds["expected_sample_bits"] = fmt["sample_width_bytes"] * 8
        clip = {"clip_id": audio_path.name or "audio"}
        try:
            check, tech_flags, tech_errors = technical.evaluate_technical(clip, measurement, thresholds)
        except Exception as exc:
            errors.append(common.failed("technical", f"evaluate_failed:{common.exception_reason(exc)}"))
            return measurement

        check_metrics = check.get("metrics") or {}
        for key in _TECHNICAL_FLAT_KEYS:
            value = check_metrics.get(key)
            if value is not None:
                metrics[key] = common.num(value)

        for flag in tech_flags:
            item = dict(flag)
            item["component"] = "technical"
            flags.append(to_jsonable(item))
        for item in tech_errors:
            code = item.get("code", "error") if isinstance(item, dict) else "error"
            message = item.get("message", "") if isinstance(item, dict) else str(item)
            errors.append(common.failed("technical", f"{code}:{common.clean_reason(message, 120)}"))
        if read.get("status") == "empty":
            errors.append(common.not_applicable("technical", "empty_audio"))
        self._measure_pause_ratio(measurement, metrics, errors)
        return measurement

    def _measure_pause_ratio(
        self,
        measurement: dict[str, Any],
        metrics: dict[str, float | None],
        errors: list[str],
    ) -> None:
        read = measurement.get("read") or {}
        raw_metrics = measurement.get("metrics")
        if read.get("status") != "ok" or not isinstance(raw_metrics, dict):
            return
        try:
            duration_s = float(raw_metrics["duration_s"])
            frame_ms = float(raw_metrics["frame_ms"])
            frame_db = raw_metrics.get("frame_rms_db")
            if not isinstance(frame_db, list) or duration_s <= 0.0:
                errors.append(common.not_applicable("technical", "pause_ratio_no_frame_data"))
                return
            silence = technical.leading_trailing_internal_silence(
                frame_db,
                frame_ms,
                duration_s,
                float(self._technical_thresholds["silence_frame_dbfs"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(common.failed("technical", f"pause_ratio_failed:{common.exception_reason(exc)}"))
            return
        if silence.get("all_silent"):
            errors.append(common.not_applicable("technical", "pause_ratio_all_silent"))
            return
        speech_span_s = duration_s - float(silence["leading_s"]) - float(silence["trailing_s"])
        if speech_span_s <= 0.0:
            errors.append(common.not_applicable("technical", "pause_ratio_empty_speech_span"))
            return
        pauses_s = sum(
            float(gap["duration_s"])
            for gap in silence.get("internal", [])
            if float(gap["duration_s"]) >= PAUSE_MIN_DURATION_S
        )
        metrics["pause_ratio"] = common.num(pauses_s / speech_span_s)

    def metadata(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema_version": 1,
            "module": "mita.eval.extended_audio",
            "algorithm_versions": {
                "extended_audio": EXTENDED_ALGO_VERSION,
                "technical": audit_config.TECHNICAL_ALGO_VERSION,
                "f0": extended_f0.F0_ALGO_VERSION,
                "speaker": extended_speaker.SPEAKER_ALGO_VERSION,
                "nisqa": extended_mos.NISQA_ALGO_VERSION,
            },
            "config": {
                "f0": self.f0,
                "speaker_dir": _path_str(self.speaker_dir),
                "nisqa_dir": _path_str(self.nisqa_dir),
                "device": common.TORCH_DEVICE,
            },
            "resampler": common.resampler_metadata(),
            "metric_keys": list(METRIC_KEYS),
            "flag_codes": list(FLAG_CODES),
            "flag_fields": list(FLAG_FIELDS),
            "error_convention": {
                "format": "<kind>:<component>:<reason>",
                "kind_unavailable": "unavailable",
                "kind_error": "error",
                "kind_not_applicable": "not_applicable",
                "components": ["technical", "f0", "speaker", "nisqa"],
            },
            "safety": {
                "auto_downloads": False,
                "torch_load_weights_only": True,
                "unsafe_pickle_fallback": False,
                "torch_hub_remote": False,
                "executes_code_from_input_dirs": "pinned_sha256_verified_only",
                "input_dir_code_hash_verified": True,
                "unavailable_metrics_substituted": False,
                "torch_device": common.TORCH_DEVICE,
                "cpu_fallback": False,
            },
            "technical": {
                "algo_version": audit_config.TECHNICAL_ALGO_VERSION,
                "analysis": self._technical_config["analysis"],
                "thresholds": self._technical_thresholds,
                "lufs_ffmpeg_available": shutil.which("ffmpeg") is not None,
                "dataset_format_invariants_applied": False,
                "flags_are_candidates_not_diagnoses": True,
                "pause_ratio": {
                    "metric_key": "pause_ratio",
                    "definition": (
                        "sum(internal silent gaps with duration_s >= min_pause_s) / "
                        "(duration_s - leading_silence_s - trailing_silence_s)"
                    ),
                    "min_pause_s": PAUSE_MIN_DURATION_S,
                    "silence_frame_dbfs": float(self._technical_thresholds["silence_frame_dbfs"]),
                    "frame_ms": float(self._technical_config["analysis"]["frame_ms"]),
                    "edge_silence_excluded_from_denominator": True,
                    "all_silent_result": "not_applicable",
                    "source": "mita.audit.checks.technical.leading_trailing_internal_silence",
                    "note": (
                        "internal pauses shorter than min_pause_s do not contribute; "
                        "frame quantization is frame_ms"
                    ),
                },
            },
            "backends": {
                "f0": extended_f0.metadata(self.f0),
                "speaker": self._speaker.metadata(),
                "nisqa": self._nisqa.metadata(),
            },
        }
        return to_jsonable(doc)
