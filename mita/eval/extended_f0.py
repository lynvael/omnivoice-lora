"""Optional F0 / prosody measurements via Parselmouth (Praat).

All F0 numbers are measurements of voiced frames; jump flags are candidates
(octave tracker errors are possible), never diagnoses.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from mita.eval import extended_common as common

F0_ALGO_VERSION = "f0-v1"
F0_PITCH_FLOOR_HZ = 60.0
F0_PITCH_CEILING_HZ = 500.0
F0_TIME_STEP_S = 0.01
F0_MIN_DURATION_S = 0.1
F0_JUMP_THRESHOLD_ST = 6.0
F0_OCTAVE_JUMP_ST = 11.5
F0_MAX_FLAGS = 10

F0_PARAMS: dict[str, Any] = {
    "method": "parselmouth.Sound.to_pitch_ac",
    "pitch_floor_hz": F0_PITCH_FLOOR_HZ,
    "pitch_ceiling_hz": F0_PITCH_CEILING_HZ,
    "time_step_s": F0_TIME_STEP_S,
    "min_duration_s": F0_MIN_DURATION_S,
    "jump_threshold_st": F0_JUMP_THRESHOLD_ST,
    "octave_jump_st": F0_OCTAVE_JUMP_ST,
    "jump_needs_adjacent_voiced_frames": True,
    "range_st_definition": "12*log2(p90_hz/p10_hz)",
    "std_definition": "population std over voiced frames",
}

F0_METRIC_KEYS = (
    "f0_voiced_fraction",
    "f0_median_hz",
    "f0_std_hz",
    "f0_p10_hz",
    "f0_p90_hz",
    "f0_range_st",
    "f0_jump_count",
    "f0_jump_max_st",
)

F0_FLAG_CODES = ("f0_jump",)


def _adjacent_voiced_jumps(
    freqs: np.ndarray,
    times: np.ndarray,
) -> list[dict[str, float]]:
    frequencies = np.asarray(freqs, dtype=np.float64).reshape(-1)
    frame_times = np.asarray(times, dtype=np.float64).reshape(-1)
    count = min(frequencies.size, frame_times.size)
    events: list[dict[str, float]] = []
    for index in range(1, count):
        before = float(frequencies[index - 1])
        after = float(frequencies[index])
        if not (math.isfinite(before) and math.isfinite(after) and before > 0.0 and after > 0.0):
            continue
        jump = 12.0 * math.log2(after / before)
        start = float(frame_times[index - 1])
        end = float(frame_times[index])
        if end < start:
            start, end = end, start
        events.append({
            "index": float(index),
            "time_s": round(float(frame_times[index]), 4),
            "start_s": round(start, 4),
            "end_s": round(end, 4),
            "from_hz": round(before, 3),
            "to_hz": round(after, 3),
            "jump_st": round(jump, 3),
        })
    return events


def f0_jump_events(
    freqs: np.ndarray | list[float],
    times: np.ndarray | list[float],
    threshold_st: float = F0_JUMP_THRESHOLD_ST,
) -> list[dict[str, float]]:
    """Adjacent voiced-frame F0 steps whose absolute size reaches the threshold."""
    return [
        event
        for event in _adjacent_voiced_jumps(freqs, times)
        if abs(float(event["jump_st"])) >= float(threshold_st)
    ]


def metadata(enabled: bool) -> dict[str, Any]:
    installed = common.module_available("parselmouth")
    status = "disabled" if not enabled else ("ready" if installed else "package_missing")
    return {
        "enabled": bool(enabled),
        "status": status,
        "package": "parselmouth",
        "installed": installed,
        "version": common.package_version(("praat-parselmouth", "parselmouth")),
        "params": F0_PARAMS,
        "metric_keys": list(F0_METRIC_KEYS),
        "flag_codes": list(F0_FLAG_CODES),
    }


def measure_f0(
    x: np.ndarray,
    sr: int,
) -> tuple[dict[str, float | None], list[dict[str, Any]], list[str]]:
    """Measure F0 statistics for already-decoded mono float waveform ``x``."""
    metrics: dict[str, float | None] = {key: None for key in F0_METRIC_KEYS}
    flags: list[dict[str, Any]] = []
    errors: list[str] = []

    if not common.module_available("parselmouth"):
        errors.append(common.unavailable("f0", "package_missing:parselmouth"))
        return metrics, flags, errors

    duration = (len(x) / float(sr)) if sr > 0 else 0.0
    if duration < F0_MIN_DURATION_S:
        errors.append(common.not_applicable("f0", "too_short"))
        return metrics, flags, errors

    try:
        import parselmouth
    except Exception as exc:
        errors.append(common.unavailable("f0", f"import_failed:{common.exception_reason(exc)}"))
        return metrics, flags, errors

    try:
        sound = parselmouth.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=float(sr))
        pitch = sound.to_pitch_ac(
            time_step=F0_TIME_STEP_S,
            pitch_floor=F0_PITCH_FLOOR_HZ,
            pitch_ceiling=F0_PITCH_CEILING_HZ,
        )
        freqs = np.asarray(pitch.selected_array["frequency"], dtype=np.float64).reshape(-1)
        times = np.asarray(pitch.xs(), dtype=np.float64).reshape(-1)
    except Exception as exc:
        errors.append(common.failed("f0", f"analysis_failed:{common.exception_reason(exc)}"))
        return metrics, flags, errors

    if freqs.size == 0:
        errors.append(common.not_applicable("f0", "no_pitch_frames"))
        return metrics, flags, errors

    voiced_mask = np.isfinite(freqs) & (freqs > 0.0)
    metrics["f0_voiced_fraction"] = common.num(float(np.count_nonzero(voiced_mask)) / float(freqs.size))
    voiced = freqs[voiced_mask]
    if voiced.size == 0:
        errors.append(common.not_applicable("f0", "no_voiced_frames"))
        return metrics, flags, errors

    median = float(np.median(voiced))
    std = float(np.std(voiced))
    p10 = float(np.percentile(voiced, 10.0))
    p90 = float(np.percentile(voiced, 90.0))
    metrics["f0_median_hz"] = common.num(median, 3)
    metrics["f0_std_hz"] = common.num(std, 3)
    metrics["f0_p10_hz"] = common.num(p10, 3)
    metrics["f0_p90_hz"] = common.num(p90, 3)
    metrics["f0_range_st"] = common.num(12.0 * math.log2(p90 / p10) if p10 > 0.0 and p90 > 0.0 else None, 3)

    all_jumps = _adjacent_voiced_jumps(freqs, times)
    max_jump = max((abs(float(event["jump_st"])) for event in all_jumps), default=None)
    metrics["f0_jump_max_st"] = common.num(max_jump, 3)
    events = f0_jump_events(freqs, times)
    metrics["f0_jump_count"] = float(len(events))

    flagged = sorted(events, key=lambda item: abs(float(item["jump_st"])), reverse=True)[:F0_MAX_FLAGS]
    flagged.sort(key=lambda item: float(item["start_s"]))
    for event in flagged:
        magnitude = abs(float(event["jump_st"]))
        severity = "low" if magnitude >= F0_OCTAVE_JUMP_ST else "medium"
        start, end = common.clamp_interval(float(event["start_s"]), float(event["end_s"]), duration)
        if end <= start:
            end = min(duration, start + F0_TIME_STEP_S)
        flags.append(common.make_extended_flag(
            component="f0",
            code="f0_jump",
            severity=severity,
            start_s=start,
            end_s=end,
            metric="f0_jump_st",
            value=round(magnitude, 3),
            unit="semitones",
            threshold_id="f0_jump_st",
            threshold_value=F0_JUMP_THRESHOLD_ST,
            reason=(
                f"adjacent voiced pitch frames jump {magnitude:.1f} st "
                f"({event['from_hz']:.1f} -> {event['to_hz']:.1f} Hz) at {event['time_s']:.2f} s; "
                "candidate only, F0 tracker octave errors are possible"
            ),
            candidate_defect="H",
            details={
                "signed_jump_st": event["jump_st"],
                "from_hz": event["from_hz"],
                "to_hz": event["to_hz"],
                "time_s": event["time_s"],
                "frame_index": event["index"],
                "octave_like": magnitude >= F0_OCTAVE_JUMP_ST,
            },
        ))
    return metrics, flags, errors
