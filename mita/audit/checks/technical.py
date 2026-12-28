"""Technical audio measurements (raw, threshold-independent) and their evaluation.

Raw measurements live in ``measurements/technical.jsonl`` keyed by audio SHA-256,
algorithm version and compute parameters. Threshold evaluation is separate so that
changing a threshold never requires re-measuring audio.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np

from mita.audit.config import TECHNICAL_ALGO_VERSION
from mita.audit.schema import (
    SCHEMA_VERSION,
    finite_float,
    make_check,
    make_error,
    make_flag,
    rounded,
    sha256_bytes,
    sha256_text,
)

LEVEL_FLOOR_DBFS = -120.0
CLIPPING_INT16_ABS = 32767
_LUFS_RE = re.compile(r"I:\s*(-?(?:\d+(?:\.\d+)?|inf))\s*LUFS")


def db(value: float) -> float:
    if value <= 0.0:
        return LEVEL_FLOOR_DBFS
    level = 20.0 * math.log10(value)
    if not math.isfinite(level):
        return LEVEL_FLOOR_DBFS
    return round(max(level, LEVEL_FLOOR_DBFS), 3)


def technical_compute_params(config: dict[str, Any]) -> dict[str, Any]:
    analysis = config["analysis"]
    return {
        "algo_version": TECHNICAL_ALGO_VERSION,
        "frame_ms": float(analysis["frame_ms"]),
        "edge_window_ms": float(analysis["edge_window_ms"]),
        "impulse_floor_delta": float(analysis["impulse_floor_delta"]),
        "energy_jump_floor_db": float(analysis["energy_jump_floor_db"]),
        "energy_jump_min_level_dbfs": float(analysis["energy_jump_min_level_dbfs"]),
        "spectral_window_samples": int(analysis["spectral_window_samples"]),
        "spectral_hop_samples": int(analysis["spectral_hop_samples"]),
        "spectral_peak_min_z": float(analysis["spectral_peak_min_z"]),
        "spectral_peak_min_flux": float(analysis["spectral_peak_min_flux"]),
        "fingerprint_time_bins": int(analysis["fingerprint_time_bins"]),
        "fingerprint_freq_bins": int(analysis["fingerprint_freq_bins"]),
        "hf_cutoff_hz": float(analysis["hf_cutoff_hz"]),
        "lufs_enabled": bool(analysis["lufs_enabled"]),
        "lufs_min_duration_s": float(analysis["lufs_min_duration_s"]),
    }


def technical_compute_key(audio_sha256: str | None, config: dict[str, Any]) -> str | None:
    if not audio_sha256:
        return None
    params_json = json.dumps(technical_compute_params(config), sort_keys=True, separators=(",", ":"))
    return sha256_text(f"{audio_sha256}|{params_json}")


def empty_technical_metrics() -> dict[str, Any]:
    return {
        "decoded": False,
        "duration_s": None,
        "sample_rate": None,
        "channels": None,
        "sample_width_bytes": None,
        "format_ok": None,
        "hash_match": None,
        "peak_dbfs": None,
        "peak_abs": None,
        "rms_dbfs": None,
        "dc_offset": None,
        "clipped_samples": None,
        "clipped_ratio": None,
        "longest_clip_run": None,
        "lufs_integrated": None,
        "lufs_status": None,
        "noise_floor_dbfs": None,
        "frame_rms_p50_dbfs": None,
        "frame_rms_p90_dbfs": None,
        "leading_silence_s": None,
        "trailing_silence_s": None,
        "longest_internal_silence_s": None,
        "edge_first_rms_dbfs": None,
        "edge_last_rms_dbfs": None,
        "first_sample_abs": None,
        "last_sample_abs": None,
        "hf_ratio": None,
        "spectral_flux_mean": None,
        "spectral_flux_max": None,
        "impulse_candidate_count": None,
        "flagged_impulse_count": None,
    }


def parse_lufs_output(text: str) -> float | None:
    matches = _LUFS_RE.findall(text)
    if not matches:
        return None
    raw = matches[-1]
    if raw.lower() == "inf" or raw == "-inf":
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return round(value, 2) if math.isfinite(value) else None


def _measure_lufs(path: Path, config: dict[str, Any], duration_s: float) -> tuple[float | None, str]:
    analysis = config["analysis"]
    if not analysis.get("lufs_enabled", True):
        return None, "disabled"
    if duration_s < float(analysis.get("lufs_min_duration_s", 0.4)):
        return None, "not_applicable_short"
    executable = shutil.which("ffmpeg")
    if not executable:
        return None, "ffmpeg_unavailable"
    cmd = [
        executable,
        "-hide_banner",
        "-nostdin",
        "-i",
        str(path),
        "-filter_complex",
        "ebur128=peak=true",
        "-f",
        "null",
        "-",
    ]
    try:
        completed = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(analysis.get("ffmpeg_timeout_s", 15.0)),
        )
    except subprocess.TimeoutExpired:
        return None, "timeout"
    except OSError:
        return None, "error"
    if completed.returncode != 0:
        return None, "error"
    value = parse_lufs_output(completed.stderr or "")
    if value is None:
        return None, "non_finite"
    return value, "ok"


def read_wav_pcm_mono16(path: Path) -> tuple[np.ndarray, int, int, int]:
    """Decode 16-bit PCM WAV to mono int16 samples.

    Returns (samples_int16, sample_rate, channels, original_frames).
    Raises ValueError with a short code-like message on unsupported/corrupt input.
    """
    try:
        with wave.open(str(path), "rb") as wav:
            channels = wav.getnchannels()
            sampwidth = wav.getsampwidth()
            framerate = wav.getframerate()
            nframes = wav.getnframes()
            comptype = wav.getcomptype()
            raw = wav.readframes(nframes)
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError(f"invalid_wav: {exc}") from exc
    if comptype != "NONE":
        raise ValueError(f"compressed_wav: {comptype}")
    if sampwidth != 2:
        raise ValueError(f"unsupported_sample_width: {sampwidth}")
    if channels < 1 or channels > 8:
        raise ValueError(f"unsupported_channels: {channels}")
    if framerate <= 0:
        raise ValueError("invalid_sample_rate")
    expected = nframes * channels * sampwidth
    if len(raw) < expected:
        raise ValueError(f"truncated_wav: expected {expected} bytes, got {len(raw)}")
    if nframes <= 0:
        raise ValueError("empty_audio")
    data = np.frombuffer(raw[:expected], dtype="<i2").reshape(-1, channels)
    if channels == 1:
        mono = data.reshape(-1).astype(np.int16, copy=True)
    else:
        mixed = np.rint(data.astype(np.float64).mean(axis=1))
        mono = np.clip(mixed, -32768, 32767).astype(np.int16)
    return mono, framerate, channels, nframes


def read_wav_samples_float(path: Path) -> tuple[np.ndarray, int]:
    mono, sr, _channels, _frames = read_wav_pcm_mono16(path)
    return mono.astype(np.float64) / 32768.0, sr


def _frame_db(x: np.ndarray, sr: int, frame_ms: float) -> list[float]:
    frame_len = max(1, int(round(frame_ms / 1000.0 * sr)))
    if len(x) >= frame_len:
        count = len(x) // frame_len
        blocks = x[: count * frame_len].reshape(count, frame_len)
    else:
        blocks = x.reshape(1, -1)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    return [db(float(value)) for value in rms]


def _impulse_candidates(x: np.ndarray, sr: int, floor_delta: float) -> list[dict[str, float]]:
    if len(x) < 2:
        return []
    delta = np.abs(np.diff(x))
    indices = np.flatnonzero(delta >= floor_delta)
    if indices.size == 0:
        return []
    groups: list[np.ndarray] = []
    start = 0
    for pos in range(1, len(indices)):
        if indices[pos] - indices[pos - 1] > 2:
            groups.append(indices[start:pos])
            start = pos
    groups.append(indices[start:])

    half = max(1, int(round(0.01 * sr)))
    guard = max(1, int(round(0.001 * sr)))
    events: list[dict[str, float]] = []
    for group in groups:
        best = int(group[int(np.argmax(delta[group]))])
        value = float(delta[best])
        left = x[max(0, best - half) : max(0, best - guard)]
        right = x[min(len(x), best + 1 + guard) : min(len(x), best + 1 + half)]
        background = np.concatenate([left, right]) if left.size + right.size else x
        local_rms = float(np.sqrt(np.mean(background * background))) if background.size else 0.0
        ratio = value / max(local_rms, 1e-6)
        events.append({
            "time_s": round((best + 1) / sr, 4),
            "delta": round(value, 4),
            "local_ratio": round(ratio, 3),
        })
    events.sort(key=lambda item: item["delta"], reverse=True)
    events = events[:30]
    events.sort(key=lambda item: item["time_s"])
    return events


def _energy_jumps(
    frame_db: list[float],
    frame_ms: float,
    floor_db: float,
    min_level_dbfs: float,
) -> list[dict[str, float]]:
    if len(frame_db) < 2:
        return []
    frame_s = frame_ms / 1000.0
    events: list[dict[str, float]] = []
    for index in range(len(frame_db) - 1):
        before = frame_db[index]
        after = frame_db[index + 1]
        jump = after - before
        if abs(jump) < floor_db:
            continue
        if before <= min_level_dbfs or after <= min_level_dbfs:
            continue
        events.append({
            "time_s": round((index + 1) * frame_s, 4),
            "before_dbfs": round(before, 3),
            "after_dbfs": round(after, 3),
            "jump_db": round(jump, 3),
        })
    events.sort(key=lambda item: abs(item["jump_db"]), reverse=True)
    events = events[:30]
    events.sort(key=lambda item: item["time_s"])
    return events


def _spectral_analysis(
    x: np.ndarray,
    sr: int,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[float] | None]:
    analysis = config["analysis"]
    win = max(16, int(analysis["spectral_window_samples"]))
    hop = max(1, int(analysis["spectral_hop_samples"]))
    min_z = float(analysis["spectral_peak_min_z"])
    min_flux = float(analysis["spectral_peak_min_flux"])
    hf_cutoff = float(analysis["hf_cutoff_hz"])
    time_bins = max(1, int(analysis["fingerprint_time_bins"]))
    freq_bins = max(1, int(analysis["fingerprint_freq_bins"]))

    if len(x) == 0:
        return {
            "hf_ratio": 0.0,
            "mean_flux": 0.0,
            "max_flux": 0.0,
            "peak_candidates": [],
        }, None

    padded = x if len(x) >= win else np.concatenate([x, np.zeros(win - len(x))])
    n_frames = max(1, 1 + (len(padded) - win) // hop)
    starts = np.arange(n_frames) * hop
    frame_matrix = np.stack([padded[start : start + win] for start in starts])
    window = np.hanning(win)
    spectrum = np.abs(np.fft.rfft(frame_matrix * window[None, :], axis=1))
    power = spectrum * spectrum
    total_power = float(power.sum())
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    hf_ratio = float(power[:, freqs >= hf_cutoff].sum() / total_power) if total_power > 0 else 0.0

    norms = np.linalg.norm(spectrum, axis=1, keepdims=True)
    normalized = np.divide(spectrum, norms, out=np.zeros_like(spectrum), where=norms > 1e-12)
    candidates: list[dict[str, float]] = []
    valid_flux = np.zeros(0)
    if n_frames >= 2:
        frame_energy = power.sum(axis=1)
        max_energy = float(frame_energy.max()) if frame_energy.size else 0.0
        valid_frames = frame_energy > max(max_energy * 1e-4, 1e-12)
        both_valid = valid_frames[1:] & valid_frames[:-1]
        flux_all = np.clip(1.0 - np.sum(normalized[1:] * normalized[:-1], axis=1), 0.0, 1.0)
        valid_flux = flux_all[both_valid]
        times = (starts[1:] + win / 2.0) / sr
        z_all = np.zeros_like(flux_all)
        if valid_flux.size >= 2:
            median = float(np.median(valid_flux))
            mad = float(np.median(np.abs(valid_flux - median)))
            scale = 1.4826 * mad
            if scale > 1e-6:
                z_all = (flux_all - median) / scale
        candidate_indices = [
            int(idx)
            for idx in np.flatnonzero(both_valid & (z_all >= min_z) & (flux_all >= min_flux)).tolist()
        ]
        # Collapse adjacent high-flux frames into one candidate peak.
        clusters: list[list[int]] = []
        for idx in candidate_indices:
            if clusters and idx - clusters[-1][-1] <= 2:
                clusters[-1].append(idx)
            else:
                clusters.append([idx])
        peaks = [max(cluster, key=lambda idx: float(z_all[idx])) for cluster in clusters]
        peaks.sort(key=lambda idx: float(z_all[idx]), reverse=True)
        chosen = sorted(peaks[:12])
        for idx in chosen:
            candidates.append({
                "time_s": round(float(times[idx]), 4),
                "flux": round(float(flux_all[idx]), 4),
                "z": round(float(z_all[idx]), 2),
            })

    fingerprint: list[float] | None = None
    if total_power > 0:
        nyquist = max(sr / 2.0, 1.0)
        low = min(40.0, nyquist / 4.0)
        edges = np.geomspace(max(low, 1.0), nyquist, freq_bins + 1)
        freq_bin = np.clip(np.searchsorted(edges, freqs, side="right") - 1, 0, freq_bins - 1)
        frame_bin = np.minimum((np.arange(n_frames) * time_bins) // n_frames, time_bins - 1)
        acc = np.zeros((time_bins, freq_bins), dtype=np.float64)
        np.add.at(acc, (frame_bin[:, None], freq_bin[None, :]), power)
        vector = acc.reshape(-1)
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector = vector / norm
            fingerprint = [round(float(value), 6) for value in vector]
    else:
        fingerprint = [0.0] * (time_bins * freq_bins)

    spectral = {
        "hf_ratio": round(hf_ratio, 6),
        "mean_flux": round(float(np.mean(valid_flux)), 6) if valid_flux.size else 0.0,
        "max_flux": round(float(np.max(valid_flux)), 6) if valid_flux.size else 0.0,
        "peak_candidates": candidates,
    }
    return spectral, fingerprint


def measure_audio(
    clip_id: str,
    audio_path: Path | None,
    audio_sha256: str | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Compute raw technical measurement for one clip (no thresholds applied)."""
    compute_key = technical_compute_key(audio_sha256, config)
    measurement: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "measurement": "technical",
        "clip_id": clip_id,
        "audio_sha256": audio_sha256,
        "algo_version": TECHNICAL_ALGO_VERSION,
        "compute_key": compute_key,
        "read": {
            "status": "missing",
            "error_code": None,
            "error": None,
            "format": None,
            "duration_s": None,
            "pcm_sha256": None,
        },
        "metrics": None,
    }
    if audio_path is None:
        measurement["read"]["error_code"] = "invalid_audio_path"
        measurement["read"]["error"] = "manifest audio path is missing or unsafe"
        return measurement
    if not audio_path.is_file():
        measurement["read"]["error_code"] = "audio_missing"
        measurement["read"]["error"] = f"audio file missing: {audio_path.name}"
        return measurement
    if audio_sha256 is None:
        measurement["read"]["status"] = "error"
        measurement["read"]["error_code"] = "audio_read_error"
        measurement["read"]["error"] = "cannot hash audio file"
        return measurement

    try:
        with wave.open(str(audio_path), "rb") as wav:
            channels = wav.getnchannels()
            sampwidth = wav.getsampwidth()
            framerate = wav.getframerate()
            nframes = wav.getnframes()
            comptype = wav.getcomptype()
            raw = wav.readframes(nframes)
    except (wave.Error, EOFError, OSError) as exc:
        measurement["read"]["status"] = "error"
        measurement["read"]["error_code"] = "invalid_wav"
        measurement["read"]["error"] = f"{type(exc).__name__}: {exc}"
        return measurement

    header = {
        "channels": int(channels),
        "sample_width_bytes": int(sampwidth),
        "sample_rate": int(framerate),
        "frames": int(nframes),
        "comptype": str(comptype),
    }
    header_duration = round(nframes / framerate, 6) if framerate > 0 else None
    measurement["read"]["format"] = header

    if comptype != "NONE" or sampwidth != 2 or channels < 1 or channels > 8 or framerate <= 0:
        measurement["read"]["status"] = "unsupported_format"
        reason = (
            f"compressed={comptype}" if comptype != "NONE" else f"sample_width={sampwidth}, channels={channels}"
        )
        measurement["read"]["error_code"] = "unsupported_format"
        measurement["read"]["error"] = reason
        measurement["read"]["duration_s"] = header_duration
        return measurement

    expected = nframes * channels * sampwidth
    if len(raw) < expected:
        measurement["read"]["status"] = "truncated"
        measurement["read"]["error_code"] = "truncated_wav"
        measurement["read"]["error"] = f"expected {expected} bytes, got {len(raw)}"
        return measurement
    if nframes <= 0:
        measurement["read"]["status"] = "empty"
        measurement["read"]["error_code"] = "empty_audio"
        measurement["read"]["error"] = "WAV contains no samples"
        measurement["read"]["duration_s"] = 0.0
        return measurement

    data = np.frombuffer(raw[:expected], dtype="<i2").reshape(-1, channels)
    if channels == 1:
        mono_i16 = data.reshape(-1).astype(np.int16, copy=True)
    else:
        mixed = np.rint(data.astype(np.float64).mean(axis=1))
        mono_i16 = np.clip(mixed, -32768, 32767).astype(np.int16)
    pcm_header = (
        f"pcm-v1|sample_rate={framerate}|channels={channels}|sample_width={sampwidth}|"
    ).encode("ascii")
    pcm_sha = sha256_bytes(pcm_header + data.astype("<i2").tobytes())
    x = mono_i16.astype(np.float64) / 32768.0
    duration = round(len(x) / framerate, 6)

    peak_abs = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x * x)))
    dc_offset = float(np.mean(x))

    clipped_mask = np.abs(mono_i16.astype(np.int32)) >= CLIPPING_INT16_ABS
    clipped_samples = int(clipped_mask.sum())
    clipped_ratio = clipped_samples / len(mono_i16)
    clipped_runs: list[dict[str, Any]] = []
    longest_run = 0
    if clipped_samples:
        padded = np.concatenate(([False], clipped_mask, [False]))
        transitions = np.diff(padded.astype(np.int8))
        run_starts = np.flatnonzero(transitions == 1)
        run_ends = np.flatnonzero(transitions == -1)
        lengths = run_ends - run_starts
        longest_run = int(lengths.max()) if lengths.size else 0
        order = np.argsort(lengths)[::-1][:20]
        runs_unsorted = sorted(
            (
                {
                    "start_s": round(int(run_starts[i]) / framerate, 4),
                    "end_s": round(int(run_ends[i]) / framerate, 4),
                    "samples": int(lengths[i]),
                }
                for i in order
            ),
            key=lambda item: item["start_s"],
        )
        clipped_runs = runs_unsorted

    frame_ms = float(config["analysis"]["frame_ms"])
    frame_db = _frame_db(x, framerate, frame_ms)
    percentiles = np.percentile(np.asarray(frame_db, dtype=np.float64), [5, 50, 90])
    edge_window_s = float(config["analysis"]["edge_window_ms"]) / 1000.0
    edge_samples = max(1, int(round(edge_window_s * framerate)))
    first_edge = x[: min(edge_samples, len(x))]
    last_edge = x[-min(edge_samples, len(x)) :]
    first_edge_rms = db(float(np.sqrt(np.mean(first_edge * first_edge))))
    last_edge_rms = db(float(np.sqrt(np.mean(last_edge * last_edge))))

    lufs_value, lufs_status = _measure_lufs(audio_path, config, duration)
    impulse_candidates = _impulse_candidates(x, framerate, float(config["analysis"]["impulse_floor_delta"]))
    energy_jumps = _energy_jumps(
        frame_db,
        frame_ms,
        float(config["analysis"]["energy_jump_floor_db"]),
        float(config["analysis"]["energy_jump_min_level_dbfs"]),
    )
    spectral, fingerprint = _spectral_analysis(x, framerate, config)

    measurement["read"]["status"] = "ok"
    measurement["read"]["duration_s"] = duration
    measurement["read"]["pcm_sha256"] = pcm_sha
    measurement["metrics"] = {
        "duration_s": duration,
        "peak_abs": round(peak_abs, 6),
        "peak_dbfs": db(peak_abs),
        "rms_dbfs": db(rms),
        "dc_offset": rounded(dc_offset, 6),
        "clipped_samples": clipped_samples,
        "clipped_ratio": rounded(clipped_ratio, 8),
        "longest_clip_run": longest_run,
        "clipped_runs": clipped_runs,
        "lufs_integrated": lufs_value,
        "lufs_status": lufs_status,
        "frame_ms": frame_ms,
        "frame_rms_db": frame_db,
        "noise_floor_dbfs": rounded(float(percentiles[0]), 3),
        "frame_rms_p50_dbfs": rounded(float(percentiles[1]), 3),
        "frame_rms_p90_dbfs": rounded(float(percentiles[2]), 3),
        "edge_window_s": round(edge_window_s, 6),
        "edge_first_rms_dbfs": first_edge_rms,
        "edge_last_rms_dbfs": last_edge_rms,
        "first_sample_abs": round(float(abs(x[0])), 6),
        "last_sample_abs": round(float(abs(x[-1])), 6),
        "impulse_candidates": impulse_candidates,
        "energy_jump_candidates": energy_jumps,
        "spectral": spectral,
        "fingerprint": fingerprint,
    }
    return measurement


def _whole_span(duration: float | None) -> tuple[float, float]:
    if duration is None or not math.isfinite(duration) or duration <= 0:
        return 0.0, 0.0
    return 0.0, round(float(duration), 6)


def _clamp_interval(start: float, end: float, duration: float | None) -> tuple[float, float]:
    lo = max(0.0, start)
    hi = max(lo, end)
    if duration is not None and duration > 0:
        hi = min(hi, duration)
        lo = min(lo, hi)
    return round(lo, 6), round(hi, 6)


def leading_trailing_internal_silence(
    frame_db: list[float],
    frame_ms: float,
    duration: float,
    silence_dbfs: float,
) -> dict[str, Any]:
    frame_s = frame_ms / 1000.0
    count = len(frame_db)
    silent = [value <= silence_dbfs for value in frame_db]
    if count == 0:
        return {"leading_s": 0.0, "trailing_s": 0.0, "internal": [], "all_silent": False}
    leading_frames = 0
    while leading_frames < count and silent[leading_frames]:
        leading_frames += 1
    trailing_frames = 0
    while trailing_frames < count and silent[count - 1 - trailing_frames]:
        trailing_frames += 1
    if leading_frames >= count:
        return {"leading_s": round(duration, 6), "trailing_s": round(duration, 6), "internal": [], "all_silent": True}
    leading_s = min(duration, leading_frames * frame_s)
    trailing_s = min(duration, trailing_frames * frame_s)
    internal: list[dict[str, float]] = []
    index = leading_frames
    speech_end = count - trailing_frames
    while index < speech_end:
        if silent[index]:
            run_start = index
            while index < speech_end and silent[index]:
                index += 1
            start_s = run_start * frame_s
            end_s = min(duration, index * frame_s)
            internal.append({
                "start_s": round(start_s, 4),
                "end_s": round(end_s, 4),
                "duration_s": round(end_s - start_s, 4),
            })
        else:
            index += 1
    return {
        "leading_s": round(leading_s, 4),
        "trailing_s": round(trailing_s, 4),
        "internal": internal,
        "all_silent": False,
    }


def evaluate_technical(
    clip: dict[str, Any],
    measurement: dict[str, Any],
    thresholds: dict[str, float],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, str]]]:
    """Apply thresholds to a raw measurement; returns (check, flags, errors)."""
    metrics = empty_technical_metrics()
    flags: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    read = measurement.get("read") or {}
    status = read.get("status", "error")
    raw_metrics = measurement.get("metrics")
    fmt = read.get("format") or {}
    manifest_sha = clip.get("manifest_wav_sha256")
    actual_sha = clip.get("wav_sha256")
    hash_match = (manifest_sha == actual_sha) if manifest_sha is not None and actual_sha is not None else None
    metrics["hash_match"] = hash_match

    if fmt:
        metrics["sample_rate"] = fmt.get("sample_rate")
        metrics["channels"] = fmt.get("channels")
        metrics["sample_width_bytes"] = fmt.get("sample_width_bytes")
        metrics["format_ok"] = (
            fmt.get("sample_rate") == int(thresholds["expected_sample_rate"])
            and fmt.get("channels") == int(thresholds["expected_channels"])
            and fmt.get("sample_width_bytes") == int(thresholds["expected_sample_bits"]) // 8
        )
    if read.get("duration_s") is not None:
        metrics["duration_s"] = read.get("duration_s")
    else:
        metrics["duration_s"] = clip.get("duration_actual_s")

    error_messages = {
        "missing": ("audio_missing", "audio file is missing"),
        "error": ("audio_read_error", read.get("error") or "audio file could not be read"),
        "truncated": ("audio_truncated", read.get("error") or "WAV data is truncated"),
    }
    if status in error_messages:
        code, message = error_messages[status]
        errors.append(make_error(code, message, "technical"))
        return make_check("error", reason=message, metrics=metrics), flags, errors

    if status == "unsupported_format":
        errors.append(make_error("unsupported_format", read.get("error") or "unsupported WAV format", "technical"))

    duration_ref = metrics["duration_s"] if metrics["duration_s"] is not None else clip.get("duration_manifest_s")
    whole_start, whole_end = _whole_span(duration_ref)

    if hash_match is False:
        flags.append(make_flag(
            check="technical",
            code="checksum_mismatch",
            severity="high",
            start_s=whole_start,
            end_s=whole_end,
            metric="wav_sha256_matches",
            value=1.0,
            unit="mismatches",
            threshold_id="checksum_mismatch_allowed",
            threshold_value=float(thresholds["checksum_mismatch_allowed"]),
            reason="actual WAV SHA-256 differs from manifest wav_sha256",
            details={"manifest_sha256": manifest_sha, "actual_sha256": actual_sha},
        ))

    if fmt:
        sample_rate_actual = fmt.get("sample_rate")
        channels_actual = fmt.get("channels")
        width_actual = fmt.get("sample_width_bytes")
        if sample_rate_actual != int(thresholds["expected_sample_rate"]):
            flags.append(make_flag(
                check="technical",
                code="sample_rate_mismatch",
                severity="high",
                start_s=whole_start,
                end_s=whole_end,
                metric="sample_rate",
                value=float(sample_rate_actual) if isinstance(sample_rate_actual, (int, float)) else 0.0,
                unit="Hz",
                threshold_id="expected_sample_rate",
                threshold_value=float(thresholds["expected_sample_rate"]),
                reason=(
                    f"sample rate {sample_rate_actual} Hz != "
                    f"expected {int(thresholds['expected_sample_rate'])} Hz"
                ),
            ))
        if channels_actual != int(thresholds["expected_channels"]):
            flags.append(make_flag(
                check="technical",
                code="channels_mismatch",
                severity="high",
                start_s=whole_start,
                end_s=whole_end,
                metric="channels",
                value=float(channels_actual) if isinstance(channels_actual, (int, float)) else 0.0,
                unit="channels",
                threshold_id="expected_channels",
                threshold_value=float(thresholds["expected_channels"]),
                reason=f"channels {channels_actual} != expected {int(thresholds['expected_channels'])}",
            ))
        if width_actual != int(thresholds["expected_sample_bits"]) // 8:
            bits = int(width_actual or 0) * 8
            flags.append(make_flag(
                check="technical",
                code="sample_bits_mismatch",
                severity="high",
                start_s=whole_start,
                end_s=whole_end,
                metric="sample_bits",
                value=float(bits),
                unit="bits",
                threshold_id="expected_sample_bits",
                threshold_value=float(thresholds["expected_sample_bits"]),
                reason=f"sample width {bits} bits != expected {int(thresholds['expected_sample_bits'])} bits",
            ))

    manifest_duration = finite_float(clip.get("duration_manifest_s"))
    if manifest_duration is not None and metrics["duration_s"] is not None:
        diff = abs(float(metrics["duration_s"]) - manifest_duration)
        if diff > float(thresholds["duration_tolerance_s"]):
            flags.append(make_flag(
                check="technical",
                code="duration_mismatch",
                severity="medium",
                start_s=whole_start,
                end_s=whole_end,
                metric="duration_diff_s",
                value=diff,
                unit="s",
                threshold_id="duration_tolerance_s",
                threshold_value=float(thresholds["duration_tolerance_s"]),
                reason=(
                    f"decoded duration {metrics['duration_s']:.3f} s differs from manifest "
                    f"{manifest_duration:.3f} s by {diff:.3f} s"
                ),
                details={"duration_actual_s": metrics["duration_s"], "duration_manifest_s": manifest_duration},
            ))

    if status == "empty":
        if flags:
            return (
                make_check("suspect", reason="; ".join(item["code"] for item in flags), metrics=metrics),
                flags,
                errors,
            )
        return make_check("not_applicable", reason="empty_audio_no_samples", metrics=metrics), flags, errors

    if status == "unsupported_format" or raw_metrics is None:
        if status == "unsupported_format":
            return make_check("suspect", reason="unsupported WAV format", metrics=metrics), flags, errors
        errors.append(make_error("no_measurement", "technical measurement is unavailable", "technical"))
        return make_check("error", reason="technical measurement is unavailable", metrics=metrics), flags, errors

    metrics["decoded"] = True
    metrics["peak_dbfs"] = raw_metrics["peak_dbfs"]
    metrics["peak_abs"] = raw_metrics["peak_abs"]
    metrics["rms_dbfs"] = raw_metrics["rms_dbfs"]
    metrics["dc_offset"] = raw_metrics["dc_offset"]
    metrics["clipped_samples"] = raw_metrics["clipped_samples"]
    metrics["clipped_ratio"] = raw_metrics["clipped_ratio"]
    metrics["longest_clip_run"] = raw_metrics["longest_clip_run"]
    metrics["lufs_integrated"] = raw_metrics["lufs_integrated"]
    metrics["lufs_status"] = raw_metrics["lufs_status"]
    metrics["noise_floor_dbfs"] = raw_metrics["noise_floor_dbfs"]
    metrics["frame_rms_p50_dbfs"] = raw_metrics["frame_rms_p50_dbfs"]
    metrics["frame_rms_p90_dbfs"] = raw_metrics["frame_rms_p90_dbfs"]
    metrics["edge_first_rms_dbfs"] = raw_metrics["edge_first_rms_dbfs"]
    metrics["edge_last_rms_dbfs"] = raw_metrics["edge_last_rms_dbfs"]
    metrics["first_sample_abs"] = raw_metrics["first_sample_abs"]
    metrics["last_sample_abs"] = raw_metrics["last_sample_abs"]
    spectral = raw_metrics["spectral"]
    metrics["hf_ratio"] = spectral["hf_ratio"]
    metrics["spectral_flux_mean"] = spectral["mean_flux"]
    metrics["spectral_flux_max"] = spectral["max_flux"]
    metrics["impulse_candidate_count"] = len(raw_metrics["impulse_candidates"])

    duration = float(raw_metrics["duration_s"])
    peak_dbfs = float(raw_metrics["peak_dbfs"])
    is_silent = peak_dbfs <= float(thresholds["silent_peak_dbfs"])

    if is_silent:
        flags.append(make_flag(
            check="technical",
            code="silent_clip",
            severity="high",
            start_s=whole_start,
            end_s=whole_end,
            metric="peak_dbfs",
            value=peak_dbfs,
            unit="dBFS",
            threshold_id="silent_peak_dbfs",
            threshold_value=float(thresholds["silent_peak_dbfs"]),
            reason=f"peak {peak_dbfs:.1f} dBFS is at or below silence floor",
        ))
    else:
        if peak_dbfs < float(thresholds["low_peak_dbfs"]):
            flags.append(make_flag(
                check="technical",
                code="low_peak",
                severity="medium",
                start_s=whole_start,
                end_s=whole_end,
                metric="peak_dbfs",
                value=peak_dbfs,
                unit="dBFS",
                threshold_id="low_peak_dbfs",
                threshold_value=float(thresholds["low_peak_dbfs"]),
                reason=f"peak level {peak_dbfs:.1f} dBFS is below {float(thresholds['low_peak_dbfs']):.1f} dBFS",
            ))
        if float(raw_metrics["rms_dbfs"]) < float(thresholds["low_rms_dbfs"]):
            flags.append(make_flag(
                check="technical",
                code="low_rms",
                severity="medium",
                start_s=whole_start,
                end_s=whole_end,
                metric="rms_dbfs",
                value=float(raw_metrics["rms_dbfs"]),
                unit="dBFS",
                threshold_id="low_rms_dbfs",
                threshold_value=float(thresholds["low_rms_dbfs"]),
                reason=f"RMS {raw_metrics['rms_dbfs']:.1f} dBFS is below {float(thresholds['low_rms_dbfs']):.1f} dBFS",
            ))

    clipped_ratio = float(raw_metrics["clipped_ratio"])
    longest_run = int(raw_metrics["longest_clip_run"])
    if clipped_ratio > float(thresholds["clipping_ratio"]) or longest_run >= int(thresholds["clipping_run_samples"]):
        runs = raw_metrics.get("clipped_runs") or []
        longest = max(runs, key=lambda item: item["samples"]) if runs else None
        if longest is not None:
            start_s = float(longest["start_s"])
            end_s = float(longest["end_s"])
        else:
            start_s, end_s = whole_start, whole_end
        if clipped_ratio > float(thresholds["clipping_ratio"]):
            primary_metric = "clipped_ratio"
            primary_value = clipped_ratio
            primary_unit = "ratio"
            threshold_id = "clipping_ratio"
            threshold_value = float(thresholds["clipping_ratio"])
        else:
            primary_metric = "longest_clip_run"
            primary_value = float(longest_run)
            primary_unit = "samples"
            threshold_id = "clipping_run_samples"
            threshold_value = float(thresholds["clipping_run_samples"])
        flags.append(make_flag(
            check="technical",
            code="clipping",
            severity="high" if clipped_ratio > 0.01 or longest_run >= 10 else "medium",
            start_s=start_s,
            end_s=end_s,
            metric=primary_metric,
            value=primary_value,
            unit=primary_unit,
            threshold_id=threshold_id,
            threshold_value=threshold_value,
            reason=f"clipping: ratio={clipped_ratio:.4f}, longest run={longest_run} samples",
            details={
                "clipped_samples": raw_metrics["clipped_samples"],
                "clipped_ratio": clipped_ratio,
                "longest_clip_run": longest_run,
            },
        ))

    if abs(float(raw_metrics["dc_offset"])) > float(thresholds["dc_offset_abs"]):
        flags.append(make_flag(
            check="technical",
            code="dc_offset",
            severity="medium",
            start_s=whole_start,
            end_s=whole_end,
            metric="dc_offset",
            value=float(raw_metrics["dc_offset"]),
            unit="full_scale",
            threshold_id="dc_offset_abs",
            threshold_value=float(thresholds["dc_offset_abs"]),
            reason=f"DC offset {raw_metrics['dc_offset']:.4f} exceeds {float(thresholds['dc_offset_abs']):.4f}",
        ))

    lufs = raw_metrics["lufs_integrated"]
    if lufs is not None and not is_silent:
        if lufs < float(thresholds["lufs_low"]):
            flags.append(make_flag(
                check="technical",
                code="loudness_low",
                severity="medium",
                start_s=whole_start,
                end_s=whole_end,
                metric="lufs_integrated",
                value=float(lufs),
                unit="LUFS",
                threshold_id="lufs_low",
                threshold_value=float(thresholds["lufs_low"]),
                reason=f"integrated loudness {lufs:.1f} LUFS below {float(thresholds['lufs_low']):.1f} LUFS",
            ))
        elif lufs > float(thresholds["lufs_high"]):
            flags.append(make_flag(
                check="technical",
                code="loudness_high",
                severity="low",
                start_s=whole_start,
                end_s=whole_end,
                metric="lufs_integrated",
                value=float(lufs),
                unit="LUFS",
                threshold_id="lufs_high",
                threshold_value=float(thresholds["lufs_high"]),
                reason=f"integrated loudness {lufs:.1f} LUFS above {float(thresholds['lufs_high']):.1f} LUFS",
            ))

    frame_db = raw_metrics["frame_rms_db"]
    frame_ms = float(raw_metrics["frame_ms"])
    silence = leading_trailing_internal_silence(
        frame_db, frame_ms, duration, float(thresholds["silence_frame_dbfs"])
    )
    metrics["leading_silence_s"] = silence["leading_s"]
    metrics["trailing_silence_s"] = silence["trailing_s"]
    metrics["longest_internal_silence_s"] = max(
        (gap["duration_s"] for gap in silence["internal"]), default=0.0
    )

    if not is_silent:
        if silence["leading_s"] > float(thresholds["leading_silence_s"]):
            flags.append(make_flag(
                check="technical",
                code="long_leading_silence",
                severity="low",
                start_s=0.0,
                end_s=silence["leading_s"],
                metric="leading_silence_s",
                value=silence["leading_s"],
                unit="s",
                threshold_id="leading_silence_s",
                threshold_value=float(thresholds["leading_silence_s"]),
                reason=(
                    f"leading silence {silence['leading_s']:.2f} s exceeds "
                    f"{float(thresholds['leading_silence_s']):.2f} s"
                ),
            ))
        if silence["trailing_s"] > float(thresholds["trailing_silence_s"]):
            start_s = max(0.0, duration - silence["trailing_s"])
            flags.append(make_flag(
                check="technical",
                code="long_trailing_silence",
                severity="low",
                start_s=start_s,
                end_s=duration,
                metric="trailing_silence_s",
                value=silence["trailing_s"],
                unit="s",
                threshold_id="trailing_silence_s",
                threshold_value=float(thresholds["trailing_silence_s"]),
                reason=(
                    f"trailing silence {silence['trailing_s']:.2f} s exceeds "
                    f"{float(thresholds['trailing_silence_s']):.2f} s"
                ),
            ))
        long_gaps = [gap for gap in silence["internal"] if gap["duration_s"] > float(thresholds["internal_silence_s"])]
        for gap in long_gaps[:10]:
            flags.append(make_flag(
                check="technical",
                code="long_internal_silence",
                severity="low",
                start_s=gap["start_s"],
                end_s=gap["end_s"],
                metric="internal_silence_s",
                value=gap["duration_s"],
                unit="s",
                threshold_id="internal_silence_s",
                threshold_value=float(thresholds["internal_silence_s"]),
                reason=(
                    f"internal silence {gap['duration_s']:.2f} s at {gap['start_s']:.2f}-{gap['end_s']:.2f} s "
                    f"exceeds {float(thresholds['internal_silence_s']):.2f} s"
                ),
            ))

        noise_floor = float(raw_metrics["noise_floor_dbfs"])
        if noise_floor > float(thresholds["noise_floor_dbfs"]):
            flags.append(make_flag(
                check="technical",
                code="high_noise_floor",
                severity="medium",
                start_s=whole_start,
                end_s=whole_end,
                metric="noise_floor_dbfs",
                value=noise_floor,
                unit="dBFS",
                threshold_id="noise_floor_dbfs",
                threshold_value=float(thresholds["noise_floor_dbfs"]),
                reason=(
                    f"noise floor estimate {noise_floor:.1f} dBFS above "
                    f"{float(thresholds['noise_floor_dbfs']):.1f} dBFS"
                ),
            ))

        edge_window_s = float(raw_metrics.get("edge_window_s", 0.02))
        if float(raw_metrics["edge_first_rms_dbfs"]) > float(thresholds["edge_loud_dbfs"]):
            start_s, end_s = _clamp_interval(0.0, edge_window_s, duration)
            flags.append(make_flag(
                check="technical",
                code="abrupt_start",
                severity="medium",
                start_s=start_s,
                end_s=end_s,
                metric="edge_first_rms_dbfs",
                value=float(raw_metrics["edge_first_rms_dbfs"]),
                unit="dBFS",
                threshold_id="edge_loud_dbfs",
                threshold_value=float(thresholds["edge_loud_dbfs"]),
                reason=(
                    f"first {edge_window_s * 1000:.0f} ms RMS {raw_metrics['edge_first_rms_dbfs']:.1f} dBFS is loud; "
                    "possible cut at start"
                ),
                details={"first_sample_abs": raw_metrics["first_sample_abs"]},
            ))
        if float(raw_metrics["edge_last_rms_dbfs"]) > float(thresholds["edge_loud_dbfs"]):
            start_s, end_s = _clamp_interval(duration - edge_window_s, duration, duration)
            flags.append(make_flag(
                check="technical",
                code="abrupt_end",
                severity="medium",
                start_s=start_s,
                end_s=end_s,
                metric="edge_last_rms_dbfs",
                value=float(raw_metrics["edge_last_rms_dbfs"]),
                unit="dBFS",
                threshold_id="edge_loud_dbfs",
                threshold_value=float(thresholds["edge_loud_dbfs"]),
                reason=(
                    f"last {edge_window_s * 1000:.0f} ms RMS {raw_metrics['edge_last_rms_dbfs']:.1f} dBFS is loud; "
                    "possible cut at end"
                ),
                details={"last_sample_abs": raw_metrics["last_sample_abs"]},
            ))

    half_impulse = float(thresholds["impulse_half_width_ms"]) / 1000.0
    flagged_impulses = [
        item
        for item in raw_metrics["impulse_candidates"]
        if float(item["delta"]) >= float(thresholds["impulse_delta"])
        and float(item["local_ratio"]) >= float(thresholds["impulse_ratio"])
    ]
    metrics["flagged_impulse_count"] = len(flagged_impulses)
    for item in flagged_impulses[:10]:
        t = float(item["time_s"])
        start_s, end_s = _clamp_interval(t - half_impulse, t + half_impulse, duration)
        flags.append(make_flag(
            check="technical",
            code="impulse_click",
            severity="high" if float(item["delta"]) >= 0.7 else "medium",
            start_s=start_s,
            end_s=end_s,
            metric="impulse_delta",
            value=float(item["delta"]),
            unit="amplitude",
            threshold_id="impulse_delta",
            threshold_value=float(thresholds["impulse_delta"]),
            reason=(
                f"isolated derivative spike {item['delta']:.2f} at {t:.3f} s "
                f"(local ratio {item['local_ratio']:.1f}x); confirm by listening (plosives can trigger)"
            ),
            candidate_defect="B",
            details={"local_ratio": item["local_ratio"], "time_s": t},
        ))

    for item in raw_metrics["energy_jump_candidates"]:
        if abs(float(item["jump_db"])) < float(thresholds["energy_jump_db"]):
            continue
        if min(float(item["before_dbfs"]), float(item["after_dbfs"])) <= float(thresholds["silence_frame_dbfs"]):
            continue
        t = float(item["time_s"])
        start_s, end_s = _clamp_interval(t - 0.01, t + 0.01, duration)
        flags.append(make_flag(
            check="technical",
            code="energy_discontinuity",
            severity="medium",
            start_s=start_s,
            end_s=end_s,
            metric="energy_jump_db",
            value=abs(float(item["jump_db"])),
            unit="dB",
            threshold_id="energy_jump_db",
            threshold_value=float(thresholds["energy_jump_db"]),
            reason=(
                f"frame energy jump {item['before_dbfs']:.1f} -> {item['after_dbfs']:.1f} dBFS "
                f"at {t:.3f} s"
            ),
            candidate_defect="B",
            details={"before_dbfs": item["before_dbfs"], "after_dbfs": item["after_dbfs"], "time_s": t},
        ))

    half_spectral = float(thresholds["spectral_half_width_ms"]) / 1000.0
    for item in spectral["peak_candidates"]:
        if float(item["z"]) < float(thresholds["spectral_peak_z"]):
            continue
        if float(item["flux"]) < float(thresholds["spectral_flux_min"]):
            continue
        t = float(item["time_s"])
        start_s, end_s = _clamp_interval(t - half_spectral, t + half_spectral, duration)
        flags.append(make_flag(
            check="technical",
            code="spectral_change",
            severity="medium",
            start_s=start_s,
            end_s=end_s,
            metric="spectral_flux_z",
            value=float(item["z"]),
            unit="z",
            threshold_id="spectral_peak_z",
            threshold_value=float(thresholds["spectral_peak_z"]),
            reason=(
                f"spectral structure change at {t:.3f} s (flux {item['flux']:.2f}, z {item['z']:.1f}); "
                "hypothesis only, confirm by listening"
            ),
            candidate_defect="A",
            details={"flux": item["flux"], "time_s": t},
        ))

    if float(spectral["hf_ratio"]) > float(thresholds["hf_ratio_suspect"]):
        flags.append(make_flag(
            check="technical",
            code="high_frequency_excess",
            severity="low",
            start_s=whole_start,
            end_s=whole_end,
            metric="hf_ratio",
            value=float(spectral["hf_ratio"]),
            unit="ratio",
            threshold_id="hf_ratio_suspect",
            threshold_value=float(thresholds["hf_ratio_suspect"]),
            reason=(
                f"high-frequency energy ratio {spectral['hf_ratio']:.2f} exceeds "
                f"{float(thresholds['hf_ratio_suspect']):.2f}"
            ),
        ))

    if flags:
        return make_check("suspect", reason="; ".join(item["code"] for item in flags), metrics=metrics), flags, errors
    return make_check("ok", reason=None, metrics=metrics), flags, errors
