"""Audio/text duplicate detection: exact file, exact PCM, near-audio and text duplicates."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mita.audit.checks.technical import read_wav_samples_float
from mita.audit.schema import (
    append_flag,
    make_check,
    make_flag,
    normalize_text_key,
)


def _duration(clip: dict[str, Any]) -> float:
    for key in ("duration_actual_s", "duration_manifest_s"):
        value = clip.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return float(value)
    return 0.0


def _empty_duplicate_metrics() -> dict[str, Any]:
    return {
        "audio_hashed": False,
        "audio_decoded": False,
        "exact_file_duplicate": None,
        "exact_pcm_duplicate": None,
        "exact_file_group_size": None,
        "exact_pcm_group_size": None,
        "near_duplicate_count": None,
        "text_duplicate": False,
        "phrase_id_duplicate": False,
        "text_group_size": 1,
        "phrase_id_group_size": 1,
    }


def _append_duplicate_flag(clip: dict[str, Any], **fields: Any) -> dict[str, Any]:
    return append_flag(clip, make_flag(check="duplicates", **fields))


def _downsample_antialias(samples: np.ndarray, stride: int) -> np.ndarray:
    """Block-average decimation; acts as a crude low-pass filter before striding."""
    if stride <= 1 or len(samples) < stride:
        return samples
    usable = (len(samples) // stride) * stride
    return samples[:usable].reshape(-1, stride).mean(axis=1)


def confirm_near_duplicate(
    path_a: Path,
    path_b: Path,
    *,
    max_lag_s: float,
    min_overlap_fraction: float = 0.5,
    min_duration_s: float = 0.25,
    target_rate_hz: float = 2000.0,
) -> tuple[float, float] | None:
    """Normalized cross-correlation with allowed shift; returns (max_corr, lag_s) or None.

    Only lags that keep at least ``min_overlap_fraction`` of the shorter clip
    overlapping are evaluated, and clips shorter than ``min_duration_s`` are
    never treated as near duplicates (exact duplicates are handled separately).
    """
    try:
        xa, sr_a = read_wav_samples_float(path_a)
        xb, sr_b = read_wav_samples_float(path_b)
    except (OSError, ValueError):
        return None
    if sr_a != sr_b or len(xa) == 0 or len(xb) == 0:
        return None
    if min(len(xa), len(xb)) / sr_a < min_duration_s:
        return None
    overlap_fraction = min(max(float(min_overlap_fraction), 0.0), 1.0)
    stride = max(1, int(round(sr_a / target_rate_hz)))
    a = _downsample_antialias(xa, stride)
    b = _downsample_antialias(xb, stride)
    if len(a) < 2 or len(b) < 2:
        return None
    a = a - float(np.mean(a))
    b = b - float(np.mean(b))
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a < 1e-9 or norm_b < 1e-9:
        return None
    a = a / norm_a
    b = b / norm_b
    min_len = min(len(a), len(b))
    min_overlap = max(1, int(math.ceil(min_len * overlap_fraction)))
    max_lag = int(round(max_lag_s * sr_a / stride))
    max_lag = min(max_lag, max(0, min_len - min_overlap))
    best = -1.0
    best_lag = 0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            n = min(len(a) - lag, len(b))
            if n < min_overlap or n <= 0:
                continue
            x = a[lag : lag + n]
            y = b[:n]
        else:
            shift = -lag
            n = min(len(a), len(b) - shift)
            if n < min_overlap or n <= 0:
                continue
            x = a[:n]
            y = b[shift : shift + n]
        denom = float(np.linalg.norm(x) * np.linalg.norm(y))
        if denom < 1e-12:
            continue
        corr = float(np.dot(x, y) / denom)
        if corr > best:
            best = corr
            best_lag = lag
    if best < 0:
        return None
    return round(best, 6), round(best_lag * stride / sr_a, 4)


def _groups_by(clips: list[dict[str, Any]], key_fn: Any) -> dict[Any, list[dict[str, Any]]]:
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for clip in clips:
        key = key_fn(clip)
        if key is not None:
            groups[key].append(clip)
    return groups


def evaluate_duplicates(
    clips: list[dict[str, Any]],
    measurements_by_clip: dict[str, dict[str, Any]],
    audio_paths: dict[str, Path | None],
    thresholds: dict[str, float],
    config: dict[str, Any],
) -> None:
    """Detect duplicates and attach flags/metrics in place."""
    metrics_by_clip: dict[str, dict[str, Any]] = {}
    for clip in clips:
        clip_id = clip["clip_id"]
        metrics = _empty_duplicate_metrics()
        clip["checks"]["duplicates"] = make_check("ok", None, metrics)
        metrics_by_clip[clip_id] = metrics
        measurement = measurements_by_clip.get(clip_id)
        actual_sha = clip.get("wav_sha256")
        metrics["audio_hashed"] = bool(actual_sha)
        read = (measurement or {}).get("read") or {}
        decoded = read.get("status") == "ok" and measurement is not None and measurement.get("metrics") is not None
        metrics["audio_decoded"] = bool(decoded)
        if actual_sha:
            metrics["exact_file_duplicate"] = False
            metrics["exact_file_group_size"] = 1
        if decoded:
            metrics["exact_pcm_duplicate"] = False
            metrics["exact_pcm_group_size"] = 1
            metrics["near_duplicate_count"] = 0

    # --- exact file duplicates (same WAV bytes) ---
    file_groups = {
        sha: members
        for sha, members in _groups_by(clips, lambda clip: clip.get("wav_sha256")).items()
        if len(members) > 1
    }
    for members in file_groups.values():
        splits = sorted({str(member.get("split")) for member in members})
        cross_split = len(splits) > 1
        ids = sorted(member["clip_id"] for member in members)
        for clip in members:
            clip_metrics = metrics_by_clip[clip["clip_id"]]
            clip_metrics["exact_file_duplicate"] = True
            clip_metrics["exact_file_group_size"] = len(members)
            duration = _duration(clip)
            _append_duplicate_flag(
                clip,
                code="duplicate_exact_file",
                severity="high" if cross_split else "medium",
                start_s=0.0,
                end_s=duration,
                metric="group_size",
                value=float(len(members)),
                unit="clips",
                reason=(
                    f"identical WAV file bytes in {len(members)} clips"
                    + (" (spans splits)" if cross_split else "")
                ),
                details={
                    "related_clip_ids": [other for other in ids if other != clip["clip_id"]],
                    "splits": splits,
                    "cross_split": cross_split,
                },
            )
    # --- exact decoded PCM duplicates ---
    pcm_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for clip in clips:
        measurement = measurements_by_clip.get(clip["clip_id"]) or {}
        pcm_sha = (measurement.get("read") or {}).get("pcm_sha256")
        if pcm_sha:
            pcm_groups[pcm_sha].append(clip)
    for members in pcm_groups.values():
        if len(members) <= 1:
            continue
        ids = sorted(member["clip_id"] for member in members)
        file_hashes = {member.get("wav_sha256") for member in members}
        splits = sorted({str(member.get("split")) for member in members})
        cross_split = len(splits) > 1
        for clip in members:
            clip_metrics = metrics_by_clip[clip["clip_id"]]
            clip_metrics["exact_pcm_duplicate"] = True
            clip_metrics["exact_pcm_group_size"] = len(members)
            if len(file_hashes) <= 1:
                # Same file bytes: already reported as duplicate_exact_file.
                continue
            _append_duplicate_flag(
                clip,
                code="duplicate_exact_pcm",
                severity="high" if cross_split else "medium",
                start_s=0.0,
                end_s=_duration(clip),
                metric="group_size",
                value=float(len(members)),
                unit="clips",
                reason=(
                    f"decoded PCM samples identical in {len(members)} clips with different WAV containers"
                    + (" (spans splits)" if cross_split else "")
                ),
                details={
                    "related_clip_ids": [other for other in ids if other != clip["clip_id"]],
                    "splits": splits,
                    "cross_split": cross_split,
                },
            )

    # --- near duplicates: compact fingerprint gate + shifted correlation confirmation ---
    fp_threshold = float(thresholds["near_fingerprint_similarity"])
    duration_ratio_max = float(thresholds["near_duration_ratio_max"])
    max_lag_s = float(thresholds["near_max_lag_s"])
    corr_threshold = float(thresholds["near_corr_confirm"])
    near_min_duration_s = float(thresholds["near_min_duration_s"])
    near_min_overlap_fraction = float(thresholds["near_min_overlap_fraction"])

    analysis = config["analysis"]
    time_bins = max(1, int(analysis["fingerprint_time_bins"]))
    freq_bins = max(1, int(analysis["fingerprint_freq_bins"]))
    candidates_info: list[dict[str, Any]] = []
    for clip in clips:
        clip_id = clip["clip_id"]
        if not metrics_by_clip[clip_id]["audio_decoded"]:
            continue
        measurement = measurements_by_clip.get(clip_id) or {}
        raw_metrics = measurement.get("metrics") or {}
        fingerprint = raw_metrics.get("fingerprint")
        duration = raw_metrics.get("duration_s") or _duration(clip)
        path = audio_paths.get(clip_id)
        if not fingerprint or not duration or duration <= 0 or path is None:
            continue
        if duration < near_min_duration_s:
            continue
        vector = np.asarray(fingerprint, dtype=np.float64)
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-9:
            continue
        if vector.size == time_bins * freq_bins:
            grid = vector.reshape(time_bins, freq_bins)
        else:
            grid = vector.reshape(1, -1)
        candidates_info.append({
            "clip": clip,
            "vector": vector / norm,
            "grid": grid,
            "duration": float(duration),
            "pcm_sha": (measurement.get("read") or {}).get("pcm_sha256"),
            "file_sha": clip.get("wav_sha256"),
            "path": path,
        })

    candidate_pairs: list[tuple[float, int, int]] = []
    if len(candidates_info) > 1:
        grids = [item["grid"] for item in candidates_info]
        if all(grid.ndim == 2 and grid.shape[0] > 1 for grid in grids) and len({grid.shape for grid in grids}) == 1:
            stacked = np.stack(grids)
            smoothed = 0.25 * np.roll(stacked, 1, axis=1) + 0.5 * stacked + 0.25 * np.roll(stacked, -1, axis=1)
            flat = smoothed.reshape(len(grids), -1)
            norms = np.linalg.norm(flat, axis=1, keepdims=True)
            flat = np.divide(flat, norms, out=np.zeros_like(flat), where=norms > 1e-12)
            time_bins_count = stacked.shape[1]
            max_shift = max(1, time_bins_count // 3)
            similarity = np.full((len(grids), len(grids)), -1.0)
            for shift in range(-max_shift, max_shift + 1):
                rolled = np.roll(flat.reshape(stacked.shape), shift, axis=1).reshape(len(grids), -1)
                similarity = np.maximum(similarity, flat @ rolled.T)
        else:
            matrix = np.stack([item["vector"] for item in candidates_info])
            similarity = matrix @ matrix.T
        count = len(candidates_info)
        for i in range(count):
            for j in range(i + 1, count):
                sim = float(similarity[i, j])
                if sim < fp_threshold:
                    continue
                left = candidates_info[i]
                right = candidates_info[j]
                if left["pcm_sha"] and left["pcm_sha"] == right["pcm_sha"]:
                    continue
                if left["file_sha"] and left["file_sha"] == right["file_sha"]:
                    continue
                max_duration = max(left["duration"], right["duration"])
                ratio = abs(left["duration"] - right["duration"]) / max_duration if max_duration > 0 else 1.0
                if ratio > duration_ratio_max:
                    continue
                candidate_pairs.append((sim, i, j))
    candidate_pairs.sort(reverse=True)

    for sim, i, j in candidate_pairs:
        left = candidates_info[i]
        right = candidates_info[j]
        confirmed = confirm_near_duplicate(
            left["path"],
            right["path"],
            max_lag_s=max_lag_s,
            min_overlap_fraction=near_min_overlap_fraction,
            min_duration_s=near_min_duration_s,
        )
        if confirmed is None:
            continue
        corr, lag_s = confirmed
        if corr < corr_threshold:
            continue
        clip_a = left["clip"]
        clip_b = right["clip"]
        cross_split = clip_a.get("split") != clip_b.get("split")
        for clip, other in ((clip_a, clip_b), (clip_b, clip_a)):
            clip_metrics = metrics_by_clip[clip["clip_id"]]
            if clip_metrics["near_duplicate_count"] is None:
                clip_metrics["near_duplicate_count"] = 0
            clip_metrics["near_duplicate_count"] += 1
            _append_duplicate_flag(
                clip,
                code="duplicate_near",
                severity="medium",
                start_s=0.0,
                end_s=_duration(clip),
                metric="corr_max",
                value=corr,
                unit="correlation",
                threshold_id="near_corr_confirm",
                threshold_value=corr_threshold,
                reason=(
                    f"near duplicate of {other['clip_id']}: fingerprint cosine {sim:.5f}, "
                    f"shifted correlation {corr:.4f} at lag {lag_s:+.3f} s"
                    + (" (spans splits)" if cross_split else "")
                ),
                details={
                    "related_clip_id": other["clip_id"],
                    "related_clip_ids": [other["clip_id"]],
                    "fingerprint_similarity": round(sim, 6),
                    "correlation": corr,
                    "lag_s": lag_s,
                    "cross_split": cross_split,
                },
            )

    # --- text duplicates (separate from audio) ---
    text_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for clip in clips:
        text = clip.get("text")
        if isinstance(text, str) and text.strip():
            text_groups[normalize_text_key(text)].append(clip)
    for members in text_groups.values():
        if len(members) <= 1:
            continue
        ids = sorted(member["clip_id"] for member in members)
        splits = sorted({str(member.get("split")) for member in members})
        cross_split = len(splits) > 1
        for clip in members:
            clip_metrics = metrics_by_clip[clip["clip_id"]]
            clip_metrics["text_duplicate"] = True
            clip_metrics["text_group_size"] = len(members)
            _append_duplicate_flag(
                clip,
                code="duplicate_text",
                severity="low",
                start_s=0.0,
                end_s=_duration(clip),
                metric="group_size",
                value=float(len(members)),
                unit="clips",
                reason=(
                    f"normalized text repeats in {len(members)} clips"
                    + (" (spans splits)" if cross_split else "")
                ),
                details={
                    "related_clip_ids": [other for other in ids if other != clip["clip_id"]],
                    "splits": splits,
                    "cross_split": cross_split,
                },
            )

    # --- phrase_id duplicates ---
    phrase_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for clip in clips:
        phrase_id = clip.get("phrase_id")
        if isinstance(phrase_id, str) and phrase_id:
            phrase_groups[phrase_id].append(clip)
    for phrase_id, members in phrase_groups.items():
        if len(members) <= 1:
            continue
        ids = sorted(member["clip_id"] for member in members)
        for clip in members:
            clip_metrics = metrics_by_clip[clip["clip_id"]]
            clip_metrics["phrase_id_duplicate"] = True
            clip_metrics["phrase_id_group_size"] = len(members)
            _append_duplicate_flag(
                clip,
                code="duplicate_phrase_id",
                severity="low",
                start_s=0.0,
                end_s=_duration(clip),
                metric="group_size",
                value=float(len(members)),
                unit="clips",
                reason=f"phrase_id {phrase_id!r} appears in {len(members)} clips (multiple takes)",
                details={
                    "phrase_id": phrase_id,
                    "related_clip_ids": [other for other in ids if other != clip["clip_id"]],
                    "takes": sorted({str(member.get("take")) for member in members}),
                },
            )

    for clip in clips:
        clip_id = clip["clip_id"]
        check = clip["checks"]["duplicates"]
        clip_metrics = metrics_by_clip[clip_id]
        check_flags = [flag for flag in clip.get("flags", []) if flag["check"] == "duplicates"]
        if check_flags:
            check["status"] = "suspect"
            check["reason"] = "; ".join(flag["code"] for flag in check_flags)
            continue
        if not clip_metrics["audio_decoded"]:
            measurement = measurements_by_clip.get(clip_id) or {}
            read_status = (measurement.get("read") or {}).get("status")
            if read_status == "missing":
                check["status"] = "not_applicable"
                check["reason"] = "audio_missing"
            elif read_status == "empty":
                check["status"] = "not_applicable"
                check["reason"] = "audio_not_decoded"
            else:
                check["status"] = "error"
                check["reason"] = "audio_not_decoded"
            continue
        check["status"] = "ok"
        check["reason"] = None
