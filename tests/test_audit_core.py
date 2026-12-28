"""Offline core tests for mita.audit (synthetic WAV/manifests only)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import socket
import subprocess
import sys
import types
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mita.audit import artifacts, config, derive, inventory, pipeline
from mita.audit.checks import duplicates as duplicate_checks
from mita.audit.checks import technical
from mita.audit.checks import text as text_checks
from mita.audit.review.decisions import DecisionJournal

SR = 22050
ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
#  Synthetic helpers
# --------------------------------------------------------------------------- #

def _tone(
    duration_s: float = 0.6,
    *,
    freq: float = 220.0,
    amp: float = 0.3,
    lead_s: float = 0.05,
    tail_s: float = 0.05,
    fade_s: float = 0.05,
    phase: float = 0.0,
) -> np.ndarray:
    n = int(round(duration_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    sig = amp * np.sin(2.0 * math.pi * freq * t + phase) * (0.75 + 0.25 * np.sin(2.0 * math.pi * 3.0 * t))
    fade = int(round(fade_s * SR))
    if fade > 1 and len(sig) > 2 * fade:
        sig[:fade] *= np.linspace(0.0, 1.0, fade)
        sig[-fade:] *= np.linspace(1.0, 0.0, fade)
    lead = np.zeros(int(round(lead_s * SR)))
    tail = np.zeros(int(round(tail_s * SR)))
    return np.concatenate([lead, sig, tail])


def _wav_bytes(samples: np.ndarray) -> bytes:
    ints = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        wav.writeframes(ints.tobytes())
    return buffer.getvalue()


def _wav_bytes_custom(samples: np.ndarray, *, sr: int = SR, channels: int = 1) -> bytes:
    ints = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2")
    if channels > 1:
        ints = np.repeat(ints[:, None], channels, axis=1).reshape(-1)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(ints.tobytes())
    return buffer.getvalue()


def _short_signal(duration_s: float, freq: float) -> np.ndarray:
    n = int(round(duration_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    sig = 0.3 * np.sin(2.0 * math.pi * freq * t)
    fade = max(1, int(0.005 * SR))
    sig[:fade] *= np.linspace(0.0, 1.0, fade)
    sig[-fade:] *= np.linspace(1.0, 0.0, fade)
    return sig


def _empty_wav_bytes() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        wav.writeframes(b"")
    return buffer.getvalue()


def _write_wav(path: Path, samples: np.ndarray) -> bytes:
    data = _wav_bytes(samples)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def _build_dataset(
    tmp_path: Path,
    entries: list[dict[str, Any]],
    *,
    dataset_name: str = "dataset",
) -> dict[str, Any]:
    dataset_dir = tmp_path / dataset_name
    audio_dir = dataset_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        clip_id = entry["clip_id"]
        audio_rel = entry.get("audio", f"audio/{clip_id}.wav")
        path = dataset_dir / audio_rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if "wav_bytes" in entry:
            data = entry["wav_bytes"]
            if entry.get("truncate_to"):
                data = data[: int(entry["truncate_to"])]
            path.write_bytes(data)
            raw = data
            duration = entry.get("duration_s")
        elif entry.get("missing"):
            raw = None
            duration = entry.get("duration_s", 0.5)
        else:
            samples = entry.get("samples")
            if samples is None:
                samples = _tone(0.5, freq=220.0 + 37.0 * index)
            raw = _write_wav(path, samples)
            duration = entry.get("duration_s", round(len(samples) / SR, 6))
        sha = hashlib.sha256(raw).hexdigest() if raw is not None else "0" * 64
        row = {
            "clip_id": clip_id,
            "phrase_id": entry.get("phrase_id", f"{clip_id}_phrase"),
            "take": entry.get("take", 1),
            "split": entry.get("split", "train"),
            "pool": entry.get("pool", "short"),
            "source": entry.get("source", "teacher"),
            "text": entry.get("text", f"Текст {clip_id}."),
            "audio": audio_rel,
            "duration_s": duration,
            "sample_rate": SR,
            "wav_sha256": sha,
        }
        row.update(entry.get("manifest_overrides", {}))
        rows.append(row)
    manifest = dataset_dir / "manifest.jsonl"
    manifest.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return {"dataset_dir": dataset_dir, "audio_dir": audio_dir, "manifest": manifest, "rows": rows}


def _overrides(
    *,
    thresholds: dict[str, Any] | None = None,
    analysis: dict[str, Any] | None = None,
    review: dict[str, Any] | None = None,
    checks: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged_analysis = {"lufs_enabled": False}
    merged_analysis.update(analysis or {})
    result: dict[str, Any] = {"analysis": merged_analysis}
    if thresholds:
        result["thresholds"] = thresholds
    if review:
        result["review"] = review
    if checks:
        result["checks"] = checks
    return result


def _scan(
    dataset: dict[str, Any],
    runs_dir: Path,
    *,
    run_id: str | None = None,
    reuse: str | None = None,
    thresholds: dict[str, Any] | None = None,
    analysis: dict[str, Any] | None = None,
    review: dict[str, Any] | None = None,
    checks: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return pipeline.run_scan(
        manifest_override=dataset["manifest"],
        runs_dir_override=runs_dir,
        overrides=_overrides(
            thresholds=thresholds,
            analysis=analysis,
            review=review,
            checks=checks,
        ),
        run_id=run_id,
        reuse_run_id=reuse,
    )


def _clips(run_dir: Path) -> list[dict[str, Any]]:
    return artifacts.read_jsonl(run_dir / "clips.jsonl")


def _by_id(clips: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {clip["clip_id"]: clip for clip in clips}


def _codes(clip: dict[str, Any]) -> list[str]:
    return [flag["code"] for flag in clip["flags"]]


def _flags(clip: dict[str, Any], code: str) -> list[dict[str, Any]]:
    return [flag for flag in clip["flags"] if flag["code"] == code]


def _strict_json(text: str) -> Any:
    def reject(token: str) -> Any:
        raise ValueError(f"non-finite JSON token: {token}")

    return json.loads(text, parse_constant=reject)


def _tree_hashes(directory: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            result[path.relative_to(directory).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def test_config_toml_overrides_and_validation(tmp_path: Path) -> None:
    cfg_path = tmp_path / "audit.toml"
    cfg_path.write_text(
        "[thresholds]\nimpulse_delta = 0.5\n[review]\nseed = 42\n[checks]\nduplicates = false\n",
        encoding="utf-8",
    )
    cfg = config.load_config(cfg_path)
    assert cfg["thresholds"]["impulse_delta"] == 0.5
    assert cfg["thresholds"]["clipping_ratio"] == config.THRESHOLD_DEFS["clipping_ratio"]["default"]
    assert cfg["review"]["seed"] == 42
    assert cfg["checks"]["duplicates"] is False
    metadata = config.threshold_metadata(cfg)
    assert metadata["impulse_delta"]["value"] == 0.5
    assert metadata["impulse_delta"]["unit"] == "amplitude"
    assert metadata["impulse_delta"]["calibration"] == "provisional"
    with pytest.raises(config.ConfigError):
        config.load_config(overrides={"thresholds": {"unknown_threshold": 1}})
    with pytest.raises(config.ConfigError):
        config.load_config(overrides={"profile": "unknown"})
    bad_path = tmp_path / "bad.toml"
    bad_path.write_text("[thresholds\nbroken = 1\n", encoding="utf-8")
    with pytest.raises(config.ConfigError):
        config.load_config(bad_path)


# --------------------------------------------------------------------------- #
#  Doctor / inventory
# --------------------------------------------------------------------------- #

def test_doctor_is_read_only_and_reports_capabilities(tmp_path: Path) -> None:
    dataset = _build_dataset(tmp_path, [{"clip_id": "c1", "samples": _tone(0.3)}])
    runs_dir = tmp_path / "runs_absent"
    report = inventory.run_doctor(manifest_path=dataset["manifest"], runs_dir=runs_dir)
    assert report["ok"] is True
    assert report["network"] == "not_used"
    assert report["numpy"]["available"] is True
    assert report["ffmpeg"]["available"] is True
    assert report["manifest"]["rows"] == 1
    assert report["manifest"]["matches_expected"] is False
    assert report["directories"]["runs_dir"]["exists"] is False
    assert report["directories"]["runs_dir"]["writable"] is True
    assert not runs_dir.exists()
    rendered = inventory.format_doctor(report)
    assert "core_ready=True" in rendered
    assert "runs_dir" in rendered


@pytest.mark.parametrize(
    "overrides",
    [
        {"thresholds": {"impulse_delta": float("nan")}},
        {"thresholds": {"impulse_delta": float("inf")}},
        {"thresholds": {"impulse_delta": -0.1}},
        {"thresholds": {"impulse_delta": "0.5"}},
        {"thresholds": {"silent_peak_dbfs": float("nan")}},
        {"thresholds": {"lufs_low": float("-inf")}},
        {"thresholds": {"near_min_overlap_fraction": 0.0}},
        {"thresholds": {"near_min_overlap_fraction": 1.5}},
        {"thresholds": {"near_min_overlap_fraction": float("nan")}},
        {"thresholds": {"outlier_min_group": 0}},
        {"thresholds": {"clipping_run_samples": 0}},
        {"thresholds": {"expected_sample_rate": 0}},
        {"thresholds": {"clipping_ratio": -0.2}},
        {"analysis": {"spectral_window_samples": "x"}},
        {"analysis": {"spectral_window_samples": 0}},
        {"analysis": {"frame_ms": 0}},
        {"analysis": {"frame_ms": float("nan")}},
        {"analysis": {"frame_ms": True}},
        {"analysis": {"lufs_enabled": "yes"}},
        {"analysis": {"fingerprint_time_bins": 0}},
        {"analysis": {"hf_cutoff_hz": 0}},
        {"analysis": {"ffmpeg_timeout_s": 0}},
        {"review": {"control_per_source": -1}},
        {"review": {"control_per_source": "2"}},
        {"review": {"seed": "x"}},
        {"review": {"seed": True}},
        {"review": {"context_pad_s": -1}},
        {"review": {"context_pad_s": float("nan")}},
        {"review": {"short_original_s": 0}},
        {"review": {"long_duration_s": float("inf")}},
        {"review": {"reviewer": ""}},
        {"review": {"max_comment_chars": -1}},
        {"runs_dir": ""},
        {"dataset": {"manifest": ""}},
        {"checks": {"technical": "yes"}},
    ],
)
def test_config_rejects_invalid_values(overrides: dict[str, Any]) -> None:
    with pytest.raises(config.ConfigError):
        config.load_config(overrides=overrides)


def test_config_accepts_valid_negative_override_and_rejects_toml_nan(tmp_path: Path) -> None:
    valid = config.load_config(
        overrides={"thresholds": {"silent_peak_dbfs": -45.0, "lufs_low": -35.0, "near_min_overlap_fraction": 0.75}}
    )
    assert valid["thresholds"]["silent_peak_dbfs"] == -45.0
    assert valid["thresholds"]["near_min_overlap_fraction"] == 0.75
    for content in (
        "[thresholds]\nimpulse_delta = nan\n",
        "[thresholds]\nimpulse_delta = inf\n",
        "[review]\ncontrol_per_source = -1\n",
        "[analysis]\nspectral_window_samples = \"x\"\n",
    ):
        path = tmp_path / "bad.toml"
        path.write_text(content, encoding="utf-8")
        with pytest.raises(config.ConfigError):
            config.load_config(path)


def test_build_plan_validates_reuse_run_id(tmp_path: Path) -> None:
    dataset = _build_dataset(tmp_path, [{"clip_id": "c1", "samples": _tone(0.3)}])
    with pytest.raises(pipeline.ScanError):
        pipeline.build_plan(
            manifest_override=dataset["manifest"],
            runs_dir_override=tmp_path / "runs",
            reuse_run_id="../escape",
        )


def test_doctor_and_scan_do_not_use_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = _build_dataset(tmp_path, [{"clip_id": "c1", "samples": _tone(0.3)}])

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    report = inventory.run_doctor(manifest_path=dataset["manifest"], runs_dir=tmp_path / "runs")
    assert report["ok"] is True
    _scan(dataset, tmp_path / "runs", run_id="net0")


# --------------------------------------------------------------------------- #
#  Technical measurements and flags
# --------------------------------------------------------------------------- #

def test_technical_checks_cover_synthetic_edge_cases(tmp_path: Path) -> None:
    normal = _tone(0.6, freq=220.0)
    quiet = _tone(0.4, freq=300.0, amp=0.02)
    impulse = normal.copy()
    impulse[len(impulse) // 2] = 0.95
    attack = _tone(0.5, freq=260.0, lead_s=0.08, tail_s=0.05, fade_s=0.08)
    cut_end = _tone(0.5, freq=200.0, fade_s=0.0, lead_s=0.05, tail_s=0.0)
    cut_start = _tone(0.5, freq=240.0, fade_s=0.0, lead_s=0.0, tail_s=0.05)
    damaged_bytes = b"not a wav file at all"
    good_bytes = _wav_bytes(_tone(0.4, freq=280.0))
    entries = [
        {"clip_id": "normal", "samples": normal},
        {"clip_id": "quiet", "samples": quiet},
        {"clip_id": "silent", "samples": np.zeros(int(0.4 * SR))},
        {"clip_id": "impulse", "samples": impulse},
        {"clip_id": "attack", "samples": attack},
        {"clip_id": "cut_end", "samples": cut_end},
        {"clip_id": "cut_start", "samples": cut_start},
        {"clip_id": "damaged", "wav_bytes": damaged_bytes, "duration_s": 0.4},
        {"clip_id": "truncated", "wav_bytes": good_bytes, "truncate_to": len(good_bytes) // 2, "duration_s": 0.4},
        {"clip_id": "missing", "missing": True},
        {"clip_id": "badhash", "samples": _tone(0.5, freq=280.0),
         "manifest_overrides": {"wav_sha256": "1" * 64}},
        {"clip_id": "empty", "wav_bytes": _empty_wav_bytes(), "duration_s": 0.01},
    ]
    dataset = _build_dataset(tmp_path, entries)
    result = _scan(
        dataset,
        tmp_path / "runs",
        run_id="tech",
        thresholds={"outlier_min_group": 999},
        checks={"duplicates": False, "text": False},
    )
    run_dir = result["run_dir"]
    clips = _by_id(_clips(run_dir))
    assert set(clips) == {entry["clip_id"] for entry in entries}
    assert len(_clips(run_dir)) == len(entries)

    normal_clip = clips["normal"]
    assert normal_clip["checks"]["technical"]["status"] == "ok"
    assert normal_clip["flags"] == []
    assert normal_clip["checks"]["duplicates"]["status"] == "not_run"
    assert normal_clip["checks"]["text"]["status"] == "not_run"

    assert "low_peak" in _codes(clips["quiet"])
    assert "silent_clip" in _codes(clips["silent"])

    impulse_flags = _flags(clips["impulse"], "impulse_click")
    assert impulse_flags
    assert impulse_flags[0]["candidate_defect"] == "B"
    mid_s = (len(impulse) // 2) / SR
    assert impulse_flags[0]["start_s"] <= mid_s + 0.02
    assert impulse_flags[0]["end_s"] >= mid_s - 0.02

    assert clips["attack"]["checks"]["technical"]["status"] == "ok"
    assert not {"impulse_click", "abrupt_start", "abrupt_end"} & set(_codes(clips["attack"]))

    assert "abrupt_end" in _codes(clips["cut_end"])
    assert "abrupt_start" not in _codes(clips["cut_end"])
    assert "abrupt_start" in _codes(clips["cut_start"])
    assert "abrupt_end" not in _codes(clips["cut_start"])

    damaged = clips["damaged"]
    assert damaged["checks"]["technical"]["status"] == "error"
    assert any(err["code"] == "audio_read_error" for err in damaged["errors"])
    assert damaged["checks"]["technical"]["metrics"]["peak_dbfs"] is None
    assert damaged["checks"]["technical"]["metrics"]["decoded"] is False

    truncated = clips["truncated"]
    assert truncated["checks"]["technical"]["status"] == "error"
    assert any(err["code"] == "audio_truncated" for err in truncated["errors"])

    missing = clips["missing"]
    assert missing["checks"]["technical"]["status"] == "error"
    assert any(err["code"] == "audio_missing" for err in missing["errors"])
    assert missing["checks"]["technical"]["metrics"]["rms_dbfs"] is None
    assert missing["wav_sha256"] is None

    badhash = clips["badhash"]
    assert badhash["checks"]["technical"]["status"] == "suspect"
    assert "checksum_mismatch" in _codes(badhash)
    assert badhash["checks"]["technical"]["metrics"]["hash_match"] is False

    empty = clips["empty"]
    assert empty["checks"]["technical"]["status"] == "not_applicable"
    assert empty["checks"]["technical"]["reason"] == "empty_audio_no_samples"

    for line in (run_dir / "clips.jsonl").read_text(encoding="utf-8").splitlines():
        _strict_json(line)


@pytest.mark.parametrize("status", ["ffmpeg_unavailable", "error", "timeout", "non_finite"])
def test_lufs_failure_statuses_mark_run_partial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    dataset = _build_dataset(tmp_path, [{"clip_id": "clip", "samples": _tone(0.4, freq=220.0)}])
    monkeypatch.setattr(technical, "_measure_lufs", lambda path, cfg, duration: (None, status))
    result = _scan(
        dataset,
        tmp_path / "runs",
        run_id=f"lufsfail_{status}",
        thresholds={"outlier_min_group": 999},
        analysis={"lufs_enabled": True, "lufs_min_duration_s": 0.0},
    )
    assert result["status"] == "partial"
    meta = _strict_json((result["run_dir"] / "run.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial"
    lufs_skips = [
        entry for entry in meta["checks"]["skipped"] if entry.get("component") == "lufs_ebur128"
    ]
    assert len(lufs_skips) == 1
    assert lufs_skips[0]["check"] == "technical"
    assert lufs_skips[0]["status"] == status
    assert lufs_skips[0]["clips"] == 1
    if status == "ffmpeg_unavailable":
        assert "ffmpeg/ebur128 unavailable" in lufs_skips[0]["reason"]
    else:
        assert status in lufs_skips[0]["reason"]
    details = meta["checks"]["details"]["technical"]
    assert details["status"] == "partial"
    assert details["lufs_status_counts"] == {status: 1}
    clip = _clips(result["run_dir"])[0]
    assert clip["checks"]["technical"]["metrics"]["lufs_integrated"] is None
    assert clip["checks"]["technical"]["metrics"]["lufs_status"] == status


def test_measure_lufs_maps_ffmpeg_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = config.load_config(
        overrides={"analysis": {"lufs_enabled": True, "lufs_min_duration_s": 0.0, "ffmpeg_timeout_s": 1.0}}
    )
    wav_path = tmp_path / "tone.wav"
    _write_wav(wav_path, _tone(0.2, freq=220.0))
    monkeypatch.setattr(technical.shutil, "which", lambda name: "ffmpeg")
    monkeypatch.setattr(
        technical.subprocess,
        "run",
        lambda *args, **kwargs: types.SimpleNamespace(returncode=1, stderr="No such filter: 'ebur128'"),
    )
    assert technical._measure_lufs(wav_path, cfg, 0.2) == (None, "error")

    def raise_timeout(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=1.0)

    monkeypatch.setattr(technical.subprocess, "run", raise_timeout)
    assert technical._measure_lufs(wav_path, cfg, 0.2) == (None, "timeout")
    monkeypatch.setattr(
        technical.subprocess,
        "run",
        lambda *args, **kwargs: types.SimpleNamespace(returncode=0, stderr="Integrated loudness:\n I: -inf LUFS\n"),
    )
    assert technical._measure_lufs(wav_path, cfg, 0.2) == (None, "non_finite")


def test_lufs_short_clip_is_not_applicable_and_null(tmp_path: Path) -> None:
    dataset = _build_dataset(tmp_path, [{"clip_id": "short", "samples": _tone(0.3, freq=220.0)}])
    result = _scan(
        dataset,
        tmp_path / "runs",
        run_id="shortlufs",
        thresholds={"outlier_min_group": 999},
        analysis={"lufs_enabled": True, "lufs_min_duration_s": 1.0},
        checks={"duplicates": False, "text": False},
    )
    clip = _clips(result["run_dir"])[0]
    metrics = clip["checks"]["technical"]["metrics"]
    assert clip["checks"]["technical"]["status"] == "ok"
    assert metrics["lufs_integrated"] is None
    assert metrics["lufs_integrated"] != 0.0
    assert metrics["lufs_status"] == "not_applicable_short"


def test_lufs_parser_and_optional_ffmpeg_measurement(tmp_path: Path) -> None:
    assert technical.parse_lufs_output("Integrated loudness:\n    I: -21.5 LUFS\n") == -21.5
    assert technical.parse_lufs_output("I: -inf LUFS") is None
    assert technical.parse_lufs_output("nothing") is None
    info = inventory.ffmpeg_info()
    if not (info["available"] and info["ebur128"]):
        pytest.skip("ffmpeg with ebur128 is not available")
    dataset = _build_dataset(tmp_path, [{"clip_id": "loud", "samples": _tone(0.6, freq=220.0)}])
    result = _scan(
        dataset,
        tmp_path / "runs",
        run_id="lufs",
        thresholds={"outlier_min_group": 999},
        analysis={"lufs_enabled": True, "lufs_min_duration_s": 0.4},
        checks={"duplicates": False, "text": False},
    )
    clip = _clips(result["run_dir"])[0]
    metrics = clip["checks"]["technical"]["metrics"]
    assert metrics["lufs_status"] == "ok"
    assert isinstance(metrics["lufs_integrated"], float)
    assert math.isfinite(metrics["lufs_integrated"])


# --------------------------------------------------------------------------- #
#  Text linguistics
# --------------------------------------------------------------------------- #

def test_text_metrics_preserve_yo_and_manual_stress_and_homographs() -> None:
    text = (
        "Мой дорого́й друг, пойдём за ёлкой! "
        "Это слишком дорогой подарок. "
        "Он шёл длинной дорогой. "
        "Просто дорогой."
    )
    metrics = text_checks.analyze_text(text)
    assert metrics["has_yo"] is True
    assert metrics["yo_count"] == 3
    assert metrics["has_combining_acute"] is True
    assert metrics["combining_acute_count"] == 1
    forms = text_checks.tokenize_words(text)
    assert "дорого́й" in forms
    assert "ёлкой" in forms
    log = next(entry for entry in metrics["homographs"] if entry["word"] == "дорогой")
    assert log["count"] == 4
    assert log["senses"] == {"address": 1, "cost": 1, "path": 1, "unknown": 1}

    other = text_checks.analyze_text(
        "В 2024 году МГУ и т.д. Это очень очень странно, Мита?"
    )
    assert other["number_token_count"] == 1
    assert other["abbreviation_count"] >= 2
    assert other["is_question"] is True
    assert other["ends_with_question"] is True
    assert other["utterance_type"] == "question"
    assert any(item["word"] == "очень" and item["count"] == 2 for item in other["repeated_words"])
    assert "мита" in other["names"]

    short = text_checks.analyze_text("Привет, друг.")
    assert short["utterance_type"] == "short_answer"
    long = text_checks.analyze_text("Это довольно длинное повествовательное предложение без вопроса.")
    assert long["utterance_type"] == "narrative"

    thresholds = config.load_config()["thresholds"]
    flagged_metrics = text_checks.analyze_text("Это очень очень странно.")
    clip = {"clip_id": "x", "text": "Это очень очень странно."}
    check, flags, errors = text_checks.evaluate_text(clip, flagged_metrics, thresholds, 1.0)
    assert check["status"] == "suspect"
    assert not errors
    assert [flag["code"] for flag in flags] == ["repeated_word_adjacent"]

    odd_metrics = text_checks.analyze_text("Привет\x07 мир")
    odd_check, odd_flags, _ = text_checks.evaluate_text(
        {"clip_id": "x", "text": "Привет\x07 мир"}, odd_metrics, thresholds, 1.0
    )
    assert odd_check["status"] == "suspect"
    assert "odd_character" in [flag["code"] for flag in odd_flags]
    assert odd_metrics["odd_chars"] == [{"codepoint": "U+0007", "count": 1}]

    aggregate = text_checks.aggregate_text_statistics(
        [
            {"clip_id": "a", "text": text},
            {"clip_id": "b", "text": "Привет, ёжик!"},
        ],
        {"a": metrics, "b": text_checks.analyze_text("Привет, ёжик!")},
    )
    assert aggregate["totals"]["clips_with_yo"] == 2
    assert aggregate["dorogoy_senses"] == {"address": 1, "cost": 1, "path": 1, "unknown": 1}


def test_explicit_dorogoy_stress_does_not_force_path() -> None:
    def senses(text: str) -> dict[str, int]:
        metrics = text_checks.analyze_text(text)
        entry = next(item for item in metrics["homographs"] if item["word"] == "дорогой")
        return entry["senses"]

    assert senses("Просто дорого́й.") == {"unknown": 1}
    assert senses("Просто доро́гой.") == {"path": 1}
    assert senses("Просто дорогой.") == {"unknown": 1}
    assert senses("Мой дорого́й друг.") == {"address": 1}
    assert senses("Он шёл длинной дорогой.") == {"path": 1}


def test_text_empty_is_error_not_ok(tmp_path: Path) -> None:
    dataset = _build_dataset(
        tmp_path,
        [
            {"clip_id": "good", "samples": _tone(0.4, freq=220.0), "text": "Обычный текст."},
            {"clip_id": "notext", "samples": _tone(0.4, freq=300.0), "text": ""},
        ],
    )
    result = _scan(
        dataset,
        tmp_path / "runs",
        run_id="textempty",
        thresholds={"outlier_min_group": 999},
    )
    clips = _by_id(_clips(result["run_dir"]))
    assert clips["good"]["checks"]["text"]["status"] == "ok"
    notext = clips["notext"]
    assert notext["checks"]["text"]["status"] == "error"
    assert notext["checks"]["technical"]["status"] == "ok"
    assert any(err["code"] == "empty_text" for err in notext["errors"])


# --------------------------------------------------------------------------- #
#  Duplicates
# --------------------------------------------------------------------------- #

def test_duplicates_exact_pcm_near_text_and_cross_split(tmp_path: Path) -> None:
    base_a = _tone(0.6, freq=220.0)
    base_d = _tone(0.9, freq=450.0)
    base_f = _tone(0.55, freq=140.0)
    near_f = base_f * 0.95 + np.random.default_rng(7).normal(0.0, 1e-4, size=len(base_f))
    shift = int(0.02 * SR)
    near_f = np.concatenate([np.zeros(shift), near_f])[: len(base_f)]
    entries = [
        {"clip_id": "a1", "samples": base_a, "split": "train", "text": "Первый текст."},
        {"clip_id": "a2", "samples": base_a, "split": "dev", "text": "Второй текст."},
        {"clip_id": "d1", "samples": base_d, "split": "train", "text": "Третий текст."},
        {"clip_id": "d2", "wav_bytes": _wav_bytes(base_d) + b"\x00\x00", "split": "dev",
         "duration_s": round(len(base_d) / SR, 6), "text": "Четвёртый текст."},
        {"clip_id": "f1", "samples": base_f, "split": "train", "text": "Пятый текст."},
        {"clip_id": "f2", "samples": near_f, "split": "dev", "text": "Шестой текст."},
        {"clip_id": "t1", "samples": _tone(1.1, freq=520.0), "split": "train",
         "text": "Привет, мир!", "phrase_id": "shared_phrase"},
        {"clip_id": "t2", "samples": _tone(1.2, freq=610.0), "split": "train",
         "text": "  привет,   МИР! ", "phrase_id": "shared_phrase"},
    ]
    dataset = _build_dataset(tmp_path, entries)
    result = _scan(
        dataset,
        tmp_path / "runs",
        run_id="dups",
        thresholds={"outlier_min_group": 999},
    )
    clips = _by_id(_clips(result["run_dir"]))
    a1_file = _flags(clips["a1"], "duplicate_exact_file")
    a2_file = _flags(clips["a2"], "duplicate_exact_file")
    assert a1_file and a2_file
    assert a1_file[0]["details"]["cross_split"] is True
    assert a2_file[0]["details"]["related_clip_ids"] == ["a1"]
    assert clips["a1"]["checks"]["duplicates"]["metrics"]["exact_file_group_size"] == 2

    assert not _flags(clips["d1"], "duplicate_exact_file")
    d1_pcm = _flags(clips["d1"], "duplicate_exact_pcm")
    d2_pcm = _flags(clips["d2"], "duplicate_exact_pcm")
    assert d1_pcm and d2_pcm
    assert d1_pcm[0]["details"]["cross_split"] is True
    assert d2_pcm[0]["details"]["related_clip_ids"] == ["d1"]
    assert clips["d1"]["checks"]["duplicates"]["metrics"]["exact_pcm_duplicate"] is True

    f1_near = _flags(clips["f1"], "duplicate_near")
    f2_near = _flags(clips["f2"], "duplicate_near")
    assert f1_near and f2_near
    assert f1_near[0]["details"]["related_clip_id"] == "f2"
    assert f2_near[0]["details"]["related_clip_id"] == "f1"
    assert f1_near[0]["details"]["cross_split"] is True
    assert f1_near[0]["details"]["correlation"] >= 0.95
    assert not _flags(clips["d1"], "duplicate_near")
    assert clips["f1"]["checks"]["duplicates"]["status"] == "suspect"

    assert _flags(clips["t1"], "duplicate_text")
    assert _flags(clips["t2"], "duplicate_text")
    assert _flags(clips["t1"], "duplicate_phrase_id")
    assert _flags(clips["t2"], "duplicate_phrase_id")
    report_text = (result["run_dir"] / "report.md").read_text(encoding="utf-8")
    assert "совпадений между train/dev" in report_text.lower()
    assert "duplicate_exact_file" in report_text or "exact_file" in report_text


def test_short_independent_clips_are_not_near_duplicates(tmp_path: Path) -> None:
    a_samples = _short_signal(0.1, 220.0)
    b_samples = _short_signal(0.1, 419.0)
    d_samples = _short_signal(0.1, 300.0)
    dataset = _build_dataset(
        tmp_path,
        [
            {"clip_id": "short_a", "samples": a_samples, "split": "train", "text": "Первый короткий."},
            {"clip_id": "short_b", "samples": b_samples, "split": "dev", "text": "Второй короткий."},
            {"clip_id": "short_c", "samples": a_samples.copy(), "split": "dev", "text": "Третий короткий."},
            {"clip_id": "short_d", "samples": d_samples, "split": "train", "text": "Четвёртый короткий."},
            {
                "clip_id": "short_e",
                "wav_bytes": _wav_bytes(d_samples) + b"\x00\x00",
                "duration_s": round(len(d_samples) / SR, 6),
                "split": "dev",
                "text": "Пятый короткий.",
            },
        ],
    )
    result = _scan(
        dataset,
        tmp_path / "runs",
        run_id="shortdups",
        thresholds={"outlier_min_group": 999},
    )
    clips = _by_id(_clips(result["run_dir"]))
    for clip in clips.values():
        assert "duplicate_near" not in _codes(clip)
    assert _flags(clips["short_a"], "duplicate_exact_file")
    assert _flags(clips["short_c"], "duplicate_exact_file")
    assert _flags(clips["short_d"], "duplicate_exact_pcm")
    assert _flags(clips["short_e"], "duplicate_exact_pcm")
    assert clips["short_b"]["checks"]["duplicates"]["status"] == "ok"
    direct = duplicate_checks.confirm_near_duplicate(
        dataset["audio_dir"] / "short_a.wav",
        dataset["audio_dir"] / "short_b.wav",
        max_lag_s=0.25,
    )
    assert direct is None


def test_duplicates_check_not_ok_without_audio_measurement(tmp_path: Path) -> None:
    good_bytes = _wav_bytes(_tone(0.4, freq=220.0))
    dataset = _build_dataset(
        tmp_path,
        [
            {"clip_id": "normal", "samples": _tone(0.4, freq=220.0), "text": "Нормальный."},
            {"clip_id": "missing", "missing": True, "duration_s": 0.5, "text": "Пропавший."},
            {"clip_id": "damaged", "wav_bytes": b"not a wav", "duration_s": 0.4, "text": "Повреждённый."},
            {
                "clip_id": "truncated",
                "wav_bytes": good_bytes,
                "truncate_to": len(good_bytes) // 2,
                "duration_s": 0.4,
                "text": "Усечённый.",
            },
        ],
    )
    result = _scan(
        dataset,
        tmp_path / "runs",
        run_id="dupsnotok",
        thresholds={"outlier_min_group": 999},
    )
    clips = _by_id(_clips(result["run_dir"]))
    assert clips["normal"]["checks"]["duplicates"]["status"] == "ok"
    missing = clips["missing"]["checks"]["duplicates"]
    assert missing["status"] != "ok"
    assert missing["status"] in ("not_applicable", "error")
    assert "audio_missing" in (missing["reason"] or "")
    assert missing["metrics"]["audio_decoded"] is False
    assert missing["metrics"]["exact_pcm_duplicate"] is None
    assert missing["metrics"]["near_duplicate_count"] is None
    for clip_id in ("damaged", "truncated"):
        check = clips[clip_id]["checks"]["duplicates"]
        assert check["status"] == "error"
        assert "audio_not_decoded" in (check["reason"] or "")
        assert check["metrics"]["audio_decoded"] is False
        assert check["metrics"]["exact_pcm_duplicate"] is None


def test_pcm_duplicate_hash_includes_sample_rate_and_channels(tmp_path: Path) -> None:
    samples = _tone(0.5, freq=220.0)
    sr16_bytes = _wav_bytes_custom(samples, sr=16000)
    stereo_bytes = _wav_bytes_custom(samples, sr=SR, channels=2)
    dataset = _build_dataset(
        tmp_path,
        [
            {
                "clip_id": "mono",
                "wav_bytes": _wav_bytes(samples),
                "duration_s": round(len(samples) / SR, 6),
                "text": "Моно.",
                "manifest_overrides": {"sample_rate": SR},
            },
            {
                "clip_id": "sr16",
                "wav_bytes": sr16_bytes,
                "duration_s": round(len(samples) / 16000, 6),
                "text": "Другой SR.",
                "manifest_overrides": {"sample_rate": 16000},
            },
            {
                "clip_id": "stereo",
                "wav_bytes": stereo_bytes,
                "duration_s": round(len(samples) / SR, 6),
                "text": "Стерео.",
                "manifest_overrides": {"sample_rate": SR},
            },
        ],
    )
    result = _scan(
        dataset,
        tmp_path / "runs",
        run_id="pcmhash",
        thresholds={"outlier_min_group": 999, "near_fingerprint_similarity": 1.01},
        checks={"text": False},
    )
    clips = _by_id(_clips(result["run_dir"]))
    for clip_id in ("mono", "sr16", "stereo"):
        assert not _flags(clips[clip_id], "duplicate_exact_pcm")
    measurements = {
        row["clip_id"]: row
        for row in artifacts.read_jsonl(result["run_dir"] / "measurements" / "technical.jsonl")
    }
    hashes = {measurements[clip_id]["read"]["pcm_sha256"] for clip_id in ("mono", "sr16", "stereo")}
    assert len(hashes) == 3
    assert "sample_rate_mismatch" in _codes(clips["sr16"])
    assert "channels_mismatch" in _codes(clips["stereo"])


# --------------------------------------------------------------------------- #
#  Manifest integrity, CSV escaping, report
# --------------------------------------------------------------------------- #

def test_manifest_integrity_csv_guarding_and_report_reconcile(tmp_path: Path) -> None:
    dataset = _build_dataset(
        tmp_path,
        [
            {
                "clip_id": "game_short",
                "source": "game",
                "split": "train",
                "pool": "real",
                "text": "=SUM(A1)",
                "samples": _tone(0.45, freq=200.0),
            },
            {
                "clip_id": "teacher_repeat",
                "source": "teacher",
                "split": "train",
                "pool": "short",
                "text": "Это очень очень странно.",
                "samples": _tone(0.6, freq=300.0),
            },
        ],
    )
    manifest = dataset["manifest"]
    lines = manifest.read_text(encoding="utf-8").splitlines()
    lines.append("{broken json")
    lines.append(lines[0])
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = _scan(dataset, tmp_path / "runs", run_id="integ", thresholds={"outlier_min_group": 999})
    run_dir = result["run_dir"]
    assert result["status"] == "partial"
    meta = _strict_json((run_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial"
    errors = meta["inputs"]["integrity_errors"]
    assert [error["line_no"] for error in errors] == [3, 4]
    assert errors[0]["code"] == "invalid_json"
    assert errors[1]["code"] == "duplicate_clip_id"
    clips = _by_id(_clips(run_dir))
    assert set(clips) == {"game_short", "teacher_repeat"}
    assert clips["game_short"]["text"] == "=SUM(A1)"
    assert "repeated_word_adjacent" in _codes(clips["teacher_repeat"])

    review_path = run_dir / "review.csv"
    raw_csv = review_path.read_text(encoding="utf-8")
    assert "'=SUM(A1)" in raw_csv
    assert ",'=SUM(A1)" in raw_csv
    with open(review_path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert list(reader.fieldnames or []) == list(artifacts.REVIEW_CSV_COLUMNS)
        rows = list(reader)
    game_row = next(row for row in rows if row["clip_id"] == "game_short")
    assert game_row["text"] == "'=SUM(A1)"
    assert game_row["wav_sha256"] == clips["game_short"]["wav_sha256"]

    assert artifacts.guard_csv_formula("=1+1") == "'=1+1"
    assert artifacts.guard_csv_formula("+cmd") == "'+cmd"
    assert artifacts.guard_csv_formula("-cmd") == "'-cmd"
    assert artifacts.guard_csv_formula("@cmd") == "'@cmd"
    assert artifacts.guard_csv_formula("\tcmd") == "'\tcmd"
    assert artifacts.guard_csv_formula("  =cmd") == "'  =cmd"
    assert artifacts.guard_csv_formula("обычный текст") == "обычный текст"

    counts = meta["counts"]
    assert counts["clips"] == 2
    assert sum(counts["by_source"].values()) == 2
    assert sum(counts["by_split"].values()) == 2
    assert sum(counts["by_pool"].values()) == 2
    for check_name in ("technical", "duplicates", "text"):
        status_total = sum(
            1
            for clip in clips.values()
            if clip["checks"][check_name]["status"] in ("ok", "suspect", "not_applicable", "not_run", "error")
        )
        assert status_total == 2

    report_text = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "Ограничения" in report_text
    assert "provisional" in report_text
    assert "гипотеза" in report_text
    assert "Ошибки целостности манифеста" in report_text
    assert "invalid_json" in report_text
    assert "duplicate_clip_id" in report_text
    assert "Кодек" in report_text
    assert "mean absolute deviation" in report_text


def test_csv_guard_applies_to_list_cells_and_clip_ids() -> None:
    row: dict[str, Any] = {column: None for column in artifacts.REVIEW_CSV_COLUMNS}
    row.update({
        "review_id": "r1",
        "clip_id": "=clip",
        "flag_ids": ["=flag", "ok"],
        "text": "=SUM(A1)",
        "reason": "-cmd",
        "queue": 1,
    })
    parsed = next(csv.DictReader(io.StringIO(artifacts.render_review_csv([row]))))
    assert parsed["clip_id"] == "'=clip"
    assert parsed["flag_ids"] == "'=flag;ok"
    assert parsed["text"] == "'=SUM(A1)"
    assert parsed["reason"] == "'-cmd"


def test_artifacts_strict_json_rejects_non_finite_and_huge_int(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.json"
    for literal in ("NaN", "Infinity", "-Infinity"):
        bad_json.write_text(f'{{"x": {literal}}}', encoding="utf-8")
        with pytest.raises(artifacts.ArtifactError):
            artifacts.read_json(bad_json)
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"x": 1}\n{"x": NaN}\n', encoding="utf-8")
    with pytest.raises(artifacts.ArtifactError):
        artifacts.read_jsonl(bad_jsonl)
    bad_jsonl.write_text('{"x": ' + "9" * 5000 + "}\n", encoding="utf-8")
    with pytest.raises(artifacts.ArtifactError):
        artifacts.read_jsonl(bad_jsonl)


# --------------------------------------------------------------------------- #
#  Group outliers
# --------------------------------------------------------------------------- #

def test_group_outliers_handle_zero_mad_small_groups_and_outlier() -> None:
    cfg = config.load_config(
        overrides={"thresholds": {"outlier_min_group": 3, "outlier_mad_k": 4.0}}
    )
    thresholds = cfg["thresholds"]

    def make_clip(clip_id: str) -> dict[str, Any]:
        return {
            "clip_id": clip_id,
            "source": "teacher",
            "split": "train",
            "pool": "short",
            "duration_actual_s": 1.0,
            "duration_manifest_s": 1.0,
            "checks": {"technical": {"status": "ok"}, "text": {"status": "ok"}},
            "flags": [],
            "errors": [],
        }

    clips = [make_clip(f"c{i}") for i in range(6)]
    rates = {"c0": 5.0, "c1": 5.0, "c2": 5.0, "c3": 5.0, "c4": 5.0, "c5": 20.0}
    text_metrics = {
        clip_id: {"utterance_type": "narrative", "speech_rate_cps": rate}
        for clip_id, rate in rates.items()
    }
    measurements = {
        clip["clip_id"]: {"metrics": {"lufs_integrated": None, "rms_dbfs": -20.0}}
        for clip in clips
    }
    pipeline.apply_group_outliers(clips, measurements, text_metrics, thresholds)
    flagged = [clip for clip in clips if clip["flags"]]
    assert [clip["clip_id"] for clip in flagged] == ["c5"]
    flag = flagged[0]["flags"][0]
    assert flag["code"] == "speech_rate_outlier"
    assert flag["candidate_defect"] == "H"
    assert flag["details"]["method"] == "mean_abs_dev"
    assert flag["details"]["group_size"] == 6

    # Zero dispersion: no flags, no division by zero.
    identical_clips = [make_clip(f"z{i}") for i in range(6)]
    identical_metrics = {
        clip_id: {"utterance_type": "narrative", "speech_rate_cps": 5.0}
        for clip_id in (clip["clip_id"] for clip in identical_clips)
    }
    identical_measurements = {
        clip["clip_id"]: {"metrics": {"lufs_integrated": None, "rms_dbfs": -20.0}}
        for clip in identical_clips
    }
    pipeline.apply_group_outliers(identical_clips, identical_measurements, identical_metrics, thresholds)
    assert all(not clip["flags"] for clip in identical_clips)

    # Small group below outlier_min_group: no flags.
    small_thresholds = dict(thresholds)
    small_thresholds["outlier_min_group"] = 10
    small_clips = [make_clip(f"s{i}") for i in range(4)]
    small_metrics = {
        clip["clip_id"]: {"utterance_type": "narrative", "speech_rate_cps": 5.0 + 5.0 * index}
        for index, clip in enumerate(small_clips)
    }
    small_measurements = {
        clip["clip_id"]: {"metrics": {"lufs_integrated": None, "rms_dbfs": -20.0}}
        for clip in small_clips
    }
    pipeline.apply_group_outliers(small_clips, small_measurements, small_metrics, small_thresholds)
    assert all(not clip["flags"] for clip in small_clips)


# --------------------------------------------------------------------------- #
#  Reuse: threshold changes do not re-measure
# --------------------------------------------------------------------------- #

def test_reuse_reapplies_thresholds_without_recomputing_measurements(tmp_path: Path) -> None:
    impulse = _tone(0.6, freq=220.0)
    impulse[len(impulse) // 2] = 0.95
    dataset = _build_dataset(
        tmp_path,
        [
            {"clip_id": "imp", "samples": impulse, "text": "Это импульс."},
            {"clip_id": "norm", "samples": _tone(0.6, freq=300.0), "text": "Это норма."},
        ],
    )
    runs_dir = tmp_path / "runs"
    first = _scan(
        dataset,
        runs_dir,
        run_id="r1",
        thresholds={"impulse_delta": 1.9, "outlier_min_group": 999},
    )
    run1 = first["run_dir"]
    run1_files = _tree_hashes(run1)
    clips1 = _by_id(_clips(run1))
    assert not _flags(clips1["imp"], "impulse_click")
    measurements1 = (run1 / "measurements" / "technical.jsonl").read_bytes()

    second = _scan(
        dataset,
        runs_dir,
        run_id="r2",
        reuse="r1",
        thresholds={"impulse_delta": 0.3, "outlier_min_group": 999},
    )
    run2 = second["run_dir"]
    meta2 = _strict_json((run2 / "run.json").read_text(encoding="utf-8"))
    provenance = meta2["provenance"]
    assert provenance["reused_from"] == "r1"
    assert provenance["reuse"]["technical_reused"] == 2
    assert provenance["reuse"]["technical_computed"] == 0
    assert provenance["reuse"]["text_reused"] == 2
    assert provenance["reuse"]["text_computed"] == 0
    assert meta2["thresholds"]["impulse_delta"]["value"] == 0.3
    assert (run2 / "measurements" / "technical.jsonl").read_bytes() == measurements1
    clips2 = _by_id(_clips(run2))
    assert _flags(clips2["imp"], "impulse_click")
    assert not _flags(clips2["norm"], "impulse_click")
    assert _tree_hashes(run1) == run1_files

    # Changing the measurement algorithm parameter invalidates reuse.
    third = _scan(
        dataset,
        runs_dir,
        run_id="r3",
        reuse="r1",
        thresholds={"impulse_delta": 0.3, "outlier_min_group": 999},
        analysis={"frame_ms": 10.0},
    )
    meta3 = _strict_json((third["run_dir"] / "run.json").read_text(encoding="utf-8"))
    assert meta3["provenance"]["reuse"]["technical_reused"] == 0
    assert meta3["provenance"]["reuse"]["technical_computed"] == 2
    assert _tree_hashes(run1) == run1_files

    # Text threshold change reuses text metrics too and changes flags only.
    fourth = _scan(
        dataset,
        runs_dir,
        run_id="r4",
        reuse="r2",
        thresholds={"impulse_delta": 0.3, "outlier_min_group": 999, "text_long_chars": 5},
    )
    meta4 = _strict_json((fourth["run_dir"] / "run.json").read_text(encoding="utf-8"))
    assert meta4["provenance"]["reuse"]["text_reused"] == 2
    assert meta4["provenance"]["reuse"]["text_computed"] == 0
    clips4 = _by_id(_clips(fourth["run_dir"]))
    assert "text_too_long" in _codes(clips4["norm"])
    assert _tree_hashes(run1) == run1_files


# --------------------------------------------------------------------------- #
#  CLI integration, dry-run, snapshots
# --------------------------------------------------------------------------- #

def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "mita.audit", *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def test_default_config_and_policy_target_artifacts_layout() -> None:
    cfg = config.default_config()
    assert cfg["runs_dir"] == "artifacts/runs/data_quality"
    assert cfg["dataset"]["manifest"] == "artifacts/inputs/dataset/manifest.jsonl"
    assert derive.DEFAULT_POLICY["audio_root"] == "artifacts/inputs/dataset"


def test_cli_dry_run_scan_artifacts_and_report_snapshot(tmp_path: Path) -> None:
    dataset = _build_dataset(
        tmp_path,
        [
            {"clip_id": "c1", "samples": _tone(0.25, freq=220.0), "text": "Первый."},
            {"clip_id": "c2", "samples": _tone(0.25, freq=330.0), "text": "Второй."},
        ],
    )
    runs_dir = tmp_path / "runs"
    cfg_path = tmp_path / "audit.toml"
    cfg_path.write_text("[analysis]\nlufs_enabled = false\n", encoding="utf-8")
    manifest = dataset["manifest"]
    input_snapshot = {
        manifest.as_posix(): hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    for audio in sorted(dataset["audio_dir"].iterdir()):
        input_snapshot[audio.as_posix()] = hashlib.sha256(audio.read_bytes()).hexdigest()

    dry = _run_cli(
        "scan", "--profile", "core", "--config", str(cfg_path),
        "--manifest", str(manifest), "--runs-dir", str(runs_dir),
    )
    assert dry.returncode == 0, dry.stderr
    assert "DRY RUN: nothing written" in dry.stdout
    assert "impulse_delta" in dry.stdout
    assert not runs_dir.exists()

    scan = _run_cli(
        "scan", "--profile", "core", "--yes", "--run-id", "cli_run", "--config", str(cfg_path),
        "--manifest", str(manifest), "--runs-dir", str(runs_dir),
    )
    assert scan.returncode == 0, scan.stderr
    run_dir = runs_dir / "cli_run"
    for relative in (
        "run.json", "clips.jsonl", "measurements/technical.jsonl", "review.csv",
        "decisions.jsonl", "report.md",
    ):
        assert (run_dir / relative).is_file(), relative
    for suite_dir in ("stress", "codec", "inference"):
        assert not (run_dir / suite_dir).exists()
    meta = _strict_json((run_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["status"] == "complete"
    assert meta["run_id"] == "cli_run"
    assert meta["inputs"]["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    signature = meta["inputs"]["actual_wav_hash_signature"]
    assert len(signature["aggregated_sha256"]) == 64
    assert signature["clips_with_hash"] == 2
    assert signature["clips_missing"] == 0
    assert meta["thresholds"]["impulse_delta"]["calibration"] == "provisional"
    assert meta["checks"]["executed"] == ["technical", "duplicates", "text"]
    assert meta["provenance"]["reused_from"] is None
    assert (run_dir / "decisions.jsonl").read_bytes() == b""

    for path_str, digest in input_snapshot.items():
        assert hashlib.sha256(Path(path_str).read_bytes()).hexdigest() == digest
    run_snapshot = _tree_hashes(run_dir)
    duplicate_scan = _run_cli(
        "scan", "--profile", "core", "--yes", "--run-id", "cli_run", "--config", str(cfg_path),
        "--manifest", str(manifest), "--runs-dir", str(runs_dir),
    )
    assert duplicate_scan.returncode != 0
    assert "refusing to overwrite" in duplicate_scan.stderr
    assert _tree_hashes(run_dir) == run_snapshot

    # Decisions and report snapshots.
    clips = _clips(run_dir)
    journal = DecisionJournal(run_dir / "decisions.jsonl", _by_id(clips))
    event, created = journal.append_event({
        "event_id": "evt-1",
        "review_id": "r3:c1:short",
        "clip_id": "c1",
        "wav_sha256": clips[0]["wav_sha256"],
        "text_sha256": clips[0]["text_sha256"],
        "expected_revision": 0,
        "verdict": "exclude_candidate",
        "defects": [{"code": "B", "start_s": 0.0, "end_s": 0.1}],
        "comment": "test exclude",
    })
    assert created and event["revision"] == 1
    source_snapshot = _tree_hashes(run_dir)
    before_dirs = {path.name for path in runs_dir.iterdir()}

    report_dry = _run_cli("report", "--from", "cli_run", "--runs-dir", str(runs_dir))
    assert report_dry.returncode == 0, report_dry.stderr
    assert "DRY RUN: nothing written" in report_dry.stdout
    assert {path.name for path in runs_dir.iterdir()} == before_dirs

    report_yes = _run_cli("report", "--from", "cli_run", "--yes", "--runs-dir", str(runs_dir))
    assert report_yes.returncode == 0, report_yes.stderr
    new_dirs = {path.name for path in runs_dir.iterdir()} - before_dirs
    assert len(new_dirs) == 1
    snapshot_dir = runs_dir / next(iter(new_dirs))
    snapshot_meta = _strict_json((snapshot_dir / "run.json").read_text(encoding="utf-8"))
    assert snapshot_meta["snapshot"]["source_run_id"] == "cli_run"
    assert snapshot_meta["snapshot"]["decision_events"] == 1
    assert snapshot_meta["counts"]["decisions"] == 1
    assert (snapshot_dir / "decisions.jsonl").read_bytes() == (run_dir / "decisions.jsonl").read_bytes()
    snapshot_report = (snapshot_dir / "report.md").read_text(encoding="utf-8")
    assert "exclude_candidate" in snapshot_report
    assert "Последние вердикты" in snapshot_report
    assert _tree_hashes(run_dir) == source_snapshot

    doctor = _run_cli(
        "doctor", "--json", "--manifest", str(manifest), "--runs-dir", str(runs_dir),
    )
    assert doctor.returncode == 0, doctor.stderr
    doctor_data = json.loads(doctor.stdout)
    assert doctor_data["ok"] is True
    assert doctor_data["network"] == "not_used"
    assert doctor_data["manifest"]["rows"] == 2
