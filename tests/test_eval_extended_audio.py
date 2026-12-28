"""Synthetic offline tests for mita.eval.extended_audio and internal modules.

Only synthetic WAV files are generated; optional backends are exercised only
when their trusted packages are installed in the running environment.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from mita.eval import extended_audio, extended_common, extended_f0, extended_mos, extended_speaker

SR = 22050


def _write_samples(path: Path, samples: np.ndarray, *, sr: int = SR) -> Path:
    ints = np.clip(np.rint(np.asarray(samples, dtype=np.float64) * 32767.0), -32768, 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(ints.tobytes())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.getvalue())
    return path


def _tone(duration_s: float, *, freq: float = 220.0, amp: float = 0.2, fade_s: float = 0.05) -> np.ndarray:
    count = int(round(duration_s * SR))
    t = np.arange(count, dtype=np.float64) / SR
    signal = amp * np.sin(2.0 * math.pi * freq * t)
    fade = int(round(fade_s * SR))
    if fade > 1 and count > 2 * fade:
        signal[:fade] *= np.linspace(0.0, 1.0, fade)
        signal[-fade:] *= np.linspace(1.0, 0.0, fade)
    return signal


def _metrics(*, f0: bool = False, speaker_dir=None, nisqa_dir=None) -> extended_audio.AudioMetrics:
    return extended_audio.AudioMetrics(
        f0=f0,
        speaker_dir=speaker_dir,
        nisqa_dir=nisqa_dir,
    )


def _assert_flat_contract(flat: dict, flags: list[dict], errors: list[str], embedding) -> None:
    assert isinstance(flat, dict)
    assert list(flat.keys()) == list(extended_audio.METRIC_KEYS)
    for key, value in flat.items():
        assert value is None or (isinstance(value, float) and math.isfinite(value)), key
    assert isinstance(flags, list)
    for flag in flags:
        assert isinstance(flag, dict)
        assert isinstance(flag["code"], str)
        assert isinstance(flag["start_s"], (int, float)) and math.isfinite(flag["start_s"])
        assert isinstance(flag["end_s"], (int, float)) and math.isfinite(flag["end_s"])
        assert flag["end_s"] >= flag["start_s"] >= 0.0
        assert flag["severity"] in ("high", "medium", "low")
    assert isinstance(errors, list) and all(isinstance(item, str) for item in errors)
    assert embedding is None or (
        isinstance(embedding, list)
        and all(isinstance(value, float) and math.isfinite(value) for value in embedding)
    )


def test_contract_disabled_backends(tmp_path: Path) -> None:
    wav = _write_samples(tmp_path / "tone.wav", _tone(0.6))
    metrics = _metrics()
    result = metrics.measure(wav)
    assert isinstance(result, tuple) and len(result) == 4
    flat, flags, errors, embedding = result
    _assert_flat_contract(flat, flags, errors, embedding)
    assert flat["duration_s"] == pytest.approx(0.6, abs=0.01)
    assert flat["sample_rate"] == 22050.0
    assert flat["channels"] == 1.0
    assert embedding is None
    assert "unavailable:f0:disabled" in errors
    assert "unavailable:speaker:disabled" in errors
    assert "unavailable:nisqa:disabled" in errors


def test_measure_deterministic(tmp_path: Path) -> None:
    wav = _write_samples(tmp_path / "tone.wav", _tone(0.5))
    metrics = _metrics()
    first = metrics.measure(wav)
    second = metrics.measure(wav)
    assert first[:3] == second[:3]
    assert first[3] == second[3]


def test_technical_candidate_flags_have_timecodes(tmp_path: Path) -> None:
    silence = np.zeros(int(2.0 * SR), dtype=np.float64)
    tone = _tone(0.5, freq=220.0, amp=0.05)
    spike_index = tone.size // 2
    tone[spike_index] = 0.9
    samples = np.concatenate([silence, tone])
    wav = _write_samples(tmp_path / "candidate.wav", samples)

    flat, flags, errors, embedding = _metrics().measure(wav)
    _assert_flat_contract(flat, flags, errors, embedding)
    codes = {flag["code"] for flag in flags}
    assert "long_leading_silence" in codes
    assert "impulse_click" in codes
    leading = next(flag for flag in flags if flag["code"] == "long_leading_silence")
    assert leading["start_s"] == pytest.approx(0.0, abs=0.001)
    assert leading["end_s"] == pytest.approx(2.0, abs=0.05)
    impulse = next(flag for flag in flags if flag["code"] == "impulse_click")
    spike_time = 2.0 + spike_index / SR
    assert impulse["start_s"] <= spike_time <= impulse["end_s"]
    assert impulse["end_s"] - impulse["start_s"] <= 0.05
    assert flat["leading_silence_s"] == pytest.approx(2.0, abs=0.05)
    assert flat["impulse_candidate_count"] is not None and flat["impulse_candidate_count"] >= 1.0
    assert flat["flagged_impulse_count"] is not None and flat["flagged_impulse_count"] >= 1.0
    selected_codes = {"long_leading_silence", "impulse_click"}
    assert all(flag["component"] == "technical" for flag in flags if flag["code"] in selected_codes)


def test_clipping_flag(tmp_path: Path) -> None:
    t = np.arange(int(0.5 * SR), dtype=np.float64) / SR
    samples = 1.2 * np.sin(2.0 * math.pi * 220.0 * t)
    wav = _write_samples(tmp_path / "clipped.wav", samples)
    flat, flags, errors, embedding = _metrics().measure(wav)
    _assert_flat_contract(flat, flags, errors, embedding)
    assert flat["clipped_ratio"] is not None and flat["clipped_ratio"] > 0.0
    assert "clipping" in {flag["code"] for flag in flags}
    assert flat["impulse_candidate_count"] is not None


def test_pause_ratio_counts_only_internal_gaps_at_least_100ms(tmp_path: Path) -> None:
    # All segment lengths are multiples of the 20 ms technical frame.
    samples = np.concatenate([
        np.zeros(int(0.5 * SR)),
        _tone(0.4, freq=220.0, amp=0.2, fade_s=0.0),
        np.zeros(int(0.3 * SR)),  # counted internal pause (>= 100 ms)
        _tone(0.5, freq=220.0, amp=0.2, fade_s=0.0),
        np.zeros(int(0.06 * SR)),  # below 100 ms: not counted
        _tone(0.3, freq=220.0, amp=0.2, fade_s=0.0),
        np.zeros(int(0.2 * SR)),
    ])
    wav = _write_samples(tmp_path / "pauses.wav", samples)
    flat, flags, errors, embedding = _metrics().measure(wav)
    _assert_flat_contract(flat, flags, errors, embedding)
    assert flat["leading_silence_s"] == pytest.approx(0.5, abs=0.021)
    assert flat["trailing_silence_s"] == pytest.approx(0.2, abs=0.021)
    assert flat["longest_internal_silence_s"] == pytest.approx(0.3, abs=0.021)
    expected = 0.3 / (0.4 + 0.3 + 0.5 + 0.06 + 0.3)
    assert flat["pause_ratio"] == pytest.approx(expected, abs=1e-3)
    assert not any(item.startswith("not_applicable:technical:pause_ratio") for item in errors)

    meta = _metrics().metadata()
    pause_meta = meta["technical"]["pause_ratio"]
    assert "pause_ratio" in meta["metric_keys"]
    assert pause_meta["metric_key"] == "pause_ratio"
    assert pause_meta["min_pause_s"] == 0.1
    assert "duration_s" in pause_meta["definition"]
    assert "leading_silence_s" in pause_meta["definition"]
    assert "trailing_silence_s" in pause_meta["definition"]
    assert pause_meta["silence_frame_dbfs"] == -45.0
    assert pause_meta["frame_ms"] == 20.0
    assert pause_meta["all_silent_result"] == "not_applicable"


def test_pause_ratio_zero_without_internal_gaps(tmp_path: Path) -> None:
    samples = np.concatenate([
        np.zeros(int(0.2 * SR)),
        _tone(0.5, freq=220.0, amp=0.2, fade_s=0.0),
        np.zeros(int(0.1 * SR)),
    ])
    wav = _write_samples(tmp_path / "continuous.wav", samples)
    flat, flags, errors, embedding = _metrics().measure(wav)
    _assert_flat_contract(flat, flags, errors, embedding)
    assert flat["pause_ratio"] == 0.0
    assert not any(item.startswith("not_applicable:technical:pause_ratio") for item in errors)


def test_pause_ratio_not_applicable_when_all_silent(tmp_path: Path) -> None:
    wav = _write_samples(tmp_path / "silent.wav", np.zeros(int(0.5 * SR), dtype=np.float64))
    flat, flags, errors, embedding = _metrics().measure(wav)
    _assert_flat_contract(flat, flags, errors, embedding)
    assert flat["pause_ratio"] is None
    assert "not_applicable:technical:pause_ratio_all_silent" in errors


def test_missing_and_invalid_audio_errors(tmp_path: Path) -> None:
    metrics = _metrics()
    missing = tmp_path / "missing.wav"
    flat, flags, errors, embedding = metrics.measure(missing)
    _assert_flat_contract(flat, flags, errors, embedding)
    assert all(value is None for value in flat.values())
    assert flags == []
    assert any(item.startswith("error:technical:audio_missing") for item in errors)
    assert "unavailable:f0:disabled" in errors

    invalid = tmp_path / "invalid.wav"
    invalid.write_bytes(b"not a wav file")
    flat2, flags2, errors2, embedding2 = metrics.measure(invalid)
    _assert_flat_contract(flat2, flags2, errors2, embedding2)
    assert all(value is None for value in flat2.values())
    assert any(item.startswith("error:technical:") for item in errors2)


def test_empty_wav_is_not_applicable(tmp_path: Path) -> None:
    empty = tmp_path / "empty.wav"
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        wav.writeframes(b"")
    empty.write_bytes(buffer.getvalue())
    flat, flags, errors, embedding = _metrics().measure(empty)
    _assert_flat_contract(flat, flags, errors, embedding)
    assert "not_applicable:technical:empty_audio" in errors
    assert flat["duration_s"] == 0.0
    assert flat["peak_dbfs"] is None
    assert embedding is None


def test_f0_tone_and_unavailable_or_na(tmp_path: Path) -> None:
    wav = _write_samples(tmp_path / "tone.wav", _tone(1.0, freq=220.0, amp=0.2))
    flat, flags, errors, embedding = _metrics(f0=True).measure(wav)
    _assert_flat_contract(flat, flags, errors, embedding)
    if extended_common.module_available("parselmouth"):
        assert flat["f0_median_hz"] is not None
        assert 195.0 <= flat["f0_median_hz"] <= 245.0
        assert flat["f0_voiced_fraction"] is not None and flat["f0_voiced_fraction"] > 0.5
        assert flat["f0_p10_hz"] is not None and flat["f0_p90_hz"] is not None
        assert flat["f0_p10_hz"] <= flat["f0_median_hz"] <= flat["f0_p90_hz"]
        assert flat["f0_range_st"] is not None and flat["f0_range_st"] >= 0.0
        assert not any(item.startswith("unavailable:f0:") for item in errors)
        assert not any(flag["code"] == "f0_jump" for flag in flags)
    else:
        assert flat["f0_median_hz"] is None
        assert any(item.startswith("unavailable:f0:package_missing") for item in errors)

    tiny = _write_samples(tmp_path / "tiny.wav", _tone(0.02))
    flat_tiny, _, errors_tiny, _ = _metrics(f0=True).measure(tiny)
    assert flat_tiny["f0_median_hz"] is None
    if extended_common.module_available("parselmouth"):
        assert "not_applicable:f0:too_short" in errors_tiny
    else:
        assert any(item.startswith("unavailable:f0:package_missing") for item in errors_tiny)


def test_f0_silence_no_voiced_frames(tmp_path: Path) -> None:
    if not extended_common.module_available("parselmouth"):
        pytest.skip("parselmouth not installed")
    wav = _write_samples(tmp_path / "silence.wav", np.zeros(int(0.5 * SR), dtype=np.float64))
    flat, flags, errors, _ = _metrics(f0=True).measure(wav)
    _assert_flat_contract(flat, flags, errors, None)
    assert flat["f0_median_hz"] is None
    assert flat["f0_voiced_fraction"] == 0.0
    assert any(item == "not_applicable:f0:no_voiced_frames" for item in errors)


def test_f0_jump_pure_helper() -> None:
    events = extended_f0.f0_jump_events([200.0, 200.0, 400.0, 400.0], [0.0, 0.01, 0.02, 0.03])
    assert len(events) == 1
    event = events[0]
    assert event["jump_st"] == pytest.approx(12.0, abs=0.01)
    assert event["start_s"] == pytest.approx(0.01)
    assert event["end_s"] == pytest.approx(0.02)
    assert event["time_s"] == pytest.approx(0.02)
    # Unvoiced frame between voiced frames breaks adjacency.
    assert extended_f0.f0_jump_events([200.0, 0.0, 400.0], [0.0, 0.01, 0.02]) == []
    # Small step below threshold.
    assert extended_f0.f0_jump_events([200.0, 210.0], [0.0, 0.01]) == []


def test_speaker_window_plan_and_drift_summary() -> None:
    assert extended_speaker.window_plan(5.9) == []
    assert extended_speaker.window_plan(6.0) == [(0.0, 4.0), (2.0, 6.0)]
    plan = extended_speaker.window_plan(10.0)
    assert len(plan) == 4
    assert plan[0] == (0.0, 4.0)
    assert plan[-1] == (6.0, 10.0)

    windows = [(0.0, 4.0), (2.0, 6.0), (4.0, 8.0)]
    vectors = [np.array([1.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    summary, flags = extended_speaker.drift_summary(
        vectors,
        windows,
        np.array([1.0, 0.0]),
        threshold=0.7,
        duration_s=8.0,
    )
    assert summary["speaker_drift_window_count"] == 3.0
    assert summary["speaker_drift_min_adjacent_cos"] == pytest.approx(0.0, abs=1e-6)
    assert summary["speaker_drift_mean_adjacent_cos"] == pytest.approx(0.5, abs=1e-6)
    assert summary["speaker_drift_min_to_full_cos"] == pytest.approx(0.0, abs=1e-6)
    assert len(flags) == 1
    flag = flags[0]
    assert flag["component"] == "speaker"
    assert flag["code"] == "speaker_drift"
    assert flag["candidate_defect"] == "F"
    assert flag["start_s"] == pytest.approx(2.0)
    assert flag["end_s"] == pytest.approx(8.0)
    assert flag["value"] == pytest.approx(0.0, abs=1e-6)

    stable_vectors = [np.array([1.0, 0.0])] * 3
    stable_summary, stable_flags = extended_speaker.drift_summary(
        stable_vectors,
        windows,
        np.array([1.0, 0.0]),
    )
    assert stable_summary["speaker_drift_min_adjacent_cos"] == pytest.approx(1.0)
    assert stable_summary["speaker_drift_mean_adjacent_cos"] == pytest.approx(1.0)
    assert stable_summary["speaker_drift_min_to_full_cos"] == pytest.approx(1.0)
    assert stable_flags == []


def test_optional_backends_missing_weights(tmp_path: Path) -> None:
    wav = _write_samples(tmp_path / "tone.wav", _tone(0.6))
    speaker_dir = tmp_path / "speaker_missing"
    nisqa_dir = tmp_path / "nisqa_missing"
    nisqa_dir.mkdir()
    flat, flags, errors, embedding = _metrics(
        speaker_dir=speaker_dir,
        nisqa_dir=nisqa_dir,
    ).measure(wav)
    _assert_flat_contract(flat, flags, errors, embedding)
    assert embedding is None
    assert any(item.startswith("unavailable:speaker:weights_missing:") for item in errors)
    assert any(item.startswith("unavailable:nisqa:files_missing:") for item in errors)
    assert flat["nisqa_mos"] is None
    assert flat["nisqa_noisiness"] is None
    assert flat["nisqa_discontinuity"] is None
    assert flat["nisqa_coloration"] is None
    assert flat["nisqa_loudness"] is None
    assert flat["speaker_drift_window_count"] is None


def test_nisqa_dummy_files_fail_hash_verification(tmp_path: Path) -> None:
    wav = _write_samples(tmp_path / "tone.wav", _tone(0.6))
    nisqa_dir = tmp_path / "nisqa"
    (nisqa_dir / "src" / "nisqa").mkdir(parents=True)
    (nisqa_dir / "src" / "weights").mkdir(parents=True)
    (nisqa_dir / "src" / "nisqa" / "NISQA_lib.py").write_bytes(b"dummy-nisqa-code")
    (nisqa_dir / "src" / "weights" / "nisqa.tar").write_bytes(b"dummy-nisqa-weights")
    flat, flags, errors, embedding = _metrics(nisqa_dir=nisqa_dir).measure(wav)
    _assert_flat_contract(flat, flags, errors, embedding)
    assert flat["nisqa_mos"] is None
    assert any(item.startswith("error:nisqa:code_hash_mismatch:") for item in errors)
    meta = _metrics(nisqa_dir=nisqa_dir).metadata()
    assert meta["backends"]["nisqa"]["status"] == "code_hash_mismatch"
    assert meta["backends"]["nisqa"]["params"]["torch_load_weights_only"] is True


@pytest.mark.skipif(
    not os.environ.get("EXTENDED_AUDIO_NISQA_DIR"),
    reason="EXTENDED_AUDIO_NISQA_DIR is not set",
)
def test_nisqa_f0_end_to_end_when_configured(tmp_path: Path) -> None:
    nisqa_dir = Path(os.environ["EXTENDED_AUDIO_NISQA_DIR"])
    wav = _write_samples(tmp_path / "tone.wav", _tone(1.0, freq=220.0, amp=0.25))
    flat, flags, errors, embedding = _metrics(f0=True, nisqa_dir=nisqa_dir).measure(wav)
    _assert_flat_contract(flat, flags, errors, embedding)
    for key in extended_mos.NISQA_METRIC_KEYS:
        assert flat[key] is not None and math.isfinite(flat[key])
    assert not any(item.startswith("error:nisqa:") for item in errors)
    assert not any(item.startswith("unavailable:nisqa:") for item in errors)
    if extended_common.module_available("parselmouth"):
        assert flat["f0_median_hz"] is not None
        assert 195.0 <= flat["f0_median_hz"] <= 245.0
        assert not any(item.startswith("error:f0:") or item.startswith("unavailable:f0:") for item in errors)


def test_speaker_dummy_weights_fail_closed(tmp_path: Path) -> None:
    wav = _write_samples(tmp_path / "tone.wav", _tone(0.6))
    speaker_dir = tmp_path / "speaker"
    (speaker_dir / "speaker_similarity" / "wavlm_large").mkdir(parents=True)
    (speaker_dir / "speaker_similarity" / "wavlm_large_finetune.pth").write_bytes(b"dummy")
    (speaker_dir / "speaker_similarity" / "wavlm_large" / "wavlm_large.pt").write_bytes(b"dummy")
    flat, flags, errors, embedding = _metrics(speaker_dir=speaker_dir).measure(wav)
    _assert_flat_contract(flat, flags, errors, embedding)
    assert embedding is None
    assert flat["speaker_drift_window_count"] is None
    assert any(
        item.startswith("error:speaker:weights_hash_mismatch:speaker_similarity:")
        for item in errors
    )


def test_resampler_metadata_fixed_before_measure_and_no_linear_fallback(monkeypatch) -> None:
    meta = _metrics().metadata()
    resampler = meta["resampler"]
    assert resampler["name"] == extended_common.RESAMPLER_NAME
    assert resampler["package"] == "torchaudio"
    assert resampler["version"] == extended_common.package_version(("torchaudio",))
    assert resampler["mechanism"] == extended_common.RESAMPLER_MECHANISM
    assert resampler["fallback"] is None
    assert resampler["targets_hz"] == {"speaker": 16000, "nisqa": 48000}
    assert meta["backends"]["speaker"]["resampler"] == resampler
    assert meta["backends"]["nisqa"]["params"]["resampler"] == resampler

    out = extended_common.resample_mono(np.zeros(22050, dtype=np.float64), 22050, 16000)
    assert out.dtype == np.float32
    assert abs(out.size - 16000) <= 1

    monkeypatch.setitem(sys.modules, "torchaudio", None)
    with pytest.raises(extended_common.ResamplerUnavailableError):
        extended_common.resample_mono(np.zeros(1024, dtype=np.float64), 22050, 16000)


@pytest.mark.parametrize(
    "component,module_name",
    [("speaker", "extended_speaker"), ("nisqa", "extended_mos")],
)
def test_resampler_unavailable_is_reported_without_fallback(monkeypatch, component, module_name) -> None:
    def fail_resample(*_args, **_kwargs):
        raise extended_common.ResamplerUnavailableError("torchaudio_unavailable:test")

    monkeypatch.setattr(extended_common, "resample_mono", fail_resample)
    if module_name == "extended_speaker":
        backend = extended_speaker.SpeakerBackend(Path("/nonexistent"))
    else:
        backend = extended_mos.NisqaBackend(Path("/nonexistent"))
    monkeypatch.setattr(backend, "preflight_error", lambda: None)
    monkeypatch.setattr(backend, "_load", lambda: True)
    result = backend.measure(np.zeros(22050, dtype=np.float64), 22050, 1.0)
    if component == "speaker":
        metrics, flags, errors, embedding = result
        assert embedding is None
    else:
        metrics, flags, errors = result
    assert all(value is None for value in metrics.values())
    assert flags == []
    assert any(item.startswith(f"unavailable:{component}:resampler_unavailable:") for item in errors)


def test_speaker_pinned_weight_hashes_and_key_validation(tmp_path: Path) -> None:
    sv = tmp_path / "sv.pth"
    ssl = tmp_path / "ssl.pt"
    sv.write_bytes(b"sv")
    ssl.write_bytes(b"ssl")
    error = extended_speaker.verify_pinned_speaker_weights(sv, ssl)
    assert error is not None
    assert error.startswith("error:speaker:weights_hash_mismatch:speaker_similarity:")
    assert extended_speaker.SPEAKER_SV_WEIGHT_SHA256 in error

    def good_fingerprint(path: Path):
        digest = (
            extended_speaker.SPEAKER_SV_WEIGHT_SHA256
            if path == sv
            else extended_speaker.SPEAKER_SSL_WEIGHT_SHA256
        )
        return {"sha256": digest, "size_bytes": 1}

    assert extended_speaker.verify_pinned_speaker_weights(sv, ssl, fingerprint=good_fingerprint) is None
    missing_error = extended_speaker.verify_pinned_speaker_weights(sv, ssl, fingerprint=lambda _p: None)
    assert missing_error == "error:speaker:weights_read_failed:speaker_similarity"

    with pytest.raises(ValueError, match="speaker_checkpoint_missing_keys"):
        extended_speaker.validate_ecapa_state_dict_keys({"a", "b"}, {"a"})
    with pytest.raises(ValueError, match="speaker_checkpoint_unexpected_keys"):
        extended_speaker.validate_ecapa_state_dict_keys({"a"}, {"a", "foreign.weight"})
    extended_speaker.validate_ecapa_state_dict_keys(
        {"a"}, {"a", "loss_calculator.projection.weight"}
    )
    with pytest.raises(ValueError, match="wavlm_checkpoint_key_mismatch"):
        extended_speaker.validate_wavlm_state_dict_keys({"a", "b"}, {"a"})
    with pytest.raises(ValueError, match="wavlm_checkpoint_key_mismatch"):
        extended_speaker.validate_wavlm_state_dict_keys({"a"}, {"a", "foreign.weight"})
    extended_speaker.validate_wavlm_state_dict_keys({"a"}, {"a"})


def test_metadata_json_safe_and_reproducible(tmp_path: Path) -> None:
    speaker_dir = tmp_path / "speaker"
    (speaker_dir / "speaker_similarity" / "wavlm_large").mkdir(parents=True)
    sv = speaker_dir / "speaker_similarity" / "wavlm_large_finetune.pth"
    ssl = speaker_dir / "speaker_similarity" / "wavlm_large" / "wavlm_large.pt"
    sv.write_bytes(b"sv-dummy")
    ssl.write_bytes(b"ssl-dummy")
    nisqa_dir = tmp_path / "nisqa"
    (nisqa_dir / "src" / "nisqa").mkdir(parents=True)
    (nisqa_dir / "src" / "weights").mkdir(parents=True)
    code_path = nisqa_dir / "src" / "nisqa" / "NISQA_lib.py"
    code_path.write_bytes(b"nisqa-code-dummy")
    nisqa_weight = nisqa_dir / "src" / "weights" / "nisqa.tar"
    nisqa_weight.write_bytes(b"nisqa-weights-dummy")

    metrics = _metrics(f0=True, speaker_dir=speaker_dir, nisqa_dir=nisqa_dir)
    meta = metrics.metadata()
    encoded = json.dumps(meta, ensure_ascii=False, allow_nan=False, sort_keys=True)
    assert isinstance(encoded, str)
    assert meta["config"]["f0"] is True
    assert meta["config"]["speaker_dir"] == speaker_dir.as_posix()
    assert meta["config"]["device"] == "cuda"
    assert meta["safety"]["torch_device"] == "cuda"
    assert meta["safety"]["cpu_fallback"] is False
    assert meta["backends"]["speaker"]["device"] == "cuda"
    assert meta["backends"]["nisqa"]["device"] == "cuda"
    assert meta["metric_keys"] == list(extended_audio.METRIC_KEYS)
    assert meta["safety"]["auto_downloads"] is False
    assert meta["safety"]["torch_load_weights_only"] is True
    assert meta["safety"]["executes_code_from_input_dirs"] == "pinned_sha256_verified_only"
    assert meta["safety"]["unavailable_metrics_substituted"] is False
    assert meta["algorithm_versions"]["extended_audio"] == extended_audio.EXTENDED_ALGO_VERSION

    expected_hashes = {
        hashlib.sha256(data).hexdigest()
        for data in (b"sv-dummy", b"ssl-dummy", b"nisqa-code-dummy", b"nisqa-weights-dummy")
    }
    found_hashes = set()
    for entry in meta["backends"]["speaker"]["weight_files"]:
        if entry.get("present") and entry.get("sha256"):
            found_hashes.add(entry["sha256"])
    for group in ("code_files", "weight_files"):
        for entry in meta["backends"]["nisqa"][group]:
            if entry.get("present") and entry.get("sha256"):
                found_hashes.add(entry["sha256"])
    assert expected_hashes == found_hashes
    assert meta["backends"]["nisqa"]["status"] == "code_hash_mismatch"
    assert meta["backends"]["speaker"]["status"] == "weights_hash_mismatch"
    speaker_entries = meta["backends"]["speaker"]["weight_files"]
    assert {entry["expected_sha256"] for entry in speaker_entries} == {
        extended_speaker.SPEAKER_SV_WEIGHT_SHA256,
        extended_speaker.SPEAKER_SSL_WEIGHT_SHA256,
    }
    assert meta["backends"]["f0"]["params"]["jump_threshold_st"] == extended_f0.F0_JUMP_THRESHOLD_ST
    assert meta["backends"]["speaker"]["params"]["window_s"] == extended_speaker.SPEAKER_WINDOW_S
    assert meta["backends"]["nisqa"]["output_order"] == list(extended_mos.NISQA_METRIC_KEYS)
    assert meta == metrics.metadata()


def _fake_torch_cuda(available) -> types.ModuleType:
    module = types.ModuleType("torch")
    module.cuda = types.SimpleNamespace(is_available=available)  # type: ignore[attr-defined]
    return module


def test_torch_cuda_status_requires_cuda(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch_cuda(lambda: False))
    assert extended_common.torch_cuda_status() == ("cuda_unavailable", "cuda_unavailable")
    monkeypatch.setitem(sys.modules, "torch", _fake_torch_cuda(lambda: True))
    assert extended_common.torch_cuda_status() == ("ready", None)

    def broken() -> bool:
        raise RuntimeError("cuda check exploded")

    monkeypatch.setitem(sys.modules, "torch", _fake_torch_cuda(broken))
    status, reason = extended_common.torch_cuda_status()
    assert status == "cuda_unavailable"
    assert reason is not None and reason.startswith("cuda_check_failed:")


def test_backends_fail_on_cuda_unavailable_without_cpu_fallback(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch_cuda(lambda: False))
    monkeypatch.setattr(extended_common, "missing_modules", lambda _names: [])

    speaker_dir = tmp_path / "speaker"
    (speaker_dir / "speaker_similarity" / "wavlm_large").mkdir(parents=True)
    sv = speaker_dir / "speaker_similarity" / "wavlm_large_finetune.pth"
    ssl = speaker_dir / "speaker_similarity" / "wavlm_large" / "wavlm_large.pt"
    sv.write_bytes(b"sv")
    ssl.write_bytes(b"ssl")

    def good_fingerprint(path: Path):
        digest = (
            extended_speaker.SPEAKER_SV_WEIGHT_SHA256
            if path == sv
            else extended_speaker.SPEAKER_SSL_WEIGHT_SHA256
        )
        return {"sha256": digest, "size_bytes": 1}

    speaker = extended_speaker.SpeakerBackend(speaker_dir, fingerprint=good_fingerprint)
    assert speaker.preflight_error() == "unavailable:speaker:cuda_unavailable"
    assert speaker.metadata()["status"] == "cuda_unavailable"

    nisqa_dir = tmp_path / "nisqa"
    (nisqa_dir / "src" / "nisqa").mkdir(parents=True)
    (nisqa_dir / "src" / "weights").mkdir(parents=True)
    (nisqa_dir / "src" / "nisqa" / "NISQA_lib.py").write_bytes(b"code")
    (nisqa_dir / "src" / "weights" / "nisqa.tar").write_bytes(b"weights")
    nisqa = extended_mos.NisqaBackend(nisqa_dir, fingerprint=lambda p: {"sha256": extended_mos.NISQA_WEIGHTS_SHA256})
    monkeypatch.setattr(nisqa, "_verify_code", lambda: (True, None))
    assert nisqa.preflight_error() == "unavailable:nisqa:cuda_unavailable"
    assert nisqa.metadata()["status"] == "cuda_unavailable"


def test_metadata_disabled_backends(tmp_path: Path) -> None:
    meta = _metrics().metadata()
    json.dumps(meta, ensure_ascii=False, allow_nan=False, sort_keys=True)
    for name in ("f0", "speaker", "nisqa"):
        assert meta["backends"][name]["status"] == "disabled"
        assert meta["backends"][name]["enabled"] is False
