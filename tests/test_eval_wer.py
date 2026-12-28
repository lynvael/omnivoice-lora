"""ASR device policy tests: CUDA is required, CPU is never a silent fallback."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from mita.data import transcribe_stt
from mita.eval import wer


def _fake_whisper(factory):
    module = types.ModuleType("faster_whisper")
    module.WhisperModel = factory
    return module


def test_load_asr_returns_cuda_float16(monkeypatch) -> None:
    calls = []

    class FakeModel:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

        def transcribe(self, *_args, **_kwargs):
            return iter(()), types.SimpleNamespace()

    monkeypatch.setitem(sys.modules, "faster_whisper", _fake_whisper(FakeModel))
    model, device, compute = wer.load_asr()
    assert isinstance(model, FakeModel)
    assert (device, compute) == ("cuda", "float16")
    assert calls == [(("large-v3",), {"device": "cuda", "compute_type": "float16"})]


def test_load_asr_cuda_init_failure_raises_without_cpu_fallback(monkeypatch) -> None:
    calls = []

    class FakeModel:
        def __init__(self, *args, **kwargs):
            calls.append(kwargs)
            if kwargs.get("device") == "cuda":
                raise RuntimeError("no CUDA driver")

    monkeypatch.setitem(sys.modules, "faster_whisper", _fake_whisper(FakeModel))
    with pytest.raises(RuntimeError, match="CUDA ASR init failed.*CUDA is required.*no CPU fallback"):
        wer.load_asr()
    assert calls == [{"device": "cuda", "compute_type": "float16"}]


def test_load_asr_cuda_first_op_failure_raises_without_cpu_fallback(monkeypatch) -> None:
    calls = []

    class FakeModel:
        def __init__(self, *args, **kwargs):
            calls.append(kwargs)

        def transcribe(self, *_args, **_kwargs):
            def failing():
                raise RuntimeError("CUDA out of memory")
                yield  # pragma: no cover

            return failing(), types.SimpleNamespace()

    monkeypatch.setitem(sys.modules, "faster_whisper", _fake_whisper(FakeModel))
    with pytest.raises(RuntimeError, match="CUDA out of memory.*CUDA is required"):
        wer.load_asr()
    assert calls == [{"device": "cuda", "compute_type": "float16"}]


def _setup_transcribe_inputs(tmp_path: Path, monkeypatch) -> None:
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"id": "c1", "category": "game", "audio_relpath": "a.wav", "is_mita": True}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(transcribe_stt, "MANIFEST", manifest)
    monkeypatch.setattr(transcribe_stt, "OUT", tmp_path / "manifest_stt.jsonl")


def test_transcribe_stt_default_cuda_failure_raises(monkeypatch, tmp_path) -> None:
    _setup_transcribe_inputs(tmp_path, monkeypatch)
    calls = []

    class FakeModel:
        def __init__(self, *args, **kwargs):
            calls.append(kwargs)
            raise RuntimeError("no CUDA driver")

    monkeypatch.setitem(sys.modules, "faster_whisper", _fake_whisper(FakeModel))
    monkeypatch.setattr(sys, "argv", ["transcribe_stt.py"])
    with pytest.raises(RuntimeError, match="CUDA ASR init failed.*--device cpu"):
        transcribe_stt.main()
    assert calls == [{"device": "cuda", "compute_type": "float16"}]
    assert not (tmp_path / "manifest_stt.jsonl").exists()


def test_transcribe_stt_explicit_cpu_is_opt_in(monkeypatch, tmp_path) -> None:
    _setup_transcribe_inputs(tmp_path, monkeypatch)
    calls = []

    class FakeModel:
        def __init__(self, *args, **kwargs):
            calls.append(kwargs)

        def transcribe(self, *_args, **_kwargs):
            return iter(()), types.SimpleNamespace()

    monkeypatch.setitem(sys.modules, "faster_whisper", _fake_whisper(FakeModel))
    monkeypatch.setattr(sys, "argv", ["transcribe_stt.py", "--device", "cpu"])
    transcribe_stt.main()
    assert calls == [{"device": "cpu", "compute_type": "int8", "cpu_threads": 8}]
    assert (tmp_path / "manifest_stt.jsonl").is_file()
