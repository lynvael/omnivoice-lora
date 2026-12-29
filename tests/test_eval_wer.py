"""ASR device policy tests: CUDA is required, CPU is never a silent fallback."""

from __future__ import annotations

import json
import os
import sys
import types
from importlib.metadata import version
from pathlib import Path

import pytest

from mita import paths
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


def test_wer_result_records_installed_faster_whisper_version(tmp_path: Path, monkeypatch) -> None:
    assert wer.FASTER_WHISPER_VERSION == version("faster-whisper")
    phrases = tmp_path / "phrases.jsonl"
    phrases.write_text(
        json.dumps({"id": "p01", "text": "Привет", "text_ref": "привет"}) + "\n",
        encoding="utf-8",
    )
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    (audio_dir / "p01.wav").write_bytes(b"RIFF-fake")
    out = tmp_path / "out" / "v.wer.json"

    class FakeModel:
        def transcribe(self, *_args, **_kwargs):
            return iter(()), types.SimpleNamespace(duration=1.0)

    monkeypatch.setattr(wer, "verify_frozen", lambda path, allow_drift: None)
    monkeypatch.setattr(wer, "load_asr", lambda: (FakeModel(), "cuda", "float16"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wer.py",
            "--phrases",
            str(phrases),
            "--audio-dir",
            str(audio_dir),
            "--out",
            str(out),
            "--variant",
            "v",
        ],
    )
    wer.main()
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["asr"]["faster_whisper_version"] == version("faster-whisper")
    assert doc["asr"]["model"] == wer.MODEL_NAME
    assert doc["normalisation"]["num2words_version"] == wer.NUM2WORDS_VERSION


def test_wer_windows_cuda_dll_path_is_win32_only(tmp_path: Path) -> None:
    from mita.eval import wer

    pkg_bin = tmp_path / "Lib" / "site-packages" / "nvidia" / "cublas" / "bin"
    pkg_bin.mkdir(parents=True)
    env = {"PATH": "base-path"}
    assert wer.configure_windows_cuda_dlls("linux", tmp_path, env) == []
    assert env["PATH"] == "base-path"

    added = wer.configure_windows_cuda_dlls("win32", tmp_path, env)
    assert added == [pkg_bin]
    assert env["PATH"].startswith(str(pkg_bin) + os.pathsep)
    assert env["PATH"].endswith("base-path")


def test_run_eval_project_python_resolves_by_platform(tmp_path: Path) -> None:
    from mita.eval import run_eval

    assert run_eval._venv_python(tmp_path, "win32") == tmp_path / "Scripts" / "python.exe"
    assert run_eval._venv_python(tmp_path, "linux") == tmp_path / "bin" / "python"
    if sys.platform == "win32":
        assert run_eval.PROJECT_PYTHON == paths.venv_root() / "Scripts" / "python.exe"
    else:
        assert run_eval.PROJECT_PYTHON == paths.venv_root() / "bin" / "python"


def _fake_venv_with_cuda_libs(tmp_path: Path) -> tuple[Path, Path, Path]:
    base = tmp_path / "venv"
    cublas = base / "lib" / "python3.12" / "site-packages" / "nvidia" / "cublas" / "lib"
    cudnn = base / "lib" / "python3.12" / "site-packages" / "nvidia" / "cudnn" / "lib"
    cublas.mkdir(parents=True)
    cudnn.mkdir(parents=True)
    (cublas / "libcublasLt.so.12").write_bytes(b"lt")
    (cublas / "libcublas.so.12").write_bytes(b"cublas")
    (cudnn / "libcudnn.so.9").write_bytes(b"cudnn")
    return base, cublas, cudnn


def test_posix_cuda_lib_dirs_are_posix_only(tmp_path: Path) -> None:
    base, cublas, cudnn = _fake_venv_with_cuda_libs(tmp_path)
    assert wer.posix_cuda_lib_dirs(base, "win32") == []
    assert wer.posix_cuda_lib_dirs(base, "linux") == [cublas, cudnn]
    # fake venv without nvidia packages -> empty
    empty = tmp_path / "empty_venv"
    empty.mkdir()
    assert wer.posix_cuda_lib_dirs(empty, "linux") == []


def test_with_posix_cuda_libs_env_prepends_and_dedupes(tmp_path: Path) -> None:
    base, cublas, cudnn = _fake_venv_with_cuda_libs(tmp_path)
    env = {"PATH": "bin", "LD_LIBRARY_PATH": f"/system/lib{os.pathsep}/system/lib"}
    updated = wer.with_posix_cuda_libs_env(env, base, "linux")
    assert updated is not env
    assert env == {"PATH": "bin", "LD_LIBRARY_PATH": f"/system/lib{os.pathsep}/system/lib"}
    parts = updated["LD_LIBRARY_PATH"].split(os.pathsep)
    assert parts == [str(cublas), str(cudnn), "/system/lib"]
    assert updated["PATH"] == "bin"

    no_dirs = wer.with_posix_cuda_libs_env({"PATH": "bin"}, tmp_path / "none", "linux")
    assert no_dirs == {"PATH": "bin"}
    assert "LD_LIBRARY_PATH" not in no_dirs
    win = wer.with_posix_cuda_libs_env({"PATH": "bin"}, base, "win32")
    assert win == {"PATH": "bin"}


def test_preload_posix_cuda_libs_order_and_explicit_failure(tmp_path: Path) -> None:
    base, cublas, cudnn = _fake_venv_with_cuda_libs(tmp_path)
    calls: list[str] = []

    def loader(path: Path) -> object:
        calls.append(str(path))
        return object()

    loaded = wer.preload_posix_cuda_libs(base, "linux", loader=loader)
    assert calls == [
        str(cublas / "libcublasLt.so.12"),
        str(cublas / "libcublas.so.12"),
        str(cudnn / "libcudnn.so.9"),
    ]
    assert loaded == calls

    def failing_loader(path: Path) -> object:
        raise OSError("cannot open shared object")

    with pytest.raises(RuntimeError, match="CUDA library preload failed"):
        wer.preload_posix_cuda_libs(base, "linux", loader=failing_loader)
    assert wer.preload_posix_cuda_libs(base, "win32", loader=failing_loader) == []


def test_load_asr_runs_posix_cuda_preload_before_import(monkeypatch) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(wer, "preload_posix_cuda_libs", lambda *a, **k: calls.append((a, k)) or [])

    class FakeModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, *_args, **_kwargs):
            return iter(()), types.SimpleNamespace()

    monkeypatch.setitem(sys.modules, "faster_whisper", _fake_whisper(FakeModel))
    wer.load_asr()
    assert len(calls) == 1


def test_stage_wer_passes_posix_cuda_libs_env(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from mita.eval import run_eval as reval
    from mita.eval import wer as wer_mod

    fake_lib = tmp_path / "nvidia" / "cublas" / "lib"
    fake_lib.mkdir(parents=True)
    monkeypatch.setattr(wer_mod, "posix_cuda_lib_dirs", lambda *a, **k: [fake_lib])
    monkeypatch.setenv("LD_LIBRARY_PATH", "/sys/lib")

    captured: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        captured["env"] = kwargs.get("env")
        out_path = cmd[cmd.index("--out") + 1]
        Path(out_path).write_text(json.dumps({"wer_pct": 0.0, "per_phrase": []}), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(reval.subprocess, "run", fake_run)
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    args = SimpleNamespace(phrases="eval/phrases.jsonl", audio_dir=str(audio_dir), limit=0)
    result, wall = reval.stage_wer(args, audio_dir, results_dir, "v1")
    assert result["wer_pct"] == 0.0
    assert wall >= 0.0
    env = captured["env"]
    assert isinstance(env, dict)
    parts = env["LD_LIBRARY_PATH"].split(os.pathsep)
    assert parts[0] == str(fake_lib)
    assert parts[-1] == "/sys/lib"
    assert "PATH" in env
