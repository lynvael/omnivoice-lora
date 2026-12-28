"""Offline tests for mita.eval.eval_gguf CUDA defaults (no torch/omnivoice in .venv)."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest


def _install_omnivoice_stubs() -> None:
    try:
        import omnivoice.models.omnivoice  # noqa: F401

        return
    except Exception:
        pass

    def mod(name: str, **attrs: Any) -> types.ModuleType:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    class _OmniVoice:
        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("stub OmniVoice.from_pretrained must be monkeypatched")

    omnivoice = mod("omnivoice")
    omnivoice.__path__ = []  # type: ignore[attr-defined]
    utils = mod("omnivoice.utils")
    utils.__path__ = []  # type: ignore[attr-defined]
    vd = mod("omnivoice.utils.voice_design", _INSTRUCT_ALL_VALID=set())
    lora = mod("omnivoice.utils.lora", load_lora_adapter=lambda model, path: model)
    models = mod("omnivoice.models")
    models.__path__ = []  # type: ignore[attr-defined]
    om = mod(
        "omnivoice.models.omnivoice",
        OmniVoice=_OmniVoice,
        _resolve_instruct=lambda x: x,
    )
    omnivoice.utils = utils
    utils.voice_design = vd
    utils.lora = lora
    omnivoice.models = models
    models.omnivoice = om


_install_omnivoice_stubs()

from mita import paths  # noqa: E402
from mita.eval import eval_gguf  # noqa: E402


def _write_release(repo: Path, build_id: str = "build-x") -> None:
    pointer = repo / "artifacts" / "releases" / "current.json"
    pointer.parent.mkdir(parents=True)
    pointer.write_text(
        json.dumps({"schema_version": 1, "release_id": "r", "build_id": build_id}),
        encoding="utf-8",
    )


def _expected_cuda_bin(repo: Path, build_id: str = "build-x") -> Path:
    return (
        repo
        / "artifacts"
        / "models"
        / build_id
        / "build"
        / eval_gguf.package_platform_name()
        / "cuda"
        / f"omnivoice-tts{eval_gguf.EXE_SUFFIX}"
    )


def test_default_tts_bin_and_device_resolve_to_cuda_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    _write_release(repo)
    expected = _expected_cuda_bin(repo)

    assert eval_gguf.default_tts_bin() == expected
    args = eval_gguf.build_parser().parse_args(["--variant", "v"])
    assert Path(args.tts_bin) == expected
    assert args.device == "CUDA0"
    assert args.device == eval_gguf.DEFAULT_DEVICE
    assert "cuda" in Path(args.tts_bin).parts
    assert "vulkan" not in Path(args.tts_bin).parts


def test_repo_parser_defaults_to_cuda_binary_and_device() -> None:
    args = eval_gguf.build_parser().parse_args(["--variant", "v"])
    assert args.device == "CUDA0"
    assert Path(args.tts_bin) == eval_gguf.default_tts_bin()
    assert "cuda" in Path(args.tts_bin).parts
    assert "vulkan" not in Path(args.tts_bin).parts


def test_missing_default_cuda_binary_fails_loudly_without_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    _write_release(repo)
    expected = _expected_cuda_bin(repo)
    assert not expected.exists()

    monkeypatch.setattr(eval_gguf, "check_frozen_phrases", lambda path: None)
    monkeypatch.setattr(
        eval_gguf,
        "read_phrases",
        lambda path, limit: [{"id": "p01", "text": "Привет", "_index": 0}],
    )
    base = tmp_path / "base.gguf"
    codec = tmp_path / "codec.gguf"
    phrases = tmp_path / "phrases.jsonl"
    base.write_bytes(b"base")
    codec.write_bytes(b"codec")
    phrases.write_text('{"id": "p01", "text": "Привет"}\n', encoding="utf-8")
    out_dir = tmp_path / "audio"
    results_dir = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_gguf.py",
            "--variant",
            "v",
            "--base-gguf",
            str(base),
            "--codec-gguf",
            str(codec),
            "--phrases",
            str(phrases),
            "--out-dir",
            str(out_dir),
            "--results-dir",
            str(results_dir),
        ],
    )

    with pytest.raises(SystemExit) as exc:
        eval_gguf.main()
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "default CUDA tts binary not found" in err
    assert str(expected) in err
    assert "--tts-bin" in err and "--device" in err
    assert not (out_dir / "v").exists()
    assert not (results_dir / "v.json").exists()


def test_explicit_missing_tts_bin_fails_loudly_without_fallback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "vulkan" / f"omnivoice-tts{eval_gguf.EXE_SUFFIX}"
    with pytest.raises(SystemExit) as exc:
        eval_gguf.resolve_tts_bin(str(missing))
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "tts binary not found" in err
    assert str(missing) in err
    assert "--tts-bin" in err


def test_build_gen_meta_reports_cuda_backend_and_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    phrases = tmp_path / "phrases.jsonl"
    phrases.write_text('{"id": "p01", "text": "Привет"}\n', encoding="utf-8")
    base = tmp_path / "base.gguf"
    codec = tmp_path / "codec.gguf"
    tts_bin = tmp_path / "omnivoice-tts"
    base.write_bytes(b"base")
    codec.write_bytes(b"codec")
    tts_bin.write_bytes(b"bin")
    monkeypatch.setattr(
        eval_gguf,
        "runtime_info",
        lambda path: {
            "binary": str(path),
            "binary_sha256": "0" * 64,
            "runtime_commit": "unknown",
            "version_line": "omnivoice.cpp test",
        },
    )
    rows = [{"id": "p01", "text": "Привет", "_index": 0}]
    render = {
        "seed_base": 1234,
        "steps": 64,
        "lang": "ru",
        "instruct": "mita",
        "device": "CUDA0",
        "per_phrase": [],
        "first_phrase_wall_s": 0.1,
        "wall_s_total": 0.2,
    }
    meta = eval_gguf.build_gen_meta(rows, phrases, base, codec, tts_bin, "CUDA0", render)
    assert meta["renderer"]["device"] == "CUDA0"
    assert meta["renderer"]["backend"] == "cuda"


PROMOTED_BUILD_ID = "20261226T000208Z-r16-s2400"
BAD_VARIANTS = [
    "",
    ".",
    "..",
    "../victim",
    "..\\victim",
    "../../victim",
    "a/b",
    "a\\b",
    "C:/victim",
    "C:\\victim",
    "/tmp/victim",
    "trailing.",
    "bad name",
    "CON",
    "con.txt",
]


def _snapshot(root: Path) -> dict[str, tuple[str, str | None]]:
    return {
        p.relative_to(root).as_posix(): (
            ("dir", None)
            if p.is_dir()
            else ("file", hashlib.sha256(p.read_bytes()).hexdigest())
        )
        for p in sorted(root.rglob("*"))
    }


def _setup_protected_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(paths, "REPO_ROOT", repo)

    eval_dir = repo / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "report.md").write_text("frozen-report", encoding="utf-8")

    inputs_dir = repo / "artifacts" / "inputs" / "eval"
    inputs_dir.mkdir(parents=True)
    (inputs_dir / "sentinel.txt").write_text("input-data", encoding="utf-8")

    build_dir = repo / "artifacts" / "models" / PROMOTED_BUILD_ID
    build_dir.mkdir(parents=True)
    (build_dir / "sentinel.txt").write_text("promoted-build", encoding="utf-8")
    releases_dir = repo / "artifacts" / "releases"
    releases_dir.mkdir(parents=True)
    release_doc = json.dumps(
        {"schema_version": 1, "release_id": "r1", "build_id": PROMOTED_BUILD_ID}
    )
    (releases_dir / "r1.json").write_text(release_doc, encoding="utf-8")
    (releases_dir / "current.json").write_text(release_doc, encoding="utf-8")
    return {
        "repo": repo,
        "eval": eval_dir,
        "inputs": inputs_dir,
        "build": build_dir,
        "models_root": repo / "artifacts" / "models",
        "releases": releases_dir,
        "artifacts": repo / "artifacts",
    }


@pytest.mark.parametrize("variant", BAD_VARIANTS)
def test_main_rejects_unsafe_variant_before_any_mutation_including_force_rmtree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    victim = tmp_path / "victim"
    victim.mkdir()
    keep = victim / "keep.txt"
    keep.write_text("untouched", encoding="utf-8")
    out_dir = tmp_path / "out"
    results_dir = tmp_path / "results"
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_gguf.py",
            "--variant",
            variant,
            "--adopt-wavs",
            str(src_dir),
            "--out-dir",
            str(out_dir),
            "--results-dir",
            str(results_dir),
            "--force",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        eval_gguf.main()

    assert exc.value.code != 0
    assert keep.read_text(encoding="utf-8") == "untouched"
    assert not out_dir.exists()
    assert not results_dir.exists()


@pytest.mark.parametrize("flag", ["--out-dir", "--results-dir"])
@pytest.mark.parametrize(
    "target_kind", ["eval", "inputs", "build", "models_root", "releases", "artifacts"]
)
def test_main_roots_refuse_protected_destinations_before_mkdir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
    target_kind: str,
) -> None:
    repo_paths = _setup_protected_repo(tmp_path, monkeypatch)
    repo = repo_paths["repo"]
    target = repo_paths[target_kind]
    before = _snapshot(repo)
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_gguf.py",
            "--variant",
            "v",
            "--adopt-wavs",
            str(src_dir),
            flag,
            str(target),
            "--force",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        eval_gguf.main()

    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "refusing to write" in err
    assert _snapshot(repo) == before
    assert not (target / "v.json").exists()
    assert not (target / "v").exists()
    promoted = repo_paths["build"] / "sentinel.txt"
    assert promoted.read_text(encoding="utf-8") == "promoted-build"


@pytest.mark.parametrize("name", ["gguf_q8_0", "lora-600", "base_native", "v1.2", "build-x"])
def test_valid_variant_names_are_accepted(name: str) -> None:
    assert eval_gguf.eval_guard.validate_variant(name) == name
    args = eval_gguf.build_parser().parse_args(["--variant", name])
    assert args.variant == name
