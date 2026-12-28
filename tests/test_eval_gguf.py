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
from mita.eval import identity as eid  # noqa: E402
from mita.model import build_manifest as bm  # noqa: E402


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


# ---- evaluation_identity + records ----


GGUF_BUILD_ID = "20261226T000208Z-gguf-test"


def _make_gguf_build(root: Path, build_id: str = GGUF_BUILD_ID) -> tuple[Path, dict[str, dict[str, Any]]]:
    build_dir = root / build_id
    files: dict[str, dict[str, Any]] = {}

    def add(rel: str, data: bytes) -> None:
        path = build_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        files[rel] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}

    add("models/model.safetensors", b"MODEL:" + build_id.encode())
    add("models_compact_pruned/model.safetensors", b"PRUNED:" + build_id.encode())
    add(f"models_gguf/{bm.GGUF_BASE_F16}", b"GGUF-F16:" + build_id.encode())
    add(f"models_gguf/{bm.GGUF_BASE_Q8}", b"GGUF-Q8:" + build_id.encode())
    add(f"models_gguf/{bm.GGUF_TOKENIZER}", b"GGUF-TOK:" + build_id.encode())
    doc = {
        "schema_version": bm.SCHEMA_VERSION,
        "build_id": build_id,
        "status": bm.STATUS_COMPLETE,
        "created_at": "2026-12-26T00:00:00+00:00",
        "inventoried_at": "2026-12-26T00:00:00+00:00",
        "provenance": {
            "status": "verified",
            "origin": bm.ORIGIN_REBUILD,
            "source": {"kind": "checkpoint", "id": "checkpoint-x", "available": True, "sha256": "a" * 64},
            "base": {"spec": "k2-fsa/OmniVoice"},
            "transformations": {"pipeline": []},
            "tool_revisions": {},
            "limitations": [],
        },
        "files": files,
    }
    assert bm.validate_manifest_doc(doc, build_dir, require_complete=False) == []
    bm.write_manifest_atomic(build_dir, doc)
    return build_dir, files


def _gguf_phrases(tmp_path: Path) -> Path:
    phrases = tmp_path / "phrases.jsonl"
    phrases.write_text(json.dumps({"id": "p01", "text": "Привет"}) + "\n", encoding="utf-8")
    return phrases


def _gguf_model_meta(build_dir: Path, files: dict[str, dict[str, Any]]) -> dict[str, Any]:
    base_rel = f"models_gguf/{bm.GGUF_BASE_Q8}"
    codec_rel = f"models_gguf/{bm.GGUF_TOKENIZER}"
    return {
        "base_gguf": str((build_dir / base_rel).resolve()),
        "base_sha256": files[base_rel]["sha256"],
        "base_bytes": files[base_rel]["bytes"],
        "codec_gguf": str((build_dir / codec_rel).resolve()),
        "codec_sha256": files[codec_rel]["sha256"],
        "codec_bytes": files[codec_rel]["bytes"],
    }


def _patch_gguf_render(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    monkeypatch.setattr(eval_gguf, "check_frozen_phrases", lambda path: None)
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

    def fake_render(
        rows, tts_bin, base_gguf, codec_gguf, out_dir, steps, seed_base, lang, instruct, device, log_path
    ):
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("render log", encoding="utf-8")
        return {
            "seed_base": seed_base,
            "steps": steps,
            "lang": lang,
            "instruct": instruct,
            "device": device,
            "per_phrase": [
                {"id": row["id"], "seed": seed_base * 1000 + row["_index"], "flags": []} for row in rows
            ],
            "first_phrase_wall_s": 0.1,
            "wall_s_total": 0.2,
        }

    monkeypatch.setattr(eval_gguf, "render_variant", fake_render)
    return []


def _gguf_argv(
    variant: str,
    phrases: Path,
    out_dir: Path,
    results_dir: Path,
    *extra: str,
) -> list[str]:
    return [
        "eval_gguf.py",
        "--variant",
        variant,
        "--phrases",
        str(phrases),
        "--out-dir",
        str(out_dir),
        "--results-dir",
        str(results_dir),
        "--skip-wer",
        "--skip-sim",
        *extra,
    ]


def test_eval_gguf_build_identity_verified_for_built_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    build_dir, files = _make_gguf_build(paths.builds_root())
    phrases = _gguf_phrases(tmp_path)
    tts_bin = tmp_path / "omnivoice-tts"
    tts_bin.write_bytes(b"bin")
    _patch_gguf_render(monkeypatch)
    out_root = tmp_path / "audio"
    results_dir = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        _gguf_argv(
            "gguf_v",
            phrases,
            out_root,
            results_dir,
            "--base-gguf",
            str(build_dir / "models_gguf" / bm.GGUF_BASE_Q8),
            "--codec-gguf",
            str(build_dir / "models_gguf" / bm.GGUF_TOKENIZER),
            "--tts-bin",
            str(tts_bin),
            "--device",
            "CPU",
        ),
    )
    eval_gguf.main()
    result = json.loads((results_dir / "gguf_v.json").read_text(encoding="utf-8"))
    identity = result["evaluation_identity"]
    assert identity == {
        "schema_version": eid.SCHEMA_VERSION,
        "kind": eid.KIND_BUILD,
        "build_id": GGUF_BUILD_ID,
        "build_manifest_sha256": hashlib.sha256(
            (build_dir / bm.MANIFEST_FILENAME).read_bytes()
        ).hexdigest(),
        "build_status": bm.STATUS_COMPLETE,
        "payload": {
            "base_gguf": f"models_gguf/{bm.GGUF_BASE_Q8}",
            "codec_gguf": f"models_gguf/{bm.GGUF_TOKENIZER}",
        },
    }
    assert eid.validate_identity_against_generation(
        identity, result["generation"], builds_root=paths.builds_root()
    ) == []
    assert result["records"] == {
        "result": "gguf_v.json",
        "index": "gguf_index.json",
        "render_log": "logs/gguf_v.render.log",
    }
    for locator in result["records"].values():
        assert not Path(locator).is_absolute()
        assert (results_dir / locator).is_file()


def test_eval_gguf_bad_manifest_fails_without_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    build_dir, _ = _make_gguf_build(paths.builds_root())
    (build_dir / bm.MANIFEST_FILENAME).unlink()
    phrases = _gguf_phrases(tmp_path)
    tts_bin = tmp_path / "omnivoice-tts"
    tts_bin.write_bytes(b"bin")
    _patch_gguf_render(monkeypatch)
    results_dir = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        _gguf_argv(
            "gguf_bad",
            phrases,
            tmp_path / "audio",
            results_dir,
            "--base-gguf",
            str(build_dir / "models_gguf" / bm.GGUF_BASE_Q8),
            "--codec-gguf",
            str(build_dir / "models_gguf" / bm.GGUF_TOKENIZER),
            "--tts-bin",
            str(tts_bin),
            "--device",
            "CPU",
        ),
    )
    with pytest.raises(SystemExit) as exc:
        eval_gguf.main()
    assert exc.value.code == 1
    assert "evaluation identity failed" in capsys.readouterr().err
    assert not (results_dir / "gguf_bad.json").exists()


def test_eval_gguf_skip_render_reuses_identity_and_legacy_omits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    build_dir, files = _make_gguf_build(paths.builds_root())
    phrases = _gguf_phrases(tmp_path)
    phrases_sha = hashlib.sha256(phrases.read_bytes()).hexdigest()
    tts_bin = tmp_path / "omnivoice-tts"
    tts_bin.write_bytes(b"bin")
    monkeypatch.setattr(eval_gguf, "check_frozen_phrases", lambda path: None)
    model_meta = _gguf_model_meta(build_dir, files)
    audio_root = tmp_path / "audio"
    legacy_model = {
        "base_gguf": model_meta["base_gguf"],
        "codec_gguf": model_meta["codec_gguf"],
    }
    for case, model in (("reuse", model_meta), ("legacy", legacy_model)):
        variant = f"gguf_{case}"
        audio_dir = audio_root / variant
        audio_dir.mkdir(parents=True)
        wav = b"RIFF-fake"
        (audio_dir / "p01.wav").write_bytes(wav)
        meta = {
            "phrases": str(phrases),
            "phrases_sha256": phrases_sha,
            "instruct": "mita",
            "language": "ru",
            "seed": 1234,
            "params": {"steps": 64, "language": "ru", "batch": 1},
            "renderer": {"kind": "test"},
            "model": model,
            "n_phrases": 1,
            "per_phrase": [
                {
                    "id": "p01",
                    "seed": 1234000,
                    "wav_sha256": hashlib.sha256(wav).hexdigest(),
                    "wav_bytes": len(wav),
                    "flags": [],
                }
            ],
        }
        (audio_dir / "generation_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        results_dir = tmp_path / f"results_{case}"
        monkeypatch.setattr(
            sys,
            "argv",
            _gguf_argv(
                variant,
                phrases,
                audio_root,
                results_dir,
                "--base-gguf",
                model_meta["base_gguf"],
                "--codec-gguf",
                model_meta["codec_gguf"],
                "--tts-bin",
                str(tts_bin),
                "--device",
                "CPU",
                "--skip-render",
            ),
        )
        eval_gguf.main()
        result = json.loads((results_dir / f"{variant}.json").read_text(encoding="utf-8"))
        assert result["reused_audio"] is True
        if case == "reuse":
            assert result["evaluation_identity"]["kind"] == eid.KIND_BUILD
            assert result["evaluation_identity"]["build_id"] == GGUF_BUILD_ID
        else:
            assert "evaluation_identity" not in result


def test_eval_gguf_adopt_does_not_infer_build_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    build_dir, files = _make_gguf_build(paths.builds_root())
    phrases = _gguf_phrases(tmp_path)
    phrases_sha = hashlib.sha256(phrases.read_bytes()).hexdigest()
    monkeypatch.setattr(eval_gguf, "check_frozen_phrases", lambda path: None)

    def fake_adopt(src_dir, audio_dir, rows, phrases_path, variant):
        audio_dir.mkdir(parents=True, exist_ok=True)
        return {
            "phrases": str(phrases_path),
            "phrases_sha256": phrases_sha,
            "instruct": "mita",
            "language": "ru",
            "seed": 1234,
            "params": {"steps": 64, "language": "ru", "batch": 1},
            "renderer": {
                "kind": "PyTorch reference audio, adopted (not rendered by this script)",
                "source_model": str(build_dir / "models"),
                "source_model_sha256": files["models/model.safetensors"]["sha256"],
            },
            "n_phrases": 1,
            "per_phrase": [{"id": "p01", "seed": 1234000, "flags": []}],
            "variant": variant,
        }

    monkeypatch.setattr(eval_gguf, "adopt_wavs", fake_adopt)
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    results_dir = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        _gguf_argv("gguf_adopt", phrases, tmp_path / "audio", results_dir, "--adopt-wavs", str(src_dir)),
    )
    eval_gguf.main()
    result = json.loads((results_dir / "gguf_adopt.json").read_text(encoding="utf-8"))
    assert result["reused_audio"] is True
    assert "evaluation_identity" not in result
    assert "render_log" not in result["records"]


def test_eval_gguf_mixed_build_external_pair_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    build_dir, _ = _make_gguf_build(paths.builds_root())
    external = tmp_path / "external" / "tokenizer.gguf"
    external.parent.mkdir(parents=True)
    external.write_bytes(b"EXTERNAL-TOK")
    phrases = _gguf_phrases(tmp_path)
    tts_bin = tmp_path / "omnivoice-tts"
    tts_bin.write_bytes(b"bin")
    _patch_gguf_render(monkeypatch)
    results_dir = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        _gguf_argv(
            "gguf_mixed",
            phrases,
            tmp_path / "audio",
            results_dir,
            "--base-gguf",
            str(build_dir / "models_gguf" / bm.GGUF_BASE_Q8),
            "--codec-gguf",
            str(external),
            "--tts-bin",
            str(tts_bin),
            "--device",
            "CPU",
        ),
    )
    with pytest.raises(SystemExit) as exc:
        eval_gguf.main()
    assert exc.value.code == 1
    assert "evaluation identity failed" in capsys.readouterr().err
    assert not (results_dir / "gguf_mixed.json").exists()
