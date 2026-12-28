"""Offline tests for explicit --base-model support (no torch/omnivoice in .venv)."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest


def _install_omnivoice_stubs() -> None:
    """Install minimal omnivoice modules when the real vendor package is unavailable."""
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
from mita.eval import eval_ladder as eld  # noqa: E402
from mita.eval import identity as eid  # noqa: E402
from mita.eval import run_eval as reval  # noqa: E402
from mita.model import build_manifest as bm  # noqa: E402
from mita.runtime import generate as gen  # noqa: E402
from mita.runtime import runtime as rt  # noqa: E402


def _gen_argv(*extra: str) -> list[str]:
    return ["--phrases", "phrases.jsonl", "--out-dir", "out", "--instruct", "mita", *extra]


def _eval_argv(*extra: str) -> list[str]:
    return ["--variant", "v", "--instruct", "mita", *extra]


# ---- CLI defaults ----

def test_eval_cli_defaults_use_artifacts_eval_outputs() -> None:
    from mita.eval import eval_gguf

    args = reval.build_parser().parse_args(["--variant", "v", "--instruct", "mita"])
    assert Path(args.phrases) == paths.eval_root() / "phrases.jsonl"
    assert Path(args.audio_root) == paths.eval_outputs_root() / "audio"
    assert Path(args.results_dir) == paths.eval_outputs_root() / "results"
    assert eld.RESULTS == paths.eval_outputs_root() / "results"
    assert eld.TEMPLATE_RESULT == paths.eval_outputs_root() / "results" / "base_mita_tag.json"
    assert eld.SELFTEST_DIR == paths.scratch_root() / "ladder_selftest"
    gguf_args = eval_gguf.build_parser().parse_args(["--variant", "v"])
    assert Path(gguf_args.out_dir) == paths.eval_outputs_root() / "audio"
    assert Path(gguf_args.results_dir) == paths.eval_outputs_root() / "results"
    assert Path(gguf_args.phrases) == paths.eval_root() / "phrases.jsonl"


# ---- CLI validation ----


@pytest.mark.parametrize(
    ("parser_factory", "argv"),
    [
        (gen.build_parser, _gen_argv("--lora-adapter", "adapter", "--base-model", "base")),
        (reval.build_parser, _eval_argv("--lora-adapter", "adapter", "--base-model", "base")),
    ],
)
def test_base_model_with_adapter_accepted(parser_factory, argv: list[str]) -> None:
    args = parser_factory().parse_args(argv)
    assert args.lora_adapter == "adapter"
    assert args.base_model == "base"


@pytest.mark.parametrize(
    ("parser_factory", "argv"),
    [
        (gen.build_parser, _gen_argv("--base-model", "base")),
        (reval.build_parser, _eval_argv("--base-model", "base")),
    ],
)
def test_base_model_without_adapter_rejected(parser_factory, argv: list[str], capsys) -> None:
    with pytest.raises(SystemExit):
        parser_factory().parse_args(argv)
    err = capsys.readouterr().err
    assert "base_model requires lora_adapter" in err


@pytest.mark.parametrize(
    ("parser_factory", "argv"),
    [
        (gen.build_parser, _gen_argv("--model", "merged", "--base-model", "base")),
        (reval.build_parser, _eval_argv("--model", "merged", "--base-model", "base")),
    ],
)
def test_base_model_with_model_rejected(parser_factory, argv: list[str], capsys) -> None:
    with pytest.raises(SystemExit):
        parser_factory().parse_args(argv)
    err = capsys.readouterr().err
    assert "base_model and model are mutually exclusive" in err


def test_generate_run_validates_before_heavy_imports(tmp_path: Path) -> None:
    kwargs = dict(phrases=str(tmp_path / "p.jsonl"), out_dir=str(tmp_path / "out"), instruct="mita")
    with pytest.raises(ValueError, match="requires lora_adapter"):
        gen.run(**kwargs, base_model="base")
    with pytest.raises(ValueError, match="mutually exclusive"):
        gen.run(**kwargs, lora_adapter="ad", model="merged", base_model="base")
    with pytest.raises(ValueError, match="mutually exclusive"):
        gen.run(**kwargs, lora_adapter="ad", model="merged")


# ---- runtime.load_model source selection ----


def _fake_torch() -> types.ModuleType:
    t = types.ModuleType("torch")
    t.float16 = "float16"  # type: ignore[attr-defined]
    t.__version__ = "0.0-test"  # type: ignore[attr-defined]
    t.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: False,
        empty_cache=lambda: None,
        get_device_name=lambda i: "fake-gpu",
    )
    return t


def test_load_model_selects_explicit_base_and_applies_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    torch_mod = _fake_torch()
    monkeypatch.setitem(sys.modules, "torch", torch_mod)

    calls: list[tuple[str, dict[str, Any]]] = []

    class RecordingOmniVoice:
        @classmethod
        def from_pretrained(cls, source: str, **kwargs: Any) -> dict[str, Any]:
            calls.append((source, kwargs))
            return {"source": source}

    monkeypatch.setattr(rt, "OmniVoice", RecordingOmniVoice)
    install_calls: list[tuple[str, str]] = []

    def fake_install(model_dir: str, device: str) -> None:
        install_calls.append((model_dir, device))
        return None

    monkeypatch.setattr(rt, "_install_cpu_first_tokenizer", fake_install)
    stripped: list[tuple[Any, str]] = []
    monkeypatch.setattr(rt, "_assert_compact_stripped", lambda loaded, d: stripped.append((loaded, d)))
    adapter_calls: list[tuple[Any, str]] = []

    def fake_lora(model: dict[str, Any], path: str) -> dict[str, Any]:
        adapter_calls.append((model, path))
        return {**model, "adapter": path}

    monkeypatch.setattr(sys.modules["omnivoice.utils.lora"], "load_lora_adapter", fake_lora)

    loaded = rt.load_model(device="cuda:0", lora_adapter="adapter", base_model="warmstart")
    assert calls[-1][0] == "warmstart"
    assert install_calls[-1] == ("warmstart", "cuda:0")
    assert adapter_calls[-1][1] == "adapter"
    assert loaded["adapter"] == "adapter"
    assert stripped == []

    # default base unchanged
    rt.load_model(device="cuda:0")
    assert calls[-1][0] == rt.MODEL_NAME
    assert install_calls[-1][0] == rt.MODEL_NAME

    # standalone merged/compact model without adapter
    adapter_count = len(adapter_calls)
    rt.load_model(device="cuda:0", model="merged")
    assert calls[-1][0] == "merged"
    assert len(adapter_calls) == adapter_count

    # compact handling follows the dir actually loaded (explicit compact base)
    def fake_install_compact(model_dir: str, device: str) -> str:
        install_calls.append((model_dir, device))
        return "orig_tok" if model_dir == "compact_base" else None

    monkeypatch.setattr(rt, "_install_cpu_first_tokenizer", fake_install_compact)
    rt.load_model(device="cuda:0", lora_adapter="adapter", base_model="compact_base")
    assert stripped[-1][1] == "compact_base"
    assert stripped[-1][0]["source"] == "compact_base"


def test_load_model_rejects_invalid_combinations() -> None:
    with pytest.raises(ValueError, match="requires lora_adapter"):
        rt.load_model(base_model="base")
    with pytest.raises(ValueError, match="mutually exclusive"):
        rt.load_model(lora_adapter="ad", model="merged", base_model="base")
    with pytest.raises(ValueError, match="mutually exclusive"):
        rt.load_model(lora_adapter="ad", model="merged")


# ---- generate meta ----


def test_base_model_identity_skips_compact_and_missing(tmp_path: Path) -> None:
    assert gen.base_model_identity("k2-fsa/OmniVoice") == {}
    empty = tmp_path / "empty"
    empty.mkdir()
    assert gen.base_model_identity(empty) == {}
    compact = tmp_path / "compact"
    (compact / "audio_tokenizer").mkdir(parents=True)
    (compact / "audio_tokenizer" / "decode_only.json").write_text("{}", encoding="utf-8")
    (compact / "model.safetensors").write_bytes(b"weights")
    assert gen.base_model_identity(compact) == {}


def test_generate_run_records_base_model_meta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    phrases = tmp_path / "phrases.jsonl"
    phrases.write_text(json.dumps({"id": "p01", "text": "Привет, это Мита."}) + "\n", encoding="utf-8")
    base = tmp_path / "warmstart"
    base.mkdir()
    base_bytes = b"fake-warmstart-weights"
    (base / "model.safetensors").write_bytes(base_bytes)
    adapter = tmp_path / "checkpoint-100"
    adapter.mkdir()
    adapter_bytes = b"fake-adapter-weights"
    (adapter / "adapter_model.safetensors").write_bytes(adapter_bytes)

    torch_mod = _fake_torch()
    peft_mod = types.ModuleType("peft")
    peft_mod.__version__ = "0.0-test"  # type: ignore[attr-defined]
    transformers_mod = types.ModuleType("transformers")
    transformers_mod.__version__ = "0.0-test"  # type: ignore[attr-defined]
    sf_mod = types.ModuleType("soundfile")

    def fake_write(path: str, audio: Any, sr: int) -> None:
        Path(path).write_bytes(b"RIFF-fake-wav")

    sf_mod.write = fake_write  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "peft", peft_mod)
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)
    monkeypatch.setitem(sys.modules, "soundfile", sf_mod)

    monkeypatch.setattr(gen, "patch_instruct", lambda instruct: None)
    load_calls: list[dict[str, Any]] = []

    class Loaded:
        sampling_rate = 24000

    def fake_load_model(**kwargs: Any) -> Loaded:
        load_calls.append(kwargs)
        return Loaded()

    monkeypatch.setattr(gen, "load_model", fake_load_model)
    monkeypatch.setattr(
        gen,
        "render_one",
        lambda model, phrase, instruct, params: (np.zeros(24000, dtype="float64"), 0.01, 1234000),
    )
    monkeypatch.setattr(gen, "free_model", lambda model: None)

    meta = gen.run(
        phrases=str(phrases),
        out_dir=str(tmp_path / "out"),
        instruct="mita",
        lora_adapter=str(adapter),
        base_model=str(base),
        seed=1234,
    )
    resolved_base = str(base.resolve())
    assert load_calls[-1] == {
        "device": gen.DEFAULTS["device"],
        "lora_adapter": str(adapter),
        "model": None,
        "base_model": str(base),
    }
    assert meta["base_model"] == resolved_base
    assert meta["model"] == resolved_base
    assert meta["base_model_sha256"] == hashlib.sha256(base_bytes).hexdigest()
    assert meta["base_model_bytes"] == len(base_bytes)
    assert meta["adapter_sha256"] == hashlib.sha256(adapter_bytes).hexdigest()
    assert "model_sha256" not in meta
    on_disk = json.loads((tmp_path / "out" / "generation_meta.json").read_text(encoding="utf-8"))
    assert on_disk["base_model"] == resolved_base


# ---- run_eval stage_reuse base identity ----


def _reuse_fixture(tmp_path: Path):
    phrases = tmp_path / "phrases.jsonl"
    phrases.write_text(json.dumps({"id": "p01", "text": "Привет"}) + "\n", encoding="utf-8")
    audio_dir = tmp_path / "audio" / "variant"
    audio_dir.mkdir(parents=True)
    wav_bytes = b"WAVDATA"
    (audio_dir / "p01.wav").write_bytes(wav_bytes)
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    base = tmp_path / "warmstart"
    base.mkdir()
    base_bytes = b"base-weights"
    (base / "model.safetensors").write_bytes(base_bytes)
    adapter = tmp_path / "checkpoint-100"
    adapter.mkdir()
    adapter_bytes = b"adapter-weights"
    (adapter / "adapter_model.safetensors").write_bytes(adapter_bytes)
    args = types.SimpleNamespace(
        phrases=str(phrases),
        limit=0,
        instruct="mita",
        seed=1234,
        model=None,
        lora_adapter=str(adapter),
        base_model=None,
        num_step=32,
        guidance_scale=2.0,
        t_shift=0.1,
    )
    meta: dict[str, Any] = {
        "phrases_sha256": hashlib.sha256(phrases.read_bytes()).hexdigest(),
        "instruct": "mita",
        "seed": 1234,
        "lora_adapter": str(adapter),
        "adapter_sha256": hashlib.sha256(adapter_bytes).hexdigest(),
        "params": {"num_step": 32, "guidance_scale": 2.0, "t_shift": 0.1},
        "per_phrase": [
            {
                "id": "p01",
                "seed": 1234000,
                "wav_sha256": hashlib.sha256(wav_bytes).hexdigest(),
                "flags": [],
            }
        ],
    }

    def write_meta() -> None:
        (audio_dir / "generation_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    return args, audio_dir, results_dir, base, base_bytes, meta, write_meta


def _patch_base_in_meta(meta: dict[str, Any], base: Path, base_bytes: bytes) -> None:
    resolved = str(base.resolve())
    meta.update(
        {
            "model": resolved,
            "base_model": resolved,
            "base_model_sha256": hashlib.sha256(base_bytes).hexdigest(),
        }
    )


def test_stage_reuse_accepts_matching_explicit_base(tmp_path: Path) -> None:
    args, audio_dir, results_dir, base, base_bytes, meta, write_meta = _reuse_fixture(tmp_path)
    _patch_base_in_meta(meta, base, base_bytes)
    args.base_model = str(base)
    write_meta()
    out = reval.stage_reuse(args, audio_dir, results_dir)
    assert out["base_model"] == str(base.resolve())


def test_stage_reuse_rejects_wrong_explicit_base(tmp_path: Path) -> None:
    args, audio_dir, results_dir, base, base_bytes, meta, write_meta = _reuse_fixture(tmp_path)
    _patch_base_in_meta(meta, base, base_bytes)
    other = tmp_path / "other_base"
    other.mkdir()
    args.base_model = str(other)
    write_meta()
    with pytest.raises(SystemExit, match="base_model mismatch"):
        reval.stage_reuse(args, audio_dir, results_dir)


def test_stage_reuse_rejects_base_sha_mismatch(tmp_path: Path) -> None:
    args, audio_dir, results_dir, base, base_bytes, meta, write_meta = _reuse_fixture(tmp_path)
    _patch_base_in_meta(meta, base, base_bytes)
    meta["base_model_sha256"] = "0" * 64
    args.base_model = str(base)
    write_meta()
    with pytest.raises(SystemExit, match="base_model_sha256 mismatch"):
        reval.stage_reuse(args, audio_dir, results_dir)


def test_stage_reuse_rejects_legacy_meta_under_explicit_base(tmp_path: Path) -> None:
    args, audio_dir, results_dir, base, _base_bytes, meta, write_meta = _reuse_fixture(tmp_path)
    meta["model"] = reval.MODEL_NAME  # legacy default-base render, no base_model field
    args.base_model = str(base)
    write_meta()
    with pytest.raises(SystemExit, match="predates the base_model field"):
        reval.stage_reuse(args, audio_dir, results_dir)


def test_stage_reuse_legacy_default_meta_still_reuses_without_base(tmp_path: Path) -> None:
    args, audio_dir, results_dir, _base, _base_bytes, meta, write_meta = _reuse_fixture(tmp_path)
    meta["model"] = reval.MODEL_NAME
    write_meta()
    out = reval.stage_reuse(args, audio_dir, results_dir)
    assert out["model"] == reval.MODEL_NAME


def test_stage_reuse_rejects_explicit_meta_without_cli_base(tmp_path: Path) -> None:
    args, audio_dir, results_dir, base, base_bytes, meta, write_meta = _reuse_fixture(tmp_path)
    _patch_base_in_meta(meta, base, base_bytes)
    write_meta()
    with pytest.raises(SystemExit, match="CLI has no --base-model"):
        reval.stage_reuse(args, audio_dir, results_dir)


# ---- run_eval.update_index optional base_model ----


def test_update_index_persists_optional_base_model(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    merged = {
        "instruct": "mita",
        "lora_adapter": "adapter",
        "model": "base",
        "base_model": "C:/models/warmstart",
        "seed": 1234,
        "created": "2026-01-01T00:00:00+00:00",
        "flags": [],
    }
    reval.update_index(results_dir, "lora-0100", merged)
    index = json.loads((results_dir / "index.json").read_text(encoding="utf-8"))
    assert index[0]["base_model"] == "C:/models/warmstart"

    legacy = dict(merged)
    legacy.pop("base_model")
    reval.update_index(results_dir, "lora-0200", legacy)
    index = json.loads((results_dir / "index.json").read_text(encoding="utf-8"))
    entry = next(e for e in index if e["variant"] == "lora-0200")
    assert "base_model" not in entry


# ---- eval_ladder reuse guard + base-model propagation ----


def _ladder_result_doc(
    ckpt: Path,
    *,
    base_model: str | None,
    adapter_path: str | None = None,
    adapter_sha: str | None = None,
) -> dict[str, Any]:
    adapter_weights = ckpt / "adapter_model.safetensors"
    generation: dict[str, Any] = {
        "adapter_path_resolved": adapter_path if adapter_path is not None else str(ckpt.resolve()),
    }
    if adapter_sha is not None:
        generation["adapter_sha256"] = adapter_sha
    else:
        generation["adapter_sha256"] = hashlib.sha256(adapter_weights.read_bytes()).hexdigest()
    doc: dict[str, Any] = {
        "variant": "lora-0100",
        "lora_adapter": str(ckpt),
        "model": base_model or reval.MODEL_NAME,
        "generation": generation,
    }
    if base_model is not None:
        doc["base_model"] = base_model
    return doc


def _write_ladder_result(tmp_path: Path, doc: dict[str, Any]) -> Path:
    results_dir = tmp_path / "results"
    results_dir.mkdir(exist_ok=True)
    path = results_dir / "lora-0100.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_eval_ladder_run_eval_for_propagates_base_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    ckpt = tmp_path / "run" / "checkpoint-100"
    ckpt.mkdir(parents=True)
    monkeypatch.setattr(eld, "RESULTS", results_dir)
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], cwd: str | None = None) -> Any:
        calls.append(cmd)
        variant = cmd[cmd.index("--variant") + 1]
        (results_dir / f"{variant}.json").write_text("{}", encoding="utf-8")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(eld.subprocess, "run", fake_run)
    base = tmp_path / "warmstart"
    base.mkdir()
    eld.run_eval_for(ckpt, "lora-0100", reuse=False, base_model=str(base))
    assert calls[-1][calls[-1].index("--base-model") + 1] == str(base)

    eld.run_eval_for(ckpt, "lora-0200", reuse=False, base_model=None)
    assert "--base-model" not in calls[-1]


def test_eval_ladder_reuse_accepts_matching_base_and_adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = tmp_path / "run" / "checkpoint-100"
    ckpt.mkdir(parents=True)
    (ckpt / "adapter_model.safetensors").write_bytes(b"adapter")
    base = tmp_path / "warmstart"
    base.mkdir()
    doc = _ladder_result_doc(ckpt, base_model=str(base.resolve()))
    result_path = _write_ladder_result(tmp_path, doc)
    monkeypatch.setattr(eld, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(eld.subprocess, "run", lambda *a, **k: pytest.fail("subprocess should not run"))
    assert eld.run_eval_for(ckpt, "lora-0100", reuse=True, base_model=str(base)) == result_path


def test_eval_ladder_reuse_rejects_base_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = tmp_path / "run" / "checkpoint-100"
    ckpt.mkdir(parents=True)
    (ckpt / "adapter_model.safetensors").write_bytes(b"adapter")
    base = tmp_path / "warmstart"
    base.mkdir()
    doc = _ladder_result_doc(ckpt, base_model=None)  # legacy/default base only
    _write_ladder_result(tmp_path, doc)
    monkeypatch.setattr(eld, "RESULTS", tmp_path / "results")
    with pytest.raises(SystemExit):
        eld.run_eval_for(ckpt, "lora-0100", reuse=True, base_model=str(base))


def test_eval_ladder_reuse_legacy_result_accepted_only_for_default_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "run" / "checkpoint-100"
    ckpt.mkdir(parents=True)
    (ckpt / "adapter_model.safetensors").write_bytes(b"adapter")
    doc = _ladder_result_doc(ckpt, base_model=None)
    result_path = _write_ladder_result(tmp_path, doc)
    monkeypatch.setattr(eld, "RESULTS", tmp_path / "results")
    assert eld.run_eval_for(ckpt, "lora-0100", reuse=True, base_model=None) == result_path

    base = tmp_path / "warmstart"
    base.mkdir()
    with pytest.raises(SystemExit):
        eld.run_eval_for(ckpt, "lora-0100", reuse=True, base_model=str(base))


def test_eval_ladder_reuse_rejects_adapter_path_and_hash_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "run" / "checkpoint-100"
    ckpt.mkdir(parents=True)
    (ckpt / "adapter_model.safetensors").write_bytes(b"adapter-v2")
    base = tmp_path / "warmstart"
    base.mkdir()
    other = tmp_path / "run" / "checkpoint-200"
    other.mkdir(parents=True)
    (other / "adapter_model.safetensors").write_bytes(b"adapter-v1")
    monkeypatch.setattr(eld, "RESULTS", tmp_path / "results")

    doc = _ladder_result_doc(other, base_model=str(base.resolve()))
    _write_ladder_result(tmp_path, doc)
    with pytest.raises(SystemExit):
        eld.run_eval_for(ckpt, "lora-0100", reuse=True, base_model=str(base))

    # same adapter path, stale weights hash recorded in generation
    stale = _ladder_result_doc(ckpt, base_model=str(base.resolve()), adapter_sha="0" * 64)
    _write_ladder_result(tmp_path, stale)
    with pytest.raises(SystemExit):
        eld.run_eval_for(ckpt, "lora-0100", reuse=True, base_model=str(base))


def test_eval_ladder_main_resolves_relative_base_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / "run"
    (run_dir / "checkpoint-100").mkdir(parents=True)
    base = tmp_path / "warmstart"
    base.mkdir()
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    monkeypatch.setattr(eld, "RESULTS", results_dir)
    captured: dict[str, Any] = {}

    def fake_run_eval_for(ckpt: Path, variant: str, reuse: bool, base_model: str | None = None) -> Path:
        captured.update(ckpt=ckpt, variant=variant, reuse=reuse, base_model=base_model)
        p = results_dir / f"{variant}.json"
        p.write_text("{}", encoding="utf-8")
        return p

    wrote: list[tuple[Path, list[str]]] = []
    monkeypatch.setattr(eld, "run_eval_for", fake_run_eval_for)
    monkeypatch.setattr(eld, "check_full_results", lambda variants: None)
    monkeypatch.setattr(
        eld,
        "decide",
        lambda variants: {"verdict": "tie", "message": "tie", "table": [], "ranked": [], "detail": None},
    )
    monkeypatch.setattr(eld, "print_table", lambda table: None)
    monkeypatch.setattr(
        eld,
        "write_ladder",
        lambda run_dir_arg, decision, commands: (
            wrote.append((run_dir_arg, commands)) or (tmp_path / "ladder.json", tmp_path / "ladder.md")
        ),
    )
    monkeypatch.setattr(sys, "argv", ["eval_ladder.py", "--run-dir", "run", "--base-model", "warmstart", "--reuse"])
    eld.main()
    assert captured["base_model"] == str(base.resolve())
    assert captured["reuse"] is True
    assert f"--base-model {base.resolve()}" in wrote[0][1][0]


# ---- run_eval evaluation_identity + records ----


TEST_BUILD_ID = "20261226T000208Z-eval-test"


def _make_eval_build(root: Path, build_id: str = TEST_BUILD_ID) -> tuple[Path, dict[str, Any]]:
    build_dir = root / build_id
    files: dict[str, dict[str, Any]] = {}

    def add(rel: str, data: bytes) -> None:
        path = build_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        files[rel] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}

    add("models/model.safetensors", b"MODEL-WEIGHTS:" + build_id.encode())
    add("models_compact_pruned/model.safetensors", b"PRUNED-WEIGHTS:" + build_id.encode())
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


def _eval_meta(work: Path, *, model: Any, **extra: Any) -> tuple[Path, dict[str, Any]]:
    phrases = work / "phrases.jsonl"
    phrases.parent.mkdir(parents=True, exist_ok=True)
    phrases.write_text(json.dumps({"id": "p01", "text": "Привет"}) + "\n", encoding="utf-8")
    meta: dict[str, Any] = {
        "phrases": str(phrases),
        "phrases_sha256": hashlib.sha256(phrases.read_bytes()).hexdigest(),
        "instruct": "mita",
        "lora_adapter": None,
        "model": model,
        "seed": 1234,
        "params": {"num_step": 32, "guidance_scale": 2.0, "t_shift": 0.1},
        "n_phrases": 1,
        "per_phrase": [
            {
                "id": "p01",
                "seed": 1234000,
                "wav_sha256": "0" * 64,
                "wav_bytes": 1,
                "flags": [],
            }
        ],
    }
    meta.update(extra)
    return phrases, meta


def _run_eval_via_main(
    work: Path,
    monkeypatch: pytest.MonkeyPatch,
    meta: dict[str, Any],
    phrases: Path,
    *,
    reuse: bool = False,
    skip_stages: bool = True,
) -> tuple[dict[str, Any], Path]:
    audio_root = work / "audio"
    results_dir = work / "results"
    monkeypatch.setattr(reval, "stage_reuse", lambda args, audio_dir, res_dir: meta)
    monkeypatch.setattr(reval, "stage_render", lambda args, audio_dir: (meta, 0.0))
    argv = [
        "run_eval.py",
        "--variant",
        "v",
        "--instruct",
        meta.get("instruct", "mita"),
        "--phrases",
        str(phrases),
        "--audio-root",
        str(audio_root),
        "--results-dir",
        str(results_dir),
    ]
    if reuse:
        argv.append("--reuse-audio")
    if skip_stages:
        argv += ["--skip-wer", "--skip-sim"]
    monkeypatch.setattr(sys, "argv", argv)
    reval.main()
    return json.loads((results_dir / "v.json").read_text(encoding="utf-8")), results_dir


def test_run_eval_result_includes_verified_build_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    build_dir, files = _make_eval_build(paths.builds_root())
    weights = files["models/model.safetensors"]
    phrases, meta = _eval_meta(
        tmp_path / "work",
        model=str(build_dir / "models"),
        model_sha256=weights["sha256"],
        model_bytes=weights["bytes"],
    )
    result, results_dir = _run_eval_via_main(tmp_path / "work", monkeypatch, meta, phrases)
    identity = result["evaluation_identity"]
    assert identity == {
        "schema_version": eid.SCHEMA_VERSION,
        "kind": eid.KIND_BUILD,
        "build_id": TEST_BUILD_ID,
        "build_manifest_sha256": hashlib.sha256(
            (build_dir / bm.MANIFEST_FILENAME).read_bytes()
        ).hexdigest(),
        "build_status": bm.STATUS_COMPLETE,
        "payload": {"model": "models/model.safetensors"},
    }
    assert eid.validate_identity_against_generation(
        identity, result["generation"], builds_root=paths.builds_root()
    ) == []
    assert result["records"] == {"result": "v.json", "index": "index.json"}
    assert (results_dir / result["records"]["result"]).is_file()
    assert (results_dir / result["records"]["index"]).is_file()
    assert result["generation"] == meta


def test_run_eval_identity_failure_writes_no_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    build_dir, files = _make_eval_build(paths.builds_root())
    weights = files["models/model.safetensors"]
    phrases, meta = _eval_meta(
        tmp_path / "work",
        model=str(build_dir / "models"),
        model_sha256="b" * 64,
        model_bytes=weights["bytes"],
    )
    work = tmp_path / "work"
    with pytest.raises(SystemExit) as exc:
        _run_eval_via_main(work, monkeypatch, meta, phrases)
    assert "evaluation identity failed" in str(exc.value)
    assert "sha256 differs from manifest" in str(exc.value)
    assert not (work / "results" / "v.json").exists()
    assert not (work / "results" / "index.json").exists()


def test_run_eval_result_checkpoint_identity_and_stage_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    adapter = tmp_path / "checkpoint-100"
    adapter.mkdir()
    adapter_sha = "a" * 64
    phrases, meta = _eval_meta(
        work,
        model=reval.MODEL_NAME,
        lora_adapter=str(adapter),
        adapter_sha256=adapter_sha,
        adapter_path_resolved=str(adapter.resolve()),
        adapter_bytes=123,
    )
    audio_root = work / "audio"
    results_dir = work / "results"
    monkeypatch.setattr(reval, "stage_render", lambda args, audio_dir: (meta, 0.0))
    def fake_wer(args, audio_dir, res_dir, variant):
        (res_dir / f"{variant}.wer.json").write_text("{}", encoding="utf-8")
        return {"wer_pct": 0.0, "per_phrase": [{"id": "p01", "wer_pct": 0.0}]}, 0.0

    monkeypatch.setattr(reval, "stage_wer", fake_wer)
    monkeypatch.setattr(
        reval,
        "stage_sim",
        lambda args, audio_dir, variant: (
            {"sim_best_mean": 0.5, "per_phrase": [{"id": "p01", "sim_best": 0.5, "sim_centroid": 0.4}]},
            0.0,
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_eval.py",
            "--variant",
            "v",
            "--instruct",
            "mita",
            "--phrases",
            str(phrases),
            "--audio-root",
            str(audio_root),
            "--results-dir",
            str(results_dir),
        ],
    )
    reval.main()
    result = json.loads((results_dir / "v.json").read_text(encoding="utf-8"))
    assert result["evaluation_identity"] == {
        "schema_version": eid.SCHEMA_VERSION,
        "kind": eid.KIND_CHECKPOINT,
        "adapter": {
            "path_resolved": str(adapter.resolve()),
            "sha256": adapter_sha,
            "bytes": 123,
        },
    }
    assert "build_id" not in result["evaluation_identity"]
    assert result["records"] == {
        "result": "v.json",
        "wer": "v.wer.json",
        "sim": "v.json",
        "index": "index.json",
    }
    for locator in result["records"].values():
        assert not Path(locator).is_absolute()
        assert (results_dir / locator).is_file()


@pytest.mark.parametrize("case", ["standalone", "none"])
def test_run_eval_result_standalone_and_none_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    work = tmp_path / case
    if case == "standalone":
        model_dir = tmp_path / "external_model"
        model_dir.mkdir()
        phrases, meta = _eval_meta(
            work,
            model=str(model_dir.resolve()),
            model_sha256="c" * 64,
            model_bytes=42,
        )
    else:
        phrases, meta = _eval_meta(work, model=reval.MODEL_NAME)
    result, _ = _run_eval_via_main(work, monkeypatch, meta, phrases)
    if case == "standalone":
        identity = result["evaluation_identity"]
        assert identity["kind"] == eid.KIND_STANDALONE
        assert "build_id" not in identity
        assert identity["payload"]["model"] == {
            "path": str((tmp_path / "external_model").resolve()),
            "sha256": "c" * 64,
            "bytes": 42,
        }
    else:
        assert "evaluation_identity" not in result
    assert result["records"] == {"result": "v.json", "index": "index.json"}


def test_run_eval_reuse_legacy_meta_omits_unverifiable_build_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    build_dir, _ = _make_eval_build(paths.builds_root())
    phrases, meta = _eval_meta(tmp_path / "work", model=str(build_dir / "models"))
    assert "model_sha256" not in meta and "model_bytes" not in meta
    result, _ = _run_eval_via_main(tmp_path / "work", monkeypatch, meta, phrases, reuse=True)
    assert result["reused_audio"] is True
    assert "evaluation_identity" not in result


def test_run_eval_fresh_meta_missing_build_fingerprint_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    build_dir, _ = _make_eval_build(paths.builds_root())
    phrases, meta = _eval_meta(tmp_path / "work", model=str(build_dir / "models"))
    work = tmp_path / "work"
    with pytest.raises(SystemExit, match="evaluation identity failed"):
        _run_eval_via_main(work, monkeypatch, meta, phrases)
    assert not (work / "results" / "v.json").exists()
