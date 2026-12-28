"""Offline tests for rebuild_models and merge_lora base-ref equivalence (no GPU, no real builds)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from mita.model import rebuild_models as rm
from mita.train import merge_lora as ml

COMMIT = "3fc979d1cd72492cd679c5ac2611e0d7ac047ba1"
OTHER_COMMIT = "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef"
REMOTE_SNAPSHOT = f"/home/kiryuhin/.cache/huggingface/hub/models--k2-fsa--OmniVoice/snapshots/{COMMIT}"
LOCAL_SNAPSHOT = rf"C:\Users\illenium\.cache\huggingface\hub\models--k2-fsa--OmniVoice\snapshots\{COMMIT}"


def _write_adapter(d: Path, cfg: dict | None = None, weights: bytes = b"adapter-weights") -> None:
    d.mkdir(parents=True, exist_ok=True)
    base_cfg = {
        "r": 16,
        "lora_alpha": 32,
        "target_modules": ["q_proj", "o_proj"],
        "modules_to_save": ["audio_embeddings", "audio_heads"],
        "base_model_name_or_path": str(d.parent / "base"),
    }
    if cfg:
        base_cfg.update(cfg)
    (d / "adapter_config.json").write_text(json.dumps(base_cfg), encoding="utf-8")
    (d / "adapter_model.safetensors").write_bytes(weights)


def _write_models(d: Path, tag: str = "new", include_template: bool = True) -> None:
    files = {
        "config.json": json.dumps({"tag": tag}),
        "model.safetensors": f"model-{tag}",
        "tokenizer.json": "{}",
        "tokenizer_config.json": "{}",
        "audio_tokenizer/config.json": "{}",
        "audio_tokenizer/model.safetensors": f"audio-{tag}",
    }
    if include_template:
        files["chat_template.jinja"] = "template"
    for rel, content in files.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def _write_pruned(d: Path, tag: str = "new", include_template: bool = True) -> None:
    _write_models(d, tag, include_template)
    (d / "prune_meta.json").write_text('{"format_version": 1}', encoding="utf-8")


def _write_gguf(d: Path, tag: str = "new") -> None:
    d.mkdir(parents=True, exist_ok=True)
    for name in rm.GGUF_FILES:
        (d / name).write_bytes(b"GGUF" + tag.encode())


def _write_repo_card(repo: Path) -> None:
    card = repo / "docs" / "hf" / "README.md"
    card.parent.mkdir(parents=True, exist_ok=True)
    card.write_text("# HF card\n", encoding="utf-8")


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    base = tmp_path / "cache" / "models--k2-fsa--OmniVoice" / "snapshots" / COMMIT
    (base / "audio_tokenizer").mkdir(parents=True)
    (base / "model.safetensors").write_bytes(b"base-weights")
    (base / "config.json").write_text('{"model_type": "omnivoice"}', encoding="utf-8")
    (base / "chat_template.jinja").write_text("template", encoding="utf-8")
    (base / "audio_tokenizer" / "model.safetensors").write_bytes(b"audio-base")
    (base / "audio_tokenizer" / "config.json").write_text("{}", encoding="utf-8")

    ckpt = tmp_path / "runs" / "run1" / "checkpoint-2400"
    _write_adapter(
        ckpt,
        cfg={
            "base_model_name_or_path": f"/home/kiryuhin/.cache/huggingface/hub/"
            f"models--k2-fsa--OmniVoice/snapshots/{COMMIT}"
        },
    )

    soup = tmp_path / "runs" / "run1" / "soup-345"
    _write_adapter(soup, cfg={"base_model_name_or_path": str(base)}, weights=b"soup-weights")
    soup_sha = hashlib.sha256(b"soup-weights").hexdigest()
    (soup / "soup_meta.json").write_text(
        json.dumps({"name": "soup-345", "steps": [200, 400, 600], "soup_sha256": soup_sha}),
        encoding="utf-8",
    )

    python = tmp_path / "fake_python.exe"
    python.write_bytes(b"")
    gguf_pp = tmp_path / "gguf_pkg"
    (gguf_pp / "gguf").mkdir(parents=True)
    (gguf_pp / "gguf" / "__init__.py").write_text("", encoding="utf-8")
    (gguf_pp / "gguf-0.19.0.dist-info").mkdir()
    quantize = tmp_path / "quantize.exe"
    quantize.write_bytes(b"MZ")
    out_root = tmp_path / "out"
    out_root.mkdir()
    log_dir = tmp_path / "logs" / "build"

    monkeypatch.setattr(rm, "probe_runtime", lambda py: "torch mock safetensors mock")
    monkeypatch.setattr(rm, "probe_gguf", lambda py, pp: "gguf mock numpy mock")
    monkeypatch.setattr(rm, "find_quantize_binary", lambda: quantize)
    monkeypatch.setattr(rm, "discover_gguf_pythonpaths", lambda: [gguf_pp])
    return {
        "base": base,
        "ckpt": ckpt,
        "soup": soup,
        "python": python,
        "gguf_pp": gguf_pp,
        "quantize": quantize,
        "out_root": out_root,
        "log_dir": log_dir,
    }


def _args(env: dict, *extra: str, kind: str = "checkpoint", log_dir: bool = True) -> list[str]:
    src = env["soup"] if kind == "soup" else env["ckpt"]
    flag = "--soup" if kind == "soup" else "--checkpoint"
    argv = [
        flag,
        str(src),
        "--base-model",
        str(env["base"]),
        "--output-root",
        str(env["out_root"]),
        "--python",
        str(env["python"]),
        "--gguf-pythonpath",
        str(env["gguf_pp"]),
    ]
    if log_dir:
        argv += ["--log-dir", str(env["log_dir"])]
    return argv + list(extra)


def _ctx(env: dict, *extra: str, kind: str = "checkpoint") -> dict:
    args = rm.build_parser().parse_args(_args(env, *extra, kind=kind))
    return rm.preflight(args)


def _default_args(env: dict, *extra: str) -> list[str]:
    return [
        "--checkpoint",
        str(env["ckpt"]),
        "--base-model",
        str(env["base"]),
        "--python",
        str(env["python"]),
        "--gguf-pythonpath",
        str(env["gguf_pp"]),
        *extra,
    ]


def _args_with_log_dir(env: dict, log_dir: Path | str, *extra: str, kind: str = "checkpoint") -> list[str]:
    argv = _args(env, *extra, kind=kind)
    idx = argv.index("--log-dir")
    argv[idx + 1] = str(log_dir)
    return argv


def _fake_runner(fail_step: str | None = None, mutate=None):
    calls: list[tuple[list[str], Path, dict | None]] = []

    def runner(cmd: list[str], log_path: Path, env_extra: dict[str, str] | None) -> int:
        calls.append((cmd, log_path, env_extra))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("fake log\n", encoding="utf-8")
        module = cmd[2]
        if module == "mita.train.merge_lora":
            out = Path(cmd[cmd.index("--out-dir") + 1])
            if fail_step == "merge_lora":
                return 1
            _write_models(out, "new")
            if mutate:
                mutate("merge_lora", out)
        elif module == "mita.model.build_compact_model":
            dst = Path(cmd[cmd.index("--dst") + 1])
            if fail_step == "build_compact_model":
                return 1
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "compact.marker").write_text("x", encoding="utf-8")
        elif module == "mita.model.prune_text_vocab":
            dst = Path(cmd[cmd.index("--dst") + 1])
            if fail_step == "prune_text_vocab":
                return 1
            _write_pruned(dst, "new")
        elif module == "mita.gguf.convert_mita_gguf":
            out = Path(cmd[cmd.index("--out-dir") + 1])
            if fail_step == "convert_mita_gguf":
                return 1
            _write_gguf(out, "new")
            if mutate:
                mutate("convert_mita_gguf", out)
        return 0

    return runner, calls


# ---------------------------------------------------------------- merge_lora base-ref helper
@pytest.mark.parametrize(
    ("trained", "base", "want"),
    [
        (LOCAL_SNAPSHOT, LOCAL_SNAPSHOT, True),
        (LOCAL_SNAPSHOT, LOCAL_SNAPSHOT.replace("\\", "/"), True),
        (REMOTE_SNAPSHOT, LOCAL_SNAPSHOT, True),
        (REMOTE_SNAPSHOT + "/", LOCAL_SNAPSHOT.upper(), True),
        (REMOTE_SNAPSHOT.replace(COMMIT, OTHER_COMMIT), LOCAL_SNAPSHOT, False),
        (REMOTE_SNAPSHOT.replace("OmniVoice", "OtherVoice"), LOCAL_SNAPSHOT, False),
        ("k2-fsa/OmniVoice", LOCAL_SNAPSHOT, True),
        ("K2-FSA/omnivoice", LOCAL_SNAPSHOT, True),
        ("k2-sa/OmniVoice", LOCAL_SNAPSHOT, False),
        ("k2-fsa/OmniVoice", r"C:\models\OmniVoice", False),
        ("k2-fsa/OmniVoice", "k2-fsa/OmniVoice", True),
        (REMOTE_SNAPSHOT, "k2-fsa/OmniVoice", True),
        (r"C:\a\b", r"C:\a\c", False),
        (None, LOCAL_SNAPSHOT, False),
        ("", LOCAL_SNAPSHOT, False),
    ],
)
def test_base_refs_equivalent(trained, base, want) -> None:
    assert ml.base_refs_equivalent(trained, base) is want


def _merge_fixture(tmp_path: Path, trained_from: str) -> tuple[Path, Path, Path]:
    base = tmp_path / "cache" / "models--k2-fsa--OmniVoice" / "snapshots" / COMMIT
    base.mkdir(parents=True)
    (base / "model.safetensors").write_bytes(b"base")
    (base / "audio_tokenizer").mkdir()
    ckpt = tmp_path / "checkpoint-10"
    _write_adapter(ckpt, cfg={"base_model_name_or_path": trained_from}, weights=b"adapter")
    out = tmp_path / "out"
    return base, ckpt, out


def test_merge_lora_preflight_accepts_equivalent_remote_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    base, ckpt, out = _merge_fixture(tmp_path, REMOTE_SNAPSHOT)
    monkeypatch.setattr(ml.importlib.util, "find_spec", lambda name: object() if name == "omnivoice" else None)
    args = ml.build_parser().parse_args(["--checkpoint", str(ckpt), "--base-model", str(base), "--out-dir", str(out)])
    ctx = ml.preflight(args)
    assert ctx["base_path"] == base.resolve()
    assert ctx["adapter_cfg"]["base_model_name_or_path"] == REMOTE_SNAPSHOT
    assert "base match (trained-from == base)" in capsys.readouterr().out


def test_merge_lora_preflight_rejects_different_remote_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    base, ckpt, out = _merge_fixture(tmp_path, REMOTE_SNAPSHOT.replace(COMMIT, OTHER_COMMIT))
    monkeypatch.setattr(ml.importlib.util, "find_spec", lambda name: object() if name == "omnivoice" else None)
    args = ml.build_parser().parse_args(["--checkpoint", str(ckpt), "--base-model", str(base), "--out-dir", str(out)])
    with pytest.raises(SystemExit):
        ml.preflight(args)
    captured = capsys.readouterr()
    assert "base match (trained-from == base)" in captured.out
    assert "adapter says" in captured.err


# ---------------------------------------------------------------- source detection / CLI
def test_detect_source(tmp_path: Path) -> None:
    ckpt = tmp_path / "ckpt"
    _write_adapter(ckpt)
    assert rm.detect_source(ckpt) == "checkpoint"

    soup = tmp_path / "soup"
    _write_adapter(soup)
    (soup / "soup_meta.json").write_text(json.dumps({"name": "s", "steps": [1, 2]}), encoding="utf-8")
    assert rm.detect_source(soup) == "soup"

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(rm.RebuildError, match="not a LoRA checkpoint/soup"):
        rm.detect_source(empty)

    bad_soup = tmp_path / "bad_soup"
    bad_soup.mkdir()
    (bad_soup / "soup_meta.json").write_text("{}", encoding="utf-8")
    with pytest.raises(rm.RebuildError, match="missing adapter files"):
        rm.detect_source(bad_soup)

    with pytest.raises(rm.RebuildError, match="does not exist"):
        rm.detect_source(tmp_path / "missing")


def test_cli_requires_exactly_one_source() -> None:
    ap = rm.build_parser()
    with pytest.raises(SystemExit):
        ap.parse_args([])
    with pytest.raises(SystemExit):
        ap.parse_args(["--checkpoint", "a", "--soup", "b"])
    args = ap.parse_args(["--lora-soup", "x"])
    assert args.soup == "x"
    assert args.checkpoint is None


def test_cli_rejects_soup_as_checkpoint_and_checkpoint_as_soup(env: dict, capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit):
        rm.main(["--checkpoint", str(env["soup"])] + _args(env)[2:])
    assert "--soup" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        rm.main(["--soup", str(env["ckpt"])] + _args(env)[2:])
    assert "--checkpoint" in capsys.readouterr().err


def test_soup_meta_sha_mismatch_rejected(env: dict, capsys: pytest.CaptureFixture) -> None:
    (env["soup"] / "soup_meta.json").write_text(
        json.dumps({"name": "soup-345", "steps": [1, 2], "soup_sha256": "deadbeef"}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        rm.main(_args(env, kind="soup"))
    assert "soup_sha256" in capsys.readouterr().err


def test_invalid_gguf_pythonpath_fails_preflight(env: dict, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    empty = tmp_path / "not_gguf"
    empty.mkdir()
    argv = _args(env)
    idx = argv.index("--gguf-pythonpath")
    argv[idx + 1] = str(empty)
    with pytest.raises(SystemExit):
        rm.main(argv)
    assert "gguf/__init__.py" in capsys.readouterr().err


# ---------------------------------------------------------------- dry-run / preflight state
def test_dry_run_prints_plan_and_writes_nothing(env: dict, capsys: pytest.CaptureFixture) -> None:
    rm.main(_args(env))
    out = capsys.readouterr().out
    assert "DRY-RUN" in out
    assert "kind:   checkpoint" in out
    assert str(env["ckpt"]) in out
    assert str(env["base"]) in out
    for name in ("models", "models_compact", "models_compact_pruned", "models_gguf"):
        assert str(env["out_root"] / name) in out
    for module in (
        "mita.train.merge_lora",
        "mita.model.build_compact_model",
        "mita.model.prune_text_vocab",
        "mita.gguf.convert_mita_gguf",
    ):
        assert module in out
    assert "--checkpoint" in out
    assert "--base-model" in out
    assert "--yes" in out
    assert "--model-dir" in out
    assert str(env["gguf_pp"]) in out
    assert not any(env["out_root"].iterdir())
    assert not env["log_dir"].exists()


def test_dry_run_soup(env: dict, capsys: pytest.CaptureFixture) -> None:
    rm.main(_args(env, kind="soup"))
    out = capsys.readouterr().out
    assert "kind:   soup" in out
    assert str(env["soup"]) in out
    assert str(env["out_root"]) in out
    assert not any(env["out_root"].iterdir())


@pytest.mark.parametrize("name", [rm.MODELS, rm.PRUNED, rm.GGUF])
def test_existing_output_requires_force(env: dict, name: str, capsys: pytest.CaptureFixture) -> None:
    d = env["out_root"] / name
    d.mkdir()
    (d / "old.txt").write_text("old", encoding="utf-8")
    with pytest.raises(SystemExit):
        rm.main(_args(env))
    err = capsys.readouterr().err
    assert "--force" in err
    assert name in err

    rm.main(_args(env, "--force"))
    out = capsys.readouterr().out
    assert "backed up" in out
    assert (d / "old.txt").read_text(encoding="utf-8") == "old"


def test_existing_compact_requires_force(env: dict, capsys: pytest.CaptureFixture) -> None:
    comp = env["out_root"] / rm.COMPACT
    comp.mkdir()
    (comp / "stale.txt").write_text("stale", encoding="utf-8")
    with pytest.raises(SystemExit):
        rm.main(_args(env))
    assert rm.COMPACT in capsys.readouterr().err

    rm.main(_args(env, "--force"))
    assert "cleared before build" in capsys.readouterr().out


def test_stale_compact_partial_requires_force(env: dict, capsys: pytest.CaptureFixture) -> None:
    partial = env["out_root"] / f"{rm.COMPACT}.partial"
    partial.mkdir()
    with pytest.raises(SystemExit):
        rm.main(_args(env))
    assert f"{rm.COMPACT}.partial" in capsys.readouterr().err
    rm.main(_args(env, "--force"))
    assert f"stashes stale {rm.COMPACT}.partial" in capsys.readouterr().out


def test_empty_existing_models_allowed_without_force(env: dict, capsys: pytest.CaptureFixture) -> None:
    (env["out_root"] / rm.MODELS).mkdir()
    rm.main(_args(env))
    assert "DRY-RUN" in capsys.readouterr().out


# ---------------------------------------------------------------- default build target
def test_default_output_root_and_log_dir_use_artifacts_layout(
    env: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_repo_card(repo)
    monkeypatch.setattr(rm.paths, "REPO_ROOT", repo)
    ctx = rm.preflight(rm.build_parser().parse_args(_default_args(env)))
    build_id = ctx["output_root"].name
    match = re.fullmatch(r"(\d{8}T\d{6}Z)-checkpoint-2400", build_id)
    assert match is not None
    stamp = match.group(1)
    assert ctx["output_root"] == repo / "artifacts" / "models" / build_id
    assert ctx["log_dir"] == repo / "artifacts" / "logs" / "model_builds" / f"checkpoint-2400-{stamp}"
    assert not (repo / "artifacts").exists()
    capsys.readouterr()


def test_build_id_selects_target_build_dir(
    env: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_repo_card(repo)
    monkeypatch.setattr(rm.paths, "REPO_ROOT", repo)
    ctx = rm.preflight(rm.build_parser().parse_args(_default_args(env, "--build-id", "my-build-1")))
    assert ctx["output_root"] == repo / "artifacts" / "models" / "my-build-1"


@pytest.mark.parametrize("bad", ["../escape", "a/b", "..", ".", "con"])
def test_invalid_build_id_rejected(
    env: dict, bad: str, capsys: pytest.CaptureFixture
) -> None:
    with pytest.raises(SystemExit):
        rm.main(_default_args(env, "--build-id", bad))
    captured = capsys.readouterr()
    assert "build_id is a safe slug" in captured.out + captured.err


def test_existing_nonempty_default_build_dir_requires_force(
    env: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    repo = tmp_path / "repo"
    target = repo / "artifacts" / "models" / "fixed-build"
    target.mkdir(parents=True)
    (target / "README.md").write_text("existing", encoding="utf-8")
    _write_repo_card(repo)
    monkeypatch.setattr(rm.paths, "REPO_ROOT", repo)

    with pytest.raises(SystemExit):
        rm.main(_default_args(env, "--build-id", "fixed-build"))
    err = capsys.readouterr().err
    assert "--force" in err
    assert "target build dir non-empty" in err
    assert (target / "README.md").read_text(encoding="utf-8") == "existing"

    rm.main(_default_args(env, "--build-id", "fixed-build", "--force"))
    out = capsys.readouterr().out
    assert "DRY-RUN" in out
    assert str(target) in out


def test_force_backup_stays_inside_target_build_dir(
    env: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    repo = tmp_path / "repo"
    target = repo / "artifacts" / "models" / "fixed-build"
    old_models = target / rm.MODELS
    _write_models(old_models, "old")
    (old_models / "old_marker.txt").write_text("old", encoding="utf-8")
    _write_repo_card(repo)
    monkeypatch.setattr(rm.paths, "REPO_ROOT", repo)

    argv = _default_args(env, "--build-id", "fixed-build", "--yes", "--force")
    ctx = rm.preflight(rm.build_parser().parse_args(argv))
    assert ctx["backup_root"].parent == target
    runner, _ = _fake_runner(fail_step="merge_lora")
    capsys.readouterr()
    with pytest.raises(rm.RebuildError):
        rm.execute(ctx, runner)
    assert (old_models / "old_marker.txt").read_text(encoding="utf-8") == "old"
    assert not list((repo / "artifacts" / "models").glob(".rebuild_backup_*"))
    assert not list(target.glob(".rebuild_backup_*"))


# ---------------------------------------------------------------- command construction / execution
def test_step_commands_exact() -> None:
    ctx = {
        "python": Path(r"C:\py\python.exe"),
        "source": Path(r"C:\src\soup-345"),
        "base_path": Path(r"C:\cache\base"),
        "models": Path(r"C:\out\models"),
        "compact": Path(r"C:\out\models_compact"),
        "pruned": Path(r"C:\out\models_compact_pruned"),
        "gguf": Path(r"C:\out\models_gguf"),
        "gguf_pythonpath": Path(r"C:\uv\gguf"),
    }
    steps = rm.step_commands(ctx)
    assert [s["name"] for s in steps] == [
        "merge_lora",
        "build_compact_model",
        "prune_text_vocab",
        "remove_compact",
        "convert_mita_gguf",
    ]
    assert steps[0]["command"] == [
        r"C:\py\python.exe",
        "-m",
        "mita.train.merge_lora",
        "--checkpoint",
        r"C:\src\soup-345",
        "--base-model",
        r"C:\cache\base",
        "--out-dir",
        r"C:\out\models",
        "--yes",
    ]
    assert steps[1]["command"] == [
        r"C:\py\python.exe",
        "-m",
        "mita.model.build_compact_model",
        "--src",
        r"C:\out\models",
        "--dst",
        r"C:\out\models_compact",
    ]
    assert "--force" not in steps[1]["command"]
    assert "--yes" not in steps[1]["command"]
    assert steps[2]["command"] == [
        r"C:\py\python.exe",
        "-m",
        "mita.model.prune_text_vocab",
        "--src",
        r"C:\out\models_compact",
        "--dst",
        r"C:\out\models_compact_pruned",
        "--force",
    ]
    assert steps[3]["command"] is None
    assert steps[4]["command"] == [
        r"C:\py\python.exe",
        "-m",
        "mita.gguf.convert_mita_gguf",
        "--model-dir",
        r"C:\out\models_compact_pruned",
        "--out-dir",
        r"C:\out\models_gguf",
        "--force",
    ]
    assert steps[4]["pythonpath"] == r"C:\uv\gguf"
    assert "pythonpath" not in steps[0]


def test_run_tool_command_streams_to_log(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    log = tmp_path / "step.log"
    rc = rm.run_tool_command([sys.executable, "-c", "print('hello-live')"], log)
    assert rc == 0
    out = capsys.readouterr().out
    assert "hello-live" in out
    text = log.read_text(encoding="utf-8")
    assert "hello-live" in text
    assert text.startswith("$ ")


def test_execute_success_replaces_outputs_and_writes_report(env: dict, capsys: pytest.CaptureFixture) -> None:
    for name, writer in (
        (rm.MODELS, _write_models),
        (rm.PRUNED, _write_pruned),
        (rm.GGUF, _write_gguf),
    ):
        d = env["out_root"] / name
        writer(d, "old")
        (d / "old_marker.txt").write_text("old", encoding="utf-8")

    calls_runner, calls = _fake_runner()
    ctx = _ctx(env, "--yes", "--force")
    capsys.readouterr()
    report = rm.execute(ctx, calls_runner)

    assert report["status"] == "ok"
    assert [(c["step"], c["status"]) for c in report["commands"]] == [
        ("merge_lora", "ok"),
        ("build_compact_model", "ok"),
        ("prune_text_vocab", "ok"),
        ("remove_compact", "ok"),
        ("convert_mita_gguf", "ok"),
    ]
    assert [c[0][2] for c in calls] == [
        "mita.train.merge_lora",
        "mita.model.build_compact_model",
        "mita.model.prune_text_vocab",
        "mita.gguf.convert_mita_gguf",
    ]
    assert calls[0][2] is None
    assert str(env["gguf_pp"]) in calls[3][2]["PYTHONPATH"]

    models = env["out_root"] / rm.MODELS
    assert not (models / "old_marker.txt").exists()
    assert (models / "config.json").read_text(encoding="utf-8") == json.dumps({"tag": "new"})
    assert not (env["out_root"] / rm.COMPACT).exists()
    assert not list(env["out_root"].glob(".rebuild_backup_*"))
    assert (env["out_root"] / rm.PRUNED / "prune_meta.json").is_file()
    assert sorted(p.name for p in (env["out_root"] / rm.GGUF).iterdir()) == sorted(rm.GGUF_FILES)

    report_path = env["log_dir"] / "rebuild_report.json"
    doc = json.loads(report_path.read_text(encoding="utf-8"))
    assert doc["source_kind"] == "checkpoint"
    assert doc["source_path"] == str(env["ckpt"])
    assert doc["adapter_sha256"] == hashlib.sha256(b"adapter-weights").hexdigest()
    cfg_bytes = (env["ckpt"] / "adapter_config.json").read_bytes()
    assert doc["adapter_config_sha256"] == hashlib.sha256(cfg_bytes).hexdigest()
    assert doc["adapter_config_bytes"] == len(cfg_bytes)
    assert doc["backup_root"] == str(ctx["backup_root"])
    assert doc["base_path"] == str(env["base"])
    assert doc["base_sha256"] == hashlib.sha256(b"base-weights").hexdigest()
    assert set(doc["outputs"]) == {rm.MODELS, rm.PRUNED, rm.GGUF}
    ms = doc["outputs"][rm.MODELS]["files"]["model.safetensors"]
    assert ms["sha256"] == hashlib.sha256(b"model-new").hexdigest()
    assert ms["bytes"] == len(b"model-new")
    assert set(doc["outputs"][rm.GGUF]["files"]) == set(rm.GGUF_FILES)
    assert doc["created"] and doc["finished"]
    assert len(doc["commands"]) == 5
    for entry in doc["commands"]:
        if entry.get("log"):
            assert Path(entry["log"]).is_file()


def test_execute_failure_at_compact_restores_models_only(env: dict, capsys: pytest.CaptureFixture) -> None:
    old_models = env["out_root"] / rm.MODELS
    _write_models(old_models, "old")
    (old_models / "old_marker.txt").write_text("old", encoding="utf-8")
    old_pruned = env["out_root"] / rm.PRUNED
    _write_pruned(old_pruned, "old")
    old_gguf = env["out_root"] / rm.GGUF
    _write_gguf(old_gguf, "old")

    runner, _ = _fake_runner(fail_step="build_compact_model")
    ctx = _ctx(env, "--yes", "--force")
    capsys.readouterr()
    with pytest.raises(rm.RebuildError, match="build_compact_model"):
        rm.execute(ctx, runner)

    assert (old_models / "old_marker.txt").read_text(encoding="utf-8") == "old"
    assert (old_models / "model.safetensors").read_text(encoding="utf-8") == "model-old"
    assert not (env["out_root"] / rm.COMPACT).exists()
    assert not (env["out_root"] / f"{rm.COMPACT}.partial").exists()
    assert not list(env["out_root"].glob(".rebuild_backup_*"))
    assert (old_pruned / "model.safetensors").read_text(encoding="utf-8") == "model-old"
    assert (old_gguf / rm.GGUF_FILES[0]).read_bytes() == b"GGUFold"

    doc = json.loads((env["log_dir"] / "rebuild_report.json").read_text(encoding="utf-8"))
    assert doc["status"] == "failed"
    assert "build_compact_model" in doc["error"]
    statuses = {c["step"]: c["status"] for c in doc["commands"]}
    assert statuses == {
        "merge_lora": "ok",
        "build_compact_model": "failed",
        "prune_text_vocab": "skipped",
        "remove_compact": "skipped",
        "convert_mita_gguf": "skipped",
    }


def test_execute_failure_at_gguf_restores_all_old_outputs(env: dict, capsys: pytest.CaptureFixture) -> None:
    old_models = env["out_root"] / rm.MODELS
    _write_models(old_models, "old")
    old_pruned = env["out_root"] / rm.PRUNED
    _write_pruned(old_pruned, "old")
    old_gguf = env["out_root"] / rm.GGUF
    _write_gguf(old_gguf, "old")

    runner, _ = _fake_runner(fail_step="convert_mita_gguf")
    ctx = _ctx(env, "--yes", "--force")
    capsys.readouterr()
    with pytest.raises(rm.RebuildError, match="convert_mita_gguf"):
        rm.execute(ctx, runner)

    assert (old_models / "model.safetensors").read_text(encoding="utf-8") == "model-old"
    assert (old_pruned / "model.safetensors").read_text(encoding="utf-8") == "model-old"
    assert (old_gguf / rm.GGUF_FILES[0]).read_bytes() == b"GGUFold"
    assert not (env["out_root"] / rm.COMPACT).exists()
    assert not list(env["out_root"].glob(".rebuild_backup_*"))
    doc = json.loads((env["log_dir"] / "rebuild_report.json").read_text(encoding="utf-8"))
    assert doc["status"] == "failed"
    assert str(env["log_dir"]) in doc["error"] or "log" in doc["error"]


def test_execute_failure_without_previous_outputs_leaves_no_artifacts(env: dict, capsys: pytest.CaptureFixture) -> None:
    runner, _ = _fake_runner(fail_step="convert_mita_gguf")
    ctx = _ctx(env, "--yes")
    capsys.readouterr()
    with pytest.raises(rm.RebuildError):
        rm.execute(ctx, runner)

    for name in (rm.MODELS, rm.COMPACT, rm.PRUNED, rm.GGUF, f"{rm.COMPACT}.partial"):
        assert not (env["out_root"] / name).exists()
    assert not list(env["out_root"].glob(".rebuild_backup_*"))
    doc = json.loads((env["log_dir"] / "rebuild_report.json").read_text(encoding="utf-8"))
    assert doc["status"] == "failed"


@pytest.mark.parametrize("mutation", ["merge_in_progress", "missing_gguf", "wrong_magic"])
def test_post_build_validation_failure_rolls_back(env: dict, mutation: str, capsys: pytest.CaptureFixture) -> None:
    def mutate(step: str, path: Path) -> None:
        if mutation == "merge_in_progress" and step == "merge_lora":
            (path / "MERGE_IN_PROGRESS").write_text("x", encoding="utf-8")
        elif mutation == "missing_gguf" and step == "convert_mita_gguf":
            (path / rm.GGUF_FILES[-1]).unlink()
        elif mutation == "wrong_magic" and step == "convert_mita_gguf":
            (path / rm.GGUF_FILES[0]).write_bytes(b"XXXXnot-gguf")

    runner, _ = _fake_runner(mutate=mutate)
    ctx = _ctx(env, "--yes")
    capsys.readouterr()
    with pytest.raises(rm.RebuildError):
        rm.execute(ctx, runner)

    for name in (rm.MODELS, rm.COMPACT, rm.PRUNED, rm.GGUF):
        assert not (env["out_root"] / name).exists()
    assert not list(env["out_root"].glob(".rebuild_backup_*"))
    doc = json.loads((env["log_dir"] / "rebuild_report.json").read_text(encoding="utf-8"))
    assert doc["status"] == "failed"


def test_source_modification_detected(env: dict, capsys: pytest.CaptureFixture) -> None:
    def mutate(step: str, path: Path) -> None:
        if step == "merge_lora":
            (env["ckpt"] / "adapter_model.safetensors").write_bytes(b"tampered")

    runner, _ = _fake_runner(mutate=mutate)
    ctx = _ctx(env, "--yes")
    capsys.readouterr()
    with pytest.raises(rm.RebuildError, match="source .* changed"):
        rm.execute(ctx, runner)
    doc = json.loads((env["log_dir"] / "rebuild_report.json").read_text(encoding="utf-8"))
    assert doc["status"] == "failed"


def test_cli_build_end_to_end_with_fake_runner(
    env: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    runner, calls = _fake_runner()
    monkeypatch.setattr(rm, "run_tool_command", runner)
    rm.main(_args(env, "--yes"))
    out = capsys.readouterr().out
    assert "rebuild complete:" in out
    assert str(env["log_dir"] / "rebuild_report.json") in out
    assert len(calls) == 4
    assert (env["log_dir"] / "rebuild_report.json").is_file()


# ---------------------------------------------------------------- review regressions
def test_first_step_failure_preserves_preexisting_leftovers(env: dict, capsys: pytest.CaptureFixture) -> None:
    pruned_old = env["out_root"] / f"{rm.PRUNED}.old"
    pruned_old.mkdir()
    (pruned_old / "keep.txt").write_text("keep", encoding="utf-8")
    gguf_partial = env["out_root"] / f"{rm.GGUF}.partial"
    gguf_partial.mkdir()
    (gguf_partial / "keep.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(SystemExit):
        rm.main(_args(env))
    err = capsys.readouterr().err
    assert f"{rm.PRUNED}.old" in err
    assert f"{rm.GGUF}.partial" in err

    runner, _ = _fake_runner(fail_step="merge_lora")
    ctx = _ctx(env, "--yes", "--force")
    capsys.readouterr()
    with pytest.raises(rm.RebuildError):
        rm.execute(ctx, runner)
    assert (pruned_old / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert (gguf_partial / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert not list(env["out_root"].glob(".rebuild_backup_*"))


def test_stale_pruned_leftovers_dryrun_and_success_cleanup(env: dict, capsys: pytest.CaptureFixture) -> None:
    old = env["out_root"] / f"{rm.PRUNED}.old"
    old.mkdir()
    (old / "keep.txt").write_text("keep", encoding="utf-8")
    partial = env["out_root"] / f"{rm.PRUNED}.partial"
    partial.mkdir()

    with pytest.raises(SystemExit):
        rm.main(_args(env))
    assert f"{rm.PRUNED}.old" in capsys.readouterr().err

    rm.main(_args(env, "--force"))
    out = capsys.readouterr().out
    assert f"stashes stale {rm.PRUNED}.partial, {rm.PRUNED}.old" in out
    assert old.is_dir() and partial.is_dir()

    runner, _ = _fake_runner()
    ctx = _ctx(env, "--yes", "--force")
    capsys.readouterr()
    report = rm.execute(ctx, runner)
    assert report["status"] == "ok"
    assert not old.exists()
    assert not partial.exists()
    assert not list(env["out_root"].glob(".rebuild_backup_*"))


def test_gguf_internal_partial_detected_and_preserved_on_early_failure(
    env: dict, capsys: pytest.CaptureFixture
) -> None:
    gguf = env["out_root"] / rm.GGUF
    gguf.mkdir()
    temp = gguf / "omnivoice-mita-base-F16.gguf.partial"
    temp.write_text("partial", encoding="utf-8")

    with pytest.raises(SystemExit):
        rm.main(_args(env))
    err = capsys.readouterr().err
    assert ".gguf.partial" in err
    assert "--force" in err

    runner, _ = _fake_runner(fail_step="merge_lora")
    ctx = _ctx(env, "--yes", "--force")
    capsys.readouterr()
    with pytest.raises(rm.RebuildError):
        rm.execute(ctx, runner)
    assert temp.is_file()


@pytest.mark.parametrize(
    "rel",
    [
        f"{rm.COMPACT}.partial",
        f"{rm.COMPACT}.old",
        f"{rm.PRUNED}.partial",
        f"{rm.PRUNED}.old",
        f"{rm.GGUF}.partial",
        f"{rm.GGUF}.old",
        f"{rm.GGUF}/omnivoice-mita-base-F16.gguf.partial",
        ".rebuild_backup_custom",
    ],
)
def test_log_dir_overlapping_managed_temp_or_backup_rejected(
    env: dict, rel: str, capsys: pytest.CaptureFixture
) -> None:
    with pytest.raises(SystemExit):
        rm.main(_args_with_log_dir(env, env["out_root"] / rel))
    assert "log dir safe" in capsys.readouterr().err


def test_existing_backup_dir_warned_not_deleted_and_log_rejected(env: dict, capsys: pytest.CaptureFixture) -> None:
    stale = env["out_root"] / ".rebuild_backup_old"
    stale.mkdir()
    (stale / "keep.txt").write_text("keep", encoding="utf-8")

    rm.main(_args(env, "--force"))
    out = capsys.readouterr().out
    assert "[WARN]" in out
    assert str(stale) in out
    assert (stale / "keep.txt").read_text(encoding="utf-8") == "keep"

    with pytest.raises(SystemExit):
        rm.main(_args_with_log_dir(env, stale / "logs", "--force"))
    assert "log dir safe" in capsys.readouterr().err

    runner, _ = _fake_runner()
    ctx = _ctx(env, "--yes", "--force")
    capsys.readouterr()
    report = rm.execute(ctx, runner)
    assert report["status"] == "ok"
    assert report["preflight_stale_backup_dirs"] == [str(stale)]
    assert (stale / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_output_root_file_rejected(env: dict, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    f = tmp_path / "output_root_file"
    f.write_text("x", encoding="utf-8")
    argv = _args(env)
    argv[argv.index("--output-root") + 1] = str(f)
    with pytest.raises(SystemExit):
        rm.main(argv)
    assert "output_root is dir or absent" in capsys.readouterr().err


def test_log_dir_file_rejected(env: dict, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    f = tmp_path / "log_dir_file"
    f.write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit):
        rm.main(_args_with_log_dir(env, f))
    assert "log dir is dir or absent" in capsys.readouterr().err


def test_outputs_and_log_dir_isolation_rejected(env: dict, capsys: pytest.CaptureFixture) -> None:
    argv = _args(env)
    argv[argv.index("--output-root") + 1] = str(env["ckpt"] / "out")
    with pytest.raises(SystemExit):
        rm.main(argv)
    assert "outputs isolated" in capsys.readouterr().err

    argv = _args(env)
    argv[argv.index("--output-root") + 1] = str(env["base"] / "out")
    with pytest.raises(SystemExit):
        rm.main(argv)
    assert "outputs isolated" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        rm.main(_args_with_log_dir(env, env["ckpt"] / "logs"))
    assert "log dir safe" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        rm.main(_args_with_log_dir(env, env["base"] / "logs"))
    assert "log dir safe" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        rm.main(_args_with_log_dir(env, env["ckpt"].parent))
    assert "log dir safe" in capsys.readouterr().err


def test_restore_failure_keeps_backup_and_reports_rollback_errors(
    env: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    old_models = env["out_root"] / rm.MODELS
    _write_models(old_models, "old")
    (old_models / "old_marker.txt").write_text("old", encoding="utf-8")
    runner, _ = _fake_runner(fail_step="build_compact_model")
    ctx = _ctx(env, "--yes", "--force")
    capsys.readouterr()

    real_remove = rm.remove_path
    models_path = env["out_root"] / rm.MODELS

    def flaky_remove(p: Path) -> None:
        if Path(p) == models_path:
            raise PermissionError("locked")
        real_remove(p)

    monkeypatch.setattr(rm, "remove_path", flaky_remove)
    with pytest.raises(rm.RebuildError) as ei:
        rm.execute(ctx, runner)
    assert "rollback errors" in str(ei.value)

    doc = json.loads((env["log_dir"] / "rebuild_report.json").read_text(encoding="utf-8"))
    assert doc["status"] == "failed"
    assert doc["rollback_errors"]
    backup_root = Path(doc["backup_root"])
    assert (backup_root / rm.MODELS / "old_marker.txt").read_text(encoding="utf-8") == "old"
    assert models_path.exists()


def test_rollback_recreates_preexisting_empty_dirs(env: dict, capsys: pytest.CaptureFixture) -> None:
    (env["out_root"] / rm.MODELS).mkdir()
    (env["out_root"] / rm.PRUNED).mkdir()
    runner, _ = _fake_runner(fail_step="convert_mita_gguf")
    ctx = _ctx(env, "--yes")
    capsys.readouterr()
    with pytest.raises(rm.RebuildError):
        rm.execute(ctx, runner)

    for name in (rm.MODELS, rm.PRUNED):
        p = env["out_root"] / name
        assert p.is_dir()
        assert not any(p.iterdir())
    assert not (env["out_root"] / rm.GGUF).exists()
    assert not (env["out_root"] / rm.COMPACT).exists()


def test_failure_during_prune_with_runner_raising_exception(env: dict, capsys: pytest.CaptureFixture) -> None:
    old_models = env["out_root"] / rm.MODELS
    _write_models(old_models, "old")
    old_pruned = env["out_root"] / rm.PRUNED
    _write_pruned(old_pruned, "old")
    stale_old = env["out_root"] / f"{rm.PRUNED}.old"
    stale_old.mkdir()
    (stale_old / "keep.txt").write_text("keep", encoding="utf-8")

    def runner(cmd: list[str], log_path: Path, env_extra: dict | None) -> int:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("log\n", encoding="utf-8")
        module = cmd[2]
        if module == "mita.train.merge_lora":
            _write_models(Path(cmd[cmd.index("--out-dir") + 1]), "new")
        elif module == "mita.model.build_compact_model":
            d = Path(cmd[cmd.index("--dst") + 1])
            d.mkdir(parents=True, exist_ok=True)
            (d / "compact.marker").write_text("x", encoding="utf-8")
        elif module == "mita.model.prune_text_vocab":
            d = Path(cmd[cmd.index("--dst") + 1])
            Path(str(d) + ".partial").mkdir(parents=True, exist_ok=True)
            raise RuntimeError("boom in prune")
        return 0

    ctx = _ctx(env, "--yes", "--force")
    capsys.readouterr()
    with pytest.raises(rm.RebuildError, match="prune_text_vocab failed: RuntimeError: boom in prune"):
        rm.execute(ctx, runner)

    assert (old_models / "model.safetensors").read_text(encoding="utf-8") == "model-old"
    assert (old_pruned / "model.safetensors").read_text(encoding="utf-8") == "model-old"
    assert (stale_old / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert not Path(str(env["out_root"] / rm.PRUNED) + ".partial").exists()
    assert not (env["out_root"] / rm.COMPACT).exists()
    assert not list(env["out_root"].glob(".rebuild_backup_*"))
    doc = json.loads((env["log_dir"] / "rebuild_report.json").read_text(encoding="utf-8"))
    assert doc["status"] == "failed"


def test_soup_execute_end_to_end(env: dict, capsys: pytest.CaptureFixture) -> None:
    runner, calls = _fake_runner()
    ctx = _ctx(env, "--yes", kind="soup")
    capsys.readouterr()
    report = rm.execute(ctx, runner)
    assert report["status"] == "ok"
    assert report["source_kind"] == "soup"
    assert report["source_path"] == str(env["soup"])
    assert report["adapter_sha256"] == hashlib.sha256(b"soup-weights").hexdigest()
    assert report["soup_meta"]["name"] == "soup-345"
    assert len(calls) == 4
    assert (env["out_root"] / rm.MODELS / "model.safetensors").read_text(encoding="utf-8") == "model-new"
    assert (env["soup"] / "soup_meta.json").is_file()


def test_keyboard_interrupt_rolls_back_and_reraises(env: dict, capsys: pytest.CaptureFixture) -> None:
    old_models = env["out_root"] / rm.MODELS
    _write_models(old_models, "old")
    (old_models / "old_marker.txt").write_text("old", encoding="utf-8")

    def runner(cmd: list[str], log_path: Path, env_extra: dict | None) -> int:
        if cmd[2] == "mita.train.merge_lora":
            _write_models(Path(cmd[cmd.index("--out-dir") + 1]), "new")
            raise KeyboardInterrupt
        return 0

    ctx = _ctx(env, "--yes", "--force")
    capsys.readouterr()
    with pytest.raises(KeyboardInterrupt):
        rm.execute(ctx, runner)

    assert (old_models / "old_marker.txt").read_text(encoding="utf-8") == "old"
    assert (old_models / "model.safetensors").read_text(encoding="utf-8") == "model-old"
    assert not list(env["out_root"].glob(".rebuild_backup_*"))
    assert not (env["out_root"] / rm.COMPACT).exists()
    doc = json.loads((env["log_dir"] / "rebuild_report.json").read_text(encoding="utf-8"))
    assert doc["status"] == "failed"
    assert "KeyboardInterrupt" in doc["error"]


class _FakeStdout:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        raise self.exc

    def close(self) -> None:
        self.closed = True


class _FakeProc:
    def __init__(self, exc: BaseException, timeout_exc: Exception | None = None) -> None:
        self.stdout = _FakeStdout(exc)
        self.timeout_exc = timeout_exc
        self.terminated = False
        self.killed = False
        self.waits: list[int | None] = []

    def poll(self):
        return None

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if timeout is not None and self.timeout_exc is not None and not self.killed:
            raise self.timeout_exc
        return 0

    def kill(self) -> None:
        self.killed = True


def test_run_tool_command_interrupt_terminates_child_and_closes_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc = _FakeProc(KeyboardInterrupt())
    monkeypatch.setattr(rm.subprocess, "Popen", lambda *a, **k: proc)
    with pytest.raises(KeyboardInterrupt):
        rm.run_tool_command(["fake-cmd"], tmp_path / "step.log")
    assert proc.terminated
    assert not proc.killed
    assert proc.waits == [5]
    assert proc.stdout.closed


def test_run_tool_command_interrupt_timeout_kills_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    timeout = subprocess.TimeoutExpired("fake-cmd", 5)
    proc = _FakeProc(KeyboardInterrupt(), timeout_exc=timeout)
    monkeypatch.setattr(rm.subprocess, "Popen", lambda *a, **k: proc)
    with pytest.raises(KeyboardInterrupt):
        rm.run_tool_command(["fake-cmd"], tmp_path / "step.log")
    assert proc.terminated
    assert proc.killed
    assert proc.waits == [5, None]
    assert proc.stdout.closed


def test_initial_running_report_written_before_backup_mutation(env: dict, capsys: pytest.CaptureFixture) -> None:
    old_models = env["out_root"] / rm.MODELS
    _write_models(old_models, "old")
    (old_models / "old_marker.txt").write_text("old", encoding="utf-8")
    base_runner, _ = _fake_runner()
    seen: dict = {}

    def runner(cmd: list[str], log_path: Path, env_extra: dict | None) -> int:
        if cmd[2] == "mita.train.merge_lora" and not seen:
            rp = env["log_dir"] / "rebuild_report.json"
            seen["exists"] = rp.is_file()
            if rp.is_file():
                doc = json.loads(rp.read_text(encoding="utf-8"))
                seen["doc"] = doc
                backup_root = Path(doc["backup_root"])
                seen["backup_has_old"] = (backup_root / rm.MODELS / "old_marker.txt").is_file()
        return base_runner(cmd, log_path, env_extra)

    ctx = _ctx(env, "--yes", "--force")
    capsys.readouterr()
    report = rm.execute(ctx, runner)
    assert report["status"] == "ok"
    assert seen["exists"] is True
    assert seen["doc"]["status"] == "running"
    assert seen["doc"]["backup_root"] == str(ctx["backup_root"])
    assert seen["doc"]["commands"] == []
    assert seen["backup_has_old"] is True


def test_post_success_backup_cleanup_failure_does_not_rollback(
    env: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    old_models = env["out_root"] / rm.MODELS
    _write_models(old_models, "old")
    (old_models / "old_marker.txt").write_text("old", encoding="utf-8")
    runner, _ = _fake_runner()
    ctx = _ctx(env, "--yes", "--force")
    capsys.readouterr()

    real_rmtree = rm.shutil.rmtree

    def fail_backup_rmtree(path, *a, **k):
        if Path(path) == ctx["backup_root"]:
            raise PermissionError("backup locked")
        return real_rmtree(path, *a, **k)

    monkeypatch.setattr(rm.shutil, "rmtree", fail_backup_rmtree)
    report = rm.execute(ctx, runner)
    assert report["status"] == "ok"
    assert report.get("backup_cleanup_error")

    models = env["out_root"] / rm.MODELS
    assert (models / "model.safetensors").read_text(encoding="utf-8") == "model-new"
    assert not (models / "old_marker.txt").exists()
    assert (ctx["backup_root"] / rm.MODELS / "old_marker.txt").read_text(encoding="utf-8") == "old"
    doc = json.loads((env["log_dir"] / "rebuild_report.json").read_text(encoding="utf-8"))
    assert doc["status"] == "ok"
    assert doc.get("backup_cleanup_error")


def test_post_success_report_write_failure_does_not_rollback(
    env: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    old_models = env["out_root"] / rm.MODELS
    _write_models(old_models, "old")
    (old_models / "old_marker.txt").write_text("old", encoding="utf-8")
    runner, _ = _fake_runner()
    ctx = _ctx(env, "--yes", "--force")
    capsys.readouterr()

    calls = {"n": 0}
    real_write = rm.write_report_file

    def flaky_write(path: Path, report: dict) -> None:
        calls["n"] += 1
        if calls["n"] > 1:
            raise OSError("disk full")
        real_write(path, report)

    monkeypatch.setattr(rm, "write_report_file", flaky_write)
    report = rm.execute(ctx, runner)
    assert report["status"] == "ok"
    assert calls["n"] == 2
    assert not ctx["backup_root"].exists()
    models = env["out_root"] / rm.MODELS
    assert (models / "model.safetensors").read_text(encoding="utf-8") == "model-new"
    assert not (models / "old_marker.txt").exists()
    doc = json.loads((env["log_dir"] / "rebuild_report.json").read_text(encoding="utf-8"))
    assert doc["status"] == "running"


def test_probe_runtime_checks_tokenizers_and_transformers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict = {}

    def fake_probe(code: str, python: Path, env_extra: dict | None = None) -> tuple[int, str]:
        seen["code"] = code
        return 0, "torch mock"

    monkeypatch.setattr(rm, "_run_probe", fake_probe)
    assert rm.probe_runtime(Path("fake.exe")) == "torch mock"
    for name in ("torch", "safetensors", "omnivoice", "tokenizers", "transformers"):
        assert name in seen["code"]


def test_execute_writes_card_and_incomplete_manifest(env: dict, capsys: pytest.CaptureFixture) -> None:
    runner, _ = _fake_runner()
    ctx = _ctx(env, "--yes")
    capsys.readouterr()
    report = rm.execute(ctx, runner)
    assert report["status"] == "ok"

    card_src = Path(__file__).resolve().parents[1] / "docs" / "hf" / "README.md"
    readme = env["out_root"] / "README.md"
    assert readme.read_bytes() == card_src.read_bytes()

    doc = json.loads((env["out_root"] / "build.json").read_text(encoding="utf-8"))
    assert doc["schema_version"] == 1
    assert doc["build_id"] == env["out_root"].name
    assert doc["status"] == "incomplete"
    assert doc["inventoried_at"] is None
    assert doc["created_at"]
    prov = doc["provenance"]
    assert prov["status"] == "verified"
    assert prov["origin"] == "rebuild_models"
    assert prov["source"]["kind"] == "checkpoint"
    assert prov["source"]["id"] == "checkpoint-2400"
    assert prov["source"]["available"] is True
    assert prov["source"]["sha256"] == hashlib.sha256(b"adapter-weights").hexdigest()
    assert prov["source"]["adapter_config"]["r"] == 16
    assert prov["base"]["resolved_path"] == str(env["base"])
    assert prov["base"]["model_safetensors_sha256"] == hashlib.sha256(b"base-weights").hexdigest()
    assert prov["base"]["repo"] == "k2-fsa/OmniVoice"
    assert prov["base"]["commit"] == COMMIT
    assert [s["step"] for s in prov["transformations"]["pipeline"]] == [
        "merge_lora",
        "build_compact_model",
        "prune_text_vocab",
        "convert_mita_gguf",
        "hf_card",
    ]
    assert prov["tool_revisions"]["tools"]
    assert prov["limitations"] == []

    files = doc["files"]
    assert "build.json" not in files
    assert files["models/model.safetensors"] == {
        "sha256": hashlib.sha256(b"model-new").hexdigest(),
        "bytes": len(b"model-new"),
    }
    assert "models_compact_pruned/prune_meta.json" in files
    assert "models_gguf/" + rm.GGUF_FILES[0] in files
    assert files["README.md"] == {
        "sha256": hashlib.sha256(card_src.read_bytes()).hexdigest(),
        "bytes": len(card_src.read_bytes()),
    }
    assert all(not rel.startswith("build/") for rel in files)
    assert report["build_manifest"] == str(env["out_root"] / "build.json")
    assert report["readme"]["sha256"] == files["README.md"]["sha256"]


def test_execute_soup_manifest_records_soup_source(env: dict, capsys: pytest.CaptureFixture) -> None:
    runner, _ = _fake_runner()
    ctx = _ctx(env, "--yes", kind="soup")
    capsys.readouterr()
    rm.execute(ctx, runner)
    doc = json.loads((env["out_root"] / "build.json").read_text(encoding="utf-8"))
    source = doc["provenance"]["source"]
    assert source["kind"] == "soup"
    assert source["id"] == "soup-345"
    assert source["soup_meta"]["name"] == "soup-345"


def test_manifest_write_failure_rolls_back_card_manifest_and_outputs(
    env: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    old_models = env["out_root"] / rm.MODELS
    _write_models(old_models, "old")
    (env["out_root"] / "README.md").write_text("old card", encoding="utf-8")
    (env["out_root"] / "build.json").write_text('{"old": true}', encoding="utf-8")
    runner, _ = _fake_runner()
    ctx = _ctx(env, "--yes", "--force")
    capsys.readouterr()

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(rm.build_manifest, "write_incomplete_manifest", boom)
    with pytest.raises(rm.RebuildError, match="disk full"):
        rm.execute(ctx, runner)

    assert (env["out_root"] / "README.md").read_text(encoding="utf-8") == "old card"
    assert (env["out_root"] / "build.json").read_text(encoding="utf-8") == '{"old": true}'
    assert (old_models / "model.safetensors").read_text(encoding="utf-8") == "model-old"
    assert not list(env["out_root"].glob(".rebuild_backup_*"))
    doc = json.loads((env["log_dir"] / "rebuild_report.json").read_text(encoding="utf-8"))
    assert doc["status"] == "failed"


def test_manifest_write_failure_leaves_no_new_card_or_manifest(
    env: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    runner, _ = _fake_runner()
    ctx = _ctx(env, "--yes")
    capsys.readouterr()

    def boom(*args, **kwargs):
        raise OSError("boom")

    monkeypatch.setattr(rm.build_manifest, "write_incomplete_manifest", boom)
    with pytest.raises(rm.RebuildError):
        rm.execute(ctx, runner)
    assert not (env["out_root"] / "README.md").exists()
    assert not (env["out_root"] / "build.json").exists()
    for name in (rm.MODELS, rm.COMPACT, rm.PRUNED, rm.GGUF):
        assert not (env["out_root"] / name).exists()


# ---------------------------------------------------------------- protected write targets
@pytest.mark.parametrize(
    "rel",
    [
        "eval/build-out",
        "configs/build-out",
        "mita/build-out",
        "docs/build-out",
        "scripts/build-out",
        "requirements/build-out",
        "tests/build-out",
        "artifacts/inputs/dataset",
        "artifacts/derived/omni",
        "artifacts/releases/build-out",
        "artifacts/models",
    ],
)
def test_rebuild_refuses_protected_output_root(
    env: dict, rel: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    repo = _promoted_repo(tmp_path, monkeypatch)
    target = repo / rel
    argv = _args(env, "--force")
    argv[argv.index("--output-root") + 1] = str(target)
    with pytest.raises(SystemExit):
        rm.main(argv)
    err = capsys.readouterr().err
    assert "output_root is an allowed write target" in err or "output_root is not a promoted build" in err
    assert not target.exists()


def test_rebuild_refuses_output_root_tracked_root_file(
    env: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    repo = _promoted_repo(tmp_path, monkeypatch)
    (repo / "README.md").write_text("# repo readme\n", encoding="utf-8")
    argv = _args(env, "--force")
    argv[argv.index("--output-root") + 1] = str(repo / "README.md")
    with pytest.raises(SystemExit):
        rm.main(argv)
    assert "output_root is dir or absent" in capsys.readouterr().err


def test_rebuild_log_dir_protected_targets_rejected(
    env: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    repo = _promoted_repo(tmp_path, monkeypatch)
    cases = [
        (repo / "artifacts" / "models" / "promo-1" / "logs", "promoted build"),
        (repo / "eval" / "logs", "protected project area"),
        (repo / "tests" / "logs", "protected project area"),
        (repo / "artifacts" / "inputs" / "dataset" / "logs", "read-only artifact tree"),
        (repo / "README.md", "protected root file"),
    ]
    for log_dir, needle in cases:
        argv = [*_default_args(env, "--build-id", "fresh-log"), "--log-dir", str(log_dir)]
        with pytest.raises(SystemExit):
            rm.main(argv)
        err = capsys.readouterr().err
        assert "log dir safe" in err
        assert needle in err
        assert not log_dir.exists()


def test_rebuild_log_dir_overlapping_output_root_rejected(
    env: dict, capsys: pytest.CaptureFixture
) -> None:
    for log_dir in (env["out_root"], env["out_root"] / "logs", env["out_root"].parent):
        with pytest.raises(SystemExit):
            rm.main(_args_with_log_dir(env, log_dir))
        err = capsys.readouterr().err
        assert "log dir safe" in err
        assert "overlaps output_root" in err
    assert not env["log_dir"].exists()


def test_explicit_nonempty_output_root_requires_force_and_empty_allowed(
    env: dict, capsys: pytest.CaptureFixture
) -> None:
    rm.main(_args(env))
    assert "DRY-RUN" in capsys.readouterr().out  # existing empty output_root is allowed

    readme = env["out_root"] / "README.md"
    readme.write_text("existing card\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        rm.main(_args(env))
    err = capsys.readouterr().err
    assert "--force" in err
    assert "target build dir non-empty" in err
    assert readme.read_text(encoding="utf-8") == "existing card\n"

    rm.main(_args(env, "--force"))
    assert "DRY-RUN" in capsys.readouterr().out
    assert readme.read_text(encoding="utf-8") == "existing card\n"


def test_stale_build_top_level_dir_refused_even_with_force(
    env: dict, capsys: pytest.CaptureFixture
) -> None:
    stale = env["out_root"] / "build"
    stale.mkdir()
    (stale / "README.md").write_text("# stale package\n", encoding="utf-8")

    with pytest.raises(SystemExit):
        rm.main(_args(env, "--force"))
    err = capsys.readouterr().err
    assert "unexpected" in err
    assert "build" in err
    assert "--force" in err
    assert (stale / "README.md").read_text(encoding="utf-8") == "# stale package\n"
    assert not env["log_dir"].exists()


def _promoted_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, build_id: str = "promo-1") -> Path:
    repo = tmp_path / "repo"
    card = repo / "docs" / "hf" / "README.md"
    card.parent.mkdir(parents=True, exist_ok=True)
    card.write_text("# card\n", encoding="utf-8")
    releases = repo / "artifacts" / "releases"
    releases.mkdir(parents=True, exist_ok=True)
    doc = {"schema_version": 1, "release_id": "r1", "build_id": build_id}
    (releases / "current.json").write_text(json.dumps(doc), encoding="utf-8")
    (releases / "r1.json").write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(rm.paths, "REPO_ROOT", repo)
    return repo


def test_rebuild_refuses_promoted_target_even_with_force(
    env: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    repo = _promoted_repo(tmp_path, monkeypatch)
    promoted_dir = repo / "artifacts" / "models" / "promo-1"

    with pytest.raises(SystemExit):
        rm.main(_default_args(env, "--build-id", "promo-1", "--force"))
    captured = capsys.readouterr()
    assert "output_root is not a promoted build" in captured.out
    assert "promoted build 'promo-1'" in captured.err
    assert "use a new build ID instead" in captured.err

    argv = _args(env, "--force")
    argv[argv.index("--output-root") + 1] = str(promoted_dir)
    with pytest.raises(SystemExit):
        rm.main(argv)
    assert "promoted build 'promo-1'" in capsys.readouterr().err

    argv = _args(env, "--force")
    argv[argv.index("--output-root") + 1] = str(promoted_dir / "nested")
    with pytest.raises(SystemExit):
        rm.main(argv)
    assert "promoted build 'promo-1'" in capsys.readouterr().err

    argv = _args(env)
    argv[argv.index("--output-root") + 1] = str(repo / "artifacts" / "models")
    with pytest.raises(SystemExit):
        rm.main(argv)
    assert "promoted build 'promo-1'" in capsys.readouterr().err


def test_rebuild_allows_unpromoted_new_build_with_promoted_present(
    env: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    repo = _promoted_repo(tmp_path, monkeypatch)
    rm.main(_default_args(env, "--build-id", "fresh-1"))
    out = capsys.readouterr().out
    assert "DRY-RUN" in out
    assert "output_root is not a promoted build" in out
    assert "card source exists" in out
    assert not (repo / "artifacts" / "models" / "fresh-1").exists()

    argv = _args(env)
    argv[argv.index("--output-root") + 1] = str(repo / "artifacts" / "models" / "fresh-2")
    rm.main(argv)
    assert "DRY-RUN" in capsys.readouterr().out


def test_source_adapter_sha_mismatch_detected_even_with_same_size_and_mtime(
    env: dict, capsys: pytest.CaptureFixture
) -> None:
    def mutate(step: str, path: Path) -> None:
        if step == "merge_lora":
            p = env["ckpt"] / "adapter_model.safetensors"
            st = p.stat()
            original = p.read_bytes()
            p.write_bytes(bytes([original[0] ^ 0xFF]) + original[1:])
            os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))

    runner, _ = _fake_runner(mutate=mutate)
    ctx = _ctx(env, "--yes")
    capsys.readouterr()
    with pytest.raises(rm.RebuildError, match="source adapter_model.safetensors sha256 changed"):
        rm.execute(ctx, runner)
    doc = json.loads((env["log_dir"] / "rebuild_report.json").read_text(encoding="utf-8"))
    assert doc["status"] == "failed"
    assert "sha256 changed" in doc["error"]
