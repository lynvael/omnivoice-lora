"""Offline tests for run_train and the server-side training package (no ssh/GPU/torch)."""

from __future__ import annotations

import copy
import io
import json
import os
import shlex
import shutil
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from mita import paths as project_paths
from mita.remote import checkpoints, clean_server, common, jobs, paths, pull_server, run_train, transport
from mita.remote.training import checks, config, data, disk, model_checks, prepare, scheduler, trainer, worker

RUN = "smoke-60-20261229T153012Z"
FIXED_NOW = datetime(2026, 12, 29, 15, 30, 12, tzinfo=UTC)
GB = disk.GB


def make_repo(tmp_path: Path, *, config_names: tuple[str, ...] = (
    "train_config_smoke.json",
    "train_config_mita_v2_base.json",
    "train_config_mita_v2_freeze_audio_both.json",
    "train_config_mita_v2_dropout_0.json",
)) -> Path:
    real = project_paths.repo_root()
    repo = tmp_path / "omnivoice"
    conf = repo / "configs"
    conf.mkdir(parents=True)
    for name in config_names:
        shutil.copyfile(real / "configs" / name, conf / name)
    for split, count, duration in (("train", "150", "486.732"), ("dev", "40", "131.402")):
        base = repo / "artifacts" / "derived" / "omni_v2" / "shards" / split
        (base / "audios").mkdir(parents=True)
        (base / "txts").mkdir(parents=True)
        (base / "audios" / "shard-000000.tar").write_bytes(b"tar")
        (base / "txts" / "shard-000000.jsonl").write_bytes(b"{}\n")
        tar = f"C:\\src\\artifacts\\derived\\omni_v2\\shards\\{split}\\audios\\shard-000000.tar"
        jsonl = f"C:\\src\\artifacts\\derived\\omni_v2\\shards\\{split}\\txts\\shard-000000.jsonl"
        (base / "data.lst").write_text(f"{tar} {jsonl} {count} {duration}\n", encoding="utf-8", newline="\n")
    data_config = {
        "train": [{"manifest_path": ["C:/src/artifacts/derived/omni_v2/shards/train/data.lst"]}],
        "dev": [{"manifest_path": ["C:/src/artifacts/derived/omni_v2/shards/dev/data.lst"]}],
    }
    (conf / "data_config.json").write_text(json.dumps(data_config, indent=2) + "\n", encoding="utf-8")
    vendor_cfg = repo / "vendor" / "OmniVoice" / "omnivoice" / "training" / "config.py"
    vendor_cfg.parent.mkdir(parents=True)
    shutil.copyfile(real / "vendor" / "OmniVoice" / "omnivoice" / "training" / "config.py", vendor_cfg)
    for rel in (
        ".venv/bin/python",
        "vendor/OmniVoice/.venv/bin/python",
        "vendor/OmniVoice/.venv/bin/accelerate",
    ):
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n", encoding="utf-8")
    return repo


def ok_preflight_runner(repo, config_path, data_config_path, out_path, log_path):
    out_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "remote_train_preflight",
                "created": "2026-12-29T15:00:00+00:00",
                "ok": True,
                "checks": [{"id": "fake: all pass", "status": "pass"}],
            }
        ),
        encoding="utf-8",
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("preflight ok\n", encoding="utf-8")
    return 0


class FakeServer:
    MODULES = {
        "mita.remote.training.prepare": prepare,
        "mita.remote.pull_server": pull_server,
        "mita.remote.clean_server": clean_server,
    }

    def __init__(self, repo: Path, *, launch_ok: bool = True) -> None:
        self.repo = repo
        self.launch_ok = launch_ok
        self.calls: list[dict] = []
        self.launches: list[dict] = []

    def __call__(self, argv, stdin_text):
        script = argv[-1]
        body = shlex.split(script)[-1]
        if "setsid" in body:
            self.launches.append({"argv": list(argv), "body": body})
            if not self.launch_ok:
                return transport.CommandResult(returncode=1, stdout="", stderr="launch boom", argv=tuple(argv))
            return transport.CommandResult(returncode=0, stdout="4242\n", stderr="", argv=tuple(argv))
        tokens = shlex.split(body)
        index = tokens.index("-m")
        module_name = tokens[index + 1]
        args = tokens[index + 2:]
        args = [
            str(self.repo) if pos > 0 and args[pos - 1] == "--repo-root" else value
            for pos, value in enumerate(args)
        ]
        self.calls.append({"module": module_name, "args": args})
        code, payload = self.MODULES[module_name].run_cli(args)
        return transport.CommandResult(returncode=code, stdout=json.dumps(payload), stderr="", argv=tuple(argv))


def make_checkpoint(train_dir: Path, step: int, *, complete: bool = True) -> Path:
    ckpt = train_dir / f"checkpoint-{step}"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "adapter_config.json").write_text(json.dumps({"r": 16}), encoding="utf-8")
    if complete:
        (ckpt / "adapter_model.safetensors").write_bytes(f"adapter-{step}".encode())
        (ckpt / "optimizer.bin").write_bytes(b"opt")
    return ckpt


class Clock:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += max(1.0, seconds)


class FakeChild:
    def __init__(self, *, rc: int | None = 0, polls_before_rc: int | None = 1,
                 stop_on_signal: bool = True, on_poll=None, on_signal=None) -> None:
        self.pid = 2000
        self.pgid = 2000
        self._rc = None
        self._target_rc = rc
        self._polls_before_rc = polls_before_rc
        self.polls = 0
        self.signals: list[int] = []
        self.stop_on_signal = stop_on_signal
        self.on_poll = on_poll
        self.on_signal = on_signal

    def poll(self) -> int | None:
        self.polls += 1
        if self.on_poll is not None:
            self.on_poll(self)
        if self._rc is not None:
            return self._rc
        if self._target_rc is not None and self._polls_before_rc is not None:
            if self.polls >= self._polls_before_rc:
                self._rc = self._target_rc
        return self._rc

    def signal_group(self, sig: int) -> None:
        self.signals.append(int(sig))
        if self.on_signal is not None:
            self.on_signal(self, sig)
        if self.stop_on_signal and self._rc is None:
            self._rc = -int(sig)


class FakeSpawner:
    def __init__(self, *, setup=None, child_factory=None) -> None:
        self.setup = setup
        self.child_factory = child_factory or (lambda: FakeChild())
        self.calls: list[dict] = []

    def start(self, argv, *, cwd, env):
        self.calls.append({"argv": [str(item) for item in argv], "cwd": Path(cwd), "env": dict(env)})
        if self.setup is not None:
            self.setup(argv)
        self.child = self.child_factory()
        return self.child


def write_log(log_path: Path, steps: list[int]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        "".join(f"Step {step} | train/loss: 1.0\n" for step in steps), encoding="utf-8", newline="\n"
    )


def prepared_repo(tmp_path: Path, *, config_name: str = "train_config_smoke.json") -> tuple[Path, str]:
    repo = make_repo(tmp_path)
    source = repo / "configs" / config_name
    sha = common.sha256_file(source)
    doc = json.loads(source.read_text(encoding="utf-8"))
    run_id = paths.new_run_id(source, int(doc["steps"]), now=FIXED_NOW)
    result = prepare.prepare_run(
        repo,
        run_id,
        config_name,
        sha,
        write=True,
        preflight_runner=ok_preflight_runner,
        disk_free=lambda _: 500 * GB,
    )
    assert result["ok"], result
    return repo, run_id


# ---------------------------------------------------------------------------
# config contract


def test_all_tracked_configs_pass_contract_including_freeze_variants() -> None:
    names = sorted(project_paths.configs_root().glob("train_config_*.json"))
    assert len(names) == 14
    for path in names:
        doc = config.validate_config_file(path)
        assert config.validate_config_doc(doc) == []
    freeze = config.validate_config_file(
        project_paths.configs_root() / "train_config_mita_v2_freeze_audio_both.json"
    )
    assert freeze["lora_modules_to_save"] == []
    fields = config.training_config_fields()
    assert "steps" in fields and "lora_modules_to_save" in fields and "output_dir" in fields


def test_config_contract_rejects_unknown_missing_types_and_out_of_contract_values() -> None:
    base = config.validate_config_file(project_paths.configs_root() / "train_config_mita_v2_base.json")
    extra = copy.deepcopy(base)
    extra["surprise_knob"] = 1
    assert any("dropped" in p for p in config.validate_config_doc(extra))
    missing = copy.deepcopy(base)
    del missing["learning_rate"]
    assert any("missing" in p for p in config.validate_config_doc(missing))
    bad_type = copy.deepcopy(base)
    bad_type["steps"] = "4800"
    assert any("invalid value types" in p for p in config.validate_config_doc(bad_type))
    bad_bool = copy.deepcopy(base)
    bad_bool["use_lora"] = "yes"
    assert any("use_lora must be a boolean" in p for p in config.validate_config_doc(bad_bool))
    bad_value = copy.deepcopy(base)
    bad_value["llm_name_or_path"] = "other/model"
    assert any("values differ from the contract" in p for p in config.validate_config_doc(bad_value))
    out_of_range = copy.deepcopy(base)
    out_of_range["lora_dropout"] = 1.5
    assert any("out-of-contract" in p for p in config.validate_config_doc(out_of_range))
    bad_module = copy.deepcopy(base)
    bad_module["lora_modules_to_save"] = ["audio_embeddings", "audio_embeddings", "evil"]
    problems = config.validate_config_doc(bad_module)
    assert any("unknown modules" in p for p in problems)
    assert any("duplicates" in p for p in problems)
    optional = copy.deepcopy(base)
    optional["data_config"] = "/tmp/data.json"
    optional["output_dir"] = None
    optional["deepspeed_config"] = None
    assert config.validate_config_doc(optional) == []
    with pytest.raises(config.ConfigError):
        config.validate_config_file(project_paths.configs_root() / "missing.json")


# ---------------------------------------------------------------------------
# data preparation


def test_prepare_linux_data_writes_data_config_and_lsts(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    canonical = repo / "configs" / "data_config.json"
    before = canonical.read_bytes()
    out = repo / "artifacts" / "runs" / "experiments" / RUN
    result = data.prepare_linux_data(repo, out)
    assert result.rows == 190 and result.shards == 2
    assert result.data_config == (out / "data_config.json").resolve()
    assert canonical.read_bytes() == before
    generated = json.loads(result.data_config.read_text(encoding="utf-8"))
    train_lst = generated["train"][0]["manifest_path"][0]
    dev_lst = generated["dev"][0]["manifest_path"][0]
    assert train_lst.endswith("/data.lst")
    assert dev_lst.endswith("/data_dev.lst")
    assert Path(train_lst).is_file() and Path(dev_lst).is_file()
    text = result.data_config.read_text(encoding="utf-8")
    assert "\\" not in text and "C:/src" not in text
    for lst_path, count, duration in ((Path(train_lst), "150", "486.732"), (Path(dev_lst), "40", "131.402")):
        line = lst_path.read_text(encoding="utf-8").strip()
        parts = line.split()
        assert len(parts) == 4 and parts[2] == count and parts[3] == duration
        assert Path(parts[0]).is_file() and Path(parts[1]).is_file()
        assert "\\" not in line
    info = data.validate_data_sources(repo)
    assert info["rows"] == 190 and info["shards"] == 2 and info["manifests"] == 2
    checked = data.validate_data_paths(result.data_config, repo)
    assert checked["ok"] is True, checked["problems"]
    wrong_root = data.validate_data_paths(result.data_config, out)
    assert wrong_root["ok"] is False and any("outside allowed root" in p for p in wrong_root["problems"])


def test_prepare_linux_data_rejects_missing_shards_bad_rows_and_bad_config(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    tar = repo / "artifacts" / "derived" / "omni_v2" / "shards" / "train" / "audios" / "shard-000000.tar"
    tar.unlink()
    with pytest.raises(data.DataError, match="does not exist"):
        data.prepare_linux_data(repo, repo / "out")

    repo = make_repo(tmp_path / "bad_rows")
    lst = repo / "artifacts" / "derived" / "omni_v2" / "shards" / "train" / "data.lst"
    lst.write_text("only two fields\n", encoding="utf-8")
    with pytest.raises(data.DataError, match="expected 4 fields"):
        data.prepare_linux_data(repo, repo / "out")

    repo = make_repo(tmp_path / "bad_config")
    canonical = repo / "configs" / "data_config.json"
    canonical.write_text(json.dumps({"train": []}), encoding="utf-8")
    with pytest.raises(data.DataError, match="no train entries"):
        data.load_data_config(repo)


# ---------------------------------------------------------------------------
# preflight checks


def _cfg(**overrides):
    base = dict(
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        lora_bias="none",
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_modules_to_save=["audio_embeddings", "audio_heads"],
        learning_rate=1e-4,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _plan_dict(*, warmup: int = 120, steps: int = 2400) -> dict:
    return {"actual_scheduler": "cosine", "warmup_steps_effective": warmup, "steps": steps}


def _actual(*, modules_to_save: list[str], wrapper_prefix: str = "") -> dict:
    plan = _plan_dict()
    lora_params = 1000
    groups = {"lora": lora_params, "other": 0}
    for module, count in (("audio_embeddings", 500), ("audio_heads", 300)):
        groups[module] = count if module in modules_to_save else 0
    trainable = sum(groups.values())
    return {
        "peft": {
            "r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "lora_bias": "none",
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "modules_to_save": list(modules_to_save),
        },
        "modules_to_save_wrappers": [f"{wrapper_prefix}{m}" for m in modules_to_save],
        "param_groups": groups,
        "trainable_params": trainable,
        "optimizer": {"params": trainable},
        "scheduler_plan": plan,
        "scheduler": {
            "base_lrs": [1e-4],
            "observed": scheduler.expected_scheduler_observation(1e-4, plan),
        },
    }


def test_scheduler_plan_and_config_keys() -> None:
    plan = scheduler.scheduler_plan(
        SimpleNamespace(steps=2400, warmup_type="ratio", warmup_ratio=0.05, warmup_steps=0, lr_scheduler_type="cosine")
    )
    assert plan["ok"] is True and plan["warmup_steps_effective"] == 120 and plan["cosine_horizon_steps"] == 2400
    bad = scheduler.scheduler_plan(
        SimpleNamespace(steps=100, warmup_type="ratio", warmup_ratio=2.0, warmup_steps=0, lr_scheduler_type="cosine")
    )
    assert bad["ok"] is False and any("exceed" in p for p in bad["problems"])
    wrong_sched = scheduler.scheduler_plan(
        SimpleNamespace(steps=100, warmup_type="steps", warmup_ratio=0.0, warmup_steps=10, lr_scheduler_type="linear")
    )
    assert wrong_sched["ok"] is False and "lr_scheduler_type" in wrong_sched["problems"][0]

    keys = checks.check_config_keys({"a": 1, "extra": 0}, ("a", "b", "output_dir"))
    assert keys["dropped"] == ["extra"] and keys["missing"] == ["b"]
    assert checks.check_config_keys({"a": 1, "b": 2}, ("a", "b", "output_dir"))["ok"] is True


def test_check_lora_actual_accepts_freeze_variants_and_detects_mismatches() -> None:
    cfg = _cfg()
    assert model_checks.check_lora_actual(_actual(modules_to_save=cfg.lora_modules_to_save), cfg) == []
    frozen = _cfg(lora_modules_to_save=[])
    assert model_checks.check_lora_actual(_actual(modules_to_save=[]), frozen) == []
    hidden = _actual(modules_to_save=["audio_embeddings", "audio_heads"])
    problems = model_checks.check_lora_actual(hidden, frozen)
    assert any("modules_to_save" in p for p in problems)
    assert any("unexpectedly has trainable parameters" in p for p in problems)
    only_heads = _cfg(lora_modules_to_save=["audio_heads"])
    assert model_checks.check_lora_actual(_actual(modules_to_save=["audio_heads"]), only_heads) == []
    broken = _actual(modules_to_save=cfg.lora_modules_to_save)
    broken["peft"]["r"] = 32
    broken["scheduler"]["observed"]["lrs_by_step"]["120"] = 5e-5
    broken["optimizer"]["params"] -= 1
    found = model_checks.check_lora_actual(broken, cfg)
    assert any("r 32" in p for p in found)
    assert any("scheduler lr at step 120" in p for p in found)
    assert any("optimizer parameter count" in p for p in found)


def test_summarize_param_groups_classifies_real_peft_names() -> None:
    for save in (["audio_embeddings", "audio_heads"], ["audio_embeddings"], ["audio_heads"], []):
        rows = [
            ("base_model.model.llm.model.layers.0.self_attn.q_proj.lora_A.default.weight", True, 64),
            ("base_model.model.llm.model.embed_tokens.weight", False, 1000),
        ]
        for module, numel in (("audio_embeddings", 500), ("audio_heads", 310)):
            if module in save:
                rows.append((f"base_model.model.{module}.modules_to_save.default.weight", True, numel))
                rows.append((f"base_model.model.{module}.original_module.weight", False, numel))
            else:
                rows.append((f"base_model.model.{module}.weight", False, numel))
        _total, trainable, groups = model_checks.summarize_param_groups(rows, save)
        assert groups["lora"] == 64 and groups["other"] == 0
        assert groups["audio_embeddings"] == (500 if "audio_embeddings" in save else 0)
        assert groups["audio_heads"] == (310 if "audio_heads" in save else 0)
        assert trainable == sum(groups.values())


def test_run_preflight_reports_ok_and_missing_inputs(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    experiment = repo / "artifacts" / "runs" / "experiments" / RUN
    data_out = data.prepare_linux_data(repo, experiment)
    config_path = repo / "configs" / "train_config_smoke.json"

    def fake_lora(cfg, root):
        return [{"id": "fake lora", "status": "pass", "detail": "ok"}], {}

    report = checks.run_preflight(
        config_path,
        data_out.data_config,
        repo_root=repo,
        allowed_root=repo,
        lora_checker=fake_lora,
    )
    assert report["ok"] is True, report["summary"]
    ids = [row["id"] for row in report["checks"]]
    assert "config: values match the training contract" in ids
    assert "scheduler: warmup steps and cosine horizon" in ids
    assert "checkpoints: expected step schedule" in ids
    assert "data: config/lists paths exist, inside allowed root, 4 fields per row" in ids
    json.dumps(report, allow_nan=False)

    missing = checks.run_preflight(tmp_path / "missing.json", tmp_path / "missing_data.json", repo_root=tmp_path)
    assert missing["ok"] is False
    assert "config: file exists" in [row["id"] for row in missing["checks"]]

    bad_config = tmp_path / "bad.json"
    doc = json.loads(config_path.read_text(encoding="utf-8"))
    doc["surprise_knob"] = 1
    bad_config.write_text(json.dumps(doc), encoding="utf-8")
    failed = checks.run_preflight(bad_config, data_out.data_config, repo_root=repo, lora_checker=fake_lora)
    assert failed["ok"] is False
    assert any("dropped" in row["detail"].lower() for row in failed["checks"] if row["status"] == "fail")


# ---------------------------------------------------------------------------
# prepare + server-side run preparation


def test_prepare_run_write_and_read_only_check(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    source = repo / "configs" / "train_config_smoke.json"
    sha = common.sha256_file(source)
    check = prepare.prepare_run(repo, RUN, "train_config_smoke.json", sha, write=False, disk_free=lambda _: 500 * GB)
    assert check["ok"] is True and check["mode"] == "check"
    assert check["steps"] == 60 and check["expected_checkpoints"] == [30, 60]
    assert not (repo / "artifacts" / "runs").exists()
    result = prepare.prepare_run(
        repo, RUN, "train_config_smoke.json", sha, write=True,
        preflight_runner=ok_preflight_runner, disk_free=lambda _: 500 * GB,
    )
    assert result["ok"] is True and result["mode"] == "prepare"
    experiment = repo / "artifacts" / "runs" / "experiments" / RUN
    train = repo / "artifacts" / "runs" / "train" / RUN
    assert train.is_dir() and not any(train.iterdir())
    run_doc = common.read_json(experiment / "run.json")
    assert run_doc["run_id"] == RUN
    assert run_doc["config"] == {"name": "train_config_smoke.json", "sha256": sha}
    assert run_doc["steps"] == 60 and run_doc["save_steps"] == 30 and run_doc["logging_steps"] == 1
    assert run_doc["expected_checkpoints"] == [30, 60]
    assert run_doc["data"] == {"rows": 190, "shards": 2}
    assert (experiment / "config.json").read_bytes() == source.read_bytes()
    assert (experiment / "data_config.json").is_file()
    assert (experiment / "data.lst").is_file()
    preflight = common.read_json(experiment / "preflight.json")
    assert preflight["ok"] is True
    assert result["preflight"]["n_failed"] == 0
    again = prepare.prepare_run(repo, RUN, "train_config_smoke.json", sha, write=False, disk_free=lambda _: 500 * GB)
    assert again["ok"] is False and any("already exists" in p for p in again["problems"])


def test_prepare_run_preflight_and_disk_failures_block_train_dir(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    source = repo / "configs" / "train_config_smoke.json"
    sha = common.sha256_file(source)

    def failing_preflight(repo_root, config_path, data_config_path, out_path, log_path):
        out_path.write_text(
            json.dumps({"ok": False, "checks": [{"id": "lora: bad", "status": "fail"}]}),
            encoding="utf-8",
        )
        return 1

    failed = prepare.prepare_run(
        repo, RUN, "train_config_smoke.json", sha, write=True,
        preflight_runner=failing_preflight, disk_free=lambda _: 500 * GB,
    )
    assert failed["ok"] is False and "preflight failed" in failed["error"]
    assert not (repo / "artifacts" / "runs" / "train" / RUN).exists()
    assert not (repo / "artifacts" / "runs" / "experiments" / RUN).exists()
    assert not (repo / "artifacts" / "logs" / RUN).exists()

    repo2 = make_repo(tmp_path / "disk")
    source2 = repo2 / "configs" / "train_config_smoke.json"
    sha2 = common.sha256_file(source2)
    low = prepare.prepare_run(
        repo2, RUN, "train_config_smoke.json", sha2, write=True,
        preflight_runner=ok_preflight_runner, disk_free=lambda _: 10 * GB,
    )
    assert low["ok"] is False and "insufficient disk" in low["error"]
    assert not (repo2 / "artifacts" / "runs" / "train" / RUN).exists()
    assert not (repo2 / "artifacts" / "runs" / "experiments" / RUN).exists()
    assert not (repo2 / "artifacts" / "logs" / RUN).exists()
    wrong_sha = prepare.prepare_run(
        repo2, RUN, "train_config_smoke.json", "0" * 64, write=False, disk_free=lambda _: 500 * GB
    )
    assert wrong_sha["ok"] is False and any("sha256" in p for p in wrong_sha["problems"])


def test_prepare_failure_rolls_back_and_retry_same_run_id_succeeds(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    source = repo / "configs" / "train_config_smoke.json"
    sha = common.sha256_file(source)

    def failing_preflight(repo_root, config_path, data_config_path, out_path, log_path):
        out_path.write_text(json.dumps({"ok": False, "checks": [{"id": "x", "status": "fail"}]}), encoding="utf-8")
        return 1

    failed = prepare.prepare_run(
        repo, RUN, "train_config_smoke.json", sha, write=True,
        preflight_runner=failing_preflight, disk_free=lambda _: 500 * GB,
    )
    assert failed["ok"] is False
    experiment = repo / "artifacts" / "runs" / "experiments" / RUN
    assert not experiment.exists()
    assert not (repo / "artifacts" / "runs" / "train" / RUN).exists()
    assert not (repo / "artifacts" / "logs" / RUN).exists()

    def raising_preflight(repo_root, config_path, data_config_path, out_path, log_path):
        raise RuntimeError("preflight boom")

    with pytest.raises(RuntimeError, match="preflight boom"):
        prepare.prepare_run(
            repo, RUN, "train_config_smoke.json", sha, write=True,
            preflight_runner=raising_preflight, disk_free=lambda _: 500 * GB,
        )
    assert not experiment.exists()
    assert not (repo / "artifacts" / "logs" / RUN).exists()

    retry = prepare.prepare_run(
        repo, RUN, "train_config_smoke.json", sha, write=True,
        preflight_runner=ok_preflight_runner, disk_free=lambda _: 500 * GB,
    )
    assert retry["ok"] is True
    assert (experiment / "run.json").is_file()
    assert (repo / "artifacts" / "runs" / "train" / RUN).is_dir()
    assert not any((repo / "artifacts" / "runs" / "train" / RUN).iterdir())


# ---------------------------------------------------------------------------
# run_train command


def test_run_train_dry_run_is_read_only_and_prints_plan(tmp_path: Path, monkeypatch) -> None:
    repo = make_repo(tmp_path)
    monkeypatch.setattr(prepare.disk, "disk_free_bytes", lambda _: 500 * GB)
    monkeypatch.setattr(prepare, "gpu_info", lambda: ["0, Fake H200, 143771, 140000"])
    server = FakeServer(repo)
    out = io.StringIO()
    code = run_train.cmd_train(
        "configs/train_config_smoke.json", "work-ai", "/deploy/train", write=False,
        runner=server, out=out, repo_root=repo, now=FIXED_NOW,
    )
    assert code == 0, out.getvalue()
    text = out.getvalue()
    assert "DRY-RUN" in text and RUN in text
    assert "expected checkpoints: [30, 60]" in text
    assert "rows=190 shards=2" in text
    assert "Fake H200" in text
    assert "DRY RUN: nothing written or launched" in text
    assert server.calls and server.calls[0]["module"] == "mita.remote.training.prepare"
    assert "--write" not in server.calls[0]["args"]
    assert server.launches == []
    assert not (repo / "artifacts" / "runs").exists()
    assert not (repo / "artifacts" / "logs").exists()


def test_run_train_write_prepares_server_and_launches_detached_worker(tmp_path: Path, monkeypatch) -> None:
    repo = make_repo(tmp_path)
    monkeypatch.setattr(prepare, "run_vendor_preflight", ok_preflight_runner)
    monkeypatch.setattr(prepare.disk, "disk_free_bytes", lambda _: 500 * GB)
    monkeypatch.setattr(prepare, "gpu_info", lambda: [])
    server = FakeServer(repo)
    out = io.StringIO()
    code = run_train.cmd_train(
        "train_config_smoke.json", "work-ai", "/deploy/train", write=True,
        runner=server, out=out, repo_root=repo, now=FIXED_NOW,
    )
    assert code == 0, out.getvalue()
    text = out.getvalue()
    experiment = repo / "artifacts" / "runs" / "experiments" / RUN
    assert (experiment / "run.json").is_file()
    assert (repo / "artifacts" / "runs" / "train" / RUN).is_dir()
    assert len(server.launches) == 1
    body = server.launches[0]["body"]
    assert "setsid" in body and "mita.remote.training.trainer" in body and RUN in body
    assert "launched pid:   4242" in text
    log_path = f"/deploy/train/omnivoice/artifacts/logs/{RUN}/train.log"
    assert run_train.monitor_command("work-ai", log_path) == f"ssh work-ai 'tail -f {log_path}'"
    assert f"monitor:        ssh work-ai 'tail -f {log_path}'" in text
    argv = run_train.build_worker_argv(paths.server_layout(), RUN)
    assert argv == [
        "/deploy/train/omnivoice/.venv/bin/python",
        "-m",
        "mita.remote.training.trainer",
        "--repo-root",
        "/deploy/train/omnivoice",
        "--run-id",
        RUN,
    ]


def test_run_train_write_blocks_on_preflight_and_launch_failures(tmp_path: Path, monkeypatch) -> None:
    repo = make_repo(tmp_path)
    monkeypatch.setattr(prepare.disk, "disk_free_bytes", lambda _: 500 * GB)
    monkeypatch.setattr(prepare, "gpu_info", lambda: [])

    def failing_preflight(repo_root, config_path, data_config_path, out_path, log_path):
        out_path.write_text(json.dumps({"ok": False, "checks": [{"id": "bad", "status": "fail"}]}), encoding="utf-8")
        return 1

    monkeypatch.setattr(prepare, "run_vendor_preflight", failing_preflight)
    server = FakeServer(repo)
    out = io.StringIO()
    code = run_train.cmd_train(
        "train_config_smoke.json", "work-ai", "/deploy/train", write=True,
        runner=server, out=out, repo_root=repo, now=FIXED_NOW,
    )
    assert code == 1 and "preflight failed" in out.getvalue()
    assert server.launches == []
    assert not (repo / "artifacts" / "runs" / "train" / RUN).exists()

    repo2 = make_repo(tmp_path / "launch")
    monkeypatch.setattr(prepare, "run_vendor_preflight", ok_preflight_runner)
    server2 = FakeServer(repo2, launch_ok=False)
    out2 = io.StringIO()
    code2 = run_train.cmd_train(
        "train_config_smoke.json", "work-ai", "/deploy/train", write=True,
        runner=server2, out=out2, repo_root=repo2, now=FIXED_NOW,
    )
    assert code2 == 1 and "launch failed" in out2.getvalue()
    assert len(server2.launches) == 1


def test_run_train_rejects_invalid_config_and_run_id_collision(tmp_path: Path, monkeypatch) -> None:
    repo = make_repo(tmp_path)
    bad = repo / "configs" / "bad.json"
    doc = json.loads((repo / "configs" / "train_config_smoke.json").read_text(encoding="utf-8"))
    doc["steps"] = 0
    bad.write_text(json.dumps(doc), encoding="utf-8")
    out = io.StringIO()
    assert run_train.cmd_train("bad.json", write=False, runner=FakeServer(repo), out=out, repo_root=repo) == 1
    assert "contract failed" in out.getvalue()

    monkeypatch.setattr(prepare.disk, "disk_free_bytes", lambda _: 500 * GB)
    existing = repo / "artifacts" / "runs" / "experiments" / RUN
    existing.mkdir(parents=True)
    out2 = io.StringIO()
    code = run_train.cmd_train(
        "train_config_smoke.json", write=False, runner=FakeServer(repo), out=out2, repo_root=repo, now=FIXED_NOW
    )
    assert code == 1 and "already exists" in out2.getvalue()


# ---------------------------------------------------------------------------
# worker


def test_build_train_argv_and_worker_env(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    experiment = repo / "artifacts/runs/experiments" / RUN
    argv = worker.build_train_argv(
        repo,
        config_path=experiment / "config.json",
        data_config_path=experiment / "data_config.json",
        train_dir=repo / "artifacts/runs/train" / RUN,
    )
    assert argv[0] == str(repo / "vendor" / "OmniVoice" / ".venv" / "bin" / "accelerate")
    assert argv[1:7] == ["launch", "--num_processes", "1", "-m", "mita.train.train_entry", "--train_config"]
    assert argv[6:8] == ["--train_config", str(experiment / "config.json")]
    assert argv[8:10] == ["--data_config", str(experiment / "data_config.json")]
    assert argv[10:12] == ["--output_dir", str(repo / "artifacts/runs/train" / RUN)]
    env = worker.worker_env(repo)
    assert str(repo) in env["PYTHONPATH"] and str(repo / "vendor" / "OmniVoice") in env["PYTHONPATH"]


def test_execute_training_success_and_failures(tmp_path: Path) -> None:
    repo, run_id = prepared_repo(tmp_path)
    experiment = repo / "artifacts" / "runs" / "experiments" / run_id
    train_dir = repo / "artifacts" / "runs" / "train" / run_id
    log_path = repo / "artifacts" / "logs" / run_id / "train.log"

    def setup_ok(argv):
        write_log(log_path, list(range(1, 61)))
        for step in (30, 60):
            make_checkpoint(train_dir, step)

    spawner = FakeSpawner(setup=setup_ok)
    result = worker.execute_training(repo, run_id, spawner=spawner, env={"E": "1"}, install_signals=False)
    assert result["status"] == "ok" and result["exit_code"] == 0 and result["error"] is None
    assert [row["step"] for row in result["checkpoints"]] == [30, 60]
    assert result["expected_steps"] == [30, 60]
    assert all(row["complete"] for row in result["checkpoints"])
    assert spawner.calls[0]["argv"] == worker.build_train_argv(
        repo,
        config_path=experiment / "config.json",
        data_config_path=experiment / "data_config.json",
        train_dir=train_dir,
    )

    repo2, run_id2 = prepared_repo(tmp_path / "rc")
    train2 = repo2 / "artifacts" / "runs" / "train" / run_id2
    log2 = repo2 / "artifacts" / "logs" / run_id2 / "train.log"

    def setup_ok2(_argv):
        write_log(log2, list(range(1, 61)))
        for step in (30, 60):
            make_checkpoint(train2, step)

    spawner2 = FakeSpawner(setup=setup_ok2, child_factory=lambda: FakeChild(rc=2))
    failed_rc = worker.execute_training(repo2, run_id2, spawner=spawner2, env={"E": "1"}, install_signals=False)
    assert failed_rc["status"] == "failed" and failed_rc["exit_code"] == 2
    assert "exit code 2" in (failed_rc["error"] or "")

    repo3, run_id3 = prepared_repo(tmp_path / "short_log")
    train3 = repo3 / "artifacts" / "runs" / "train" / run_id3
    log3 = repo3 / "artifacts" / "logs" / run_id3 / "train.log"

    def setup_short(_argv):
        write_log(log3, list(range(1, 31)))
        for step in (30, 60):
            make_checkpoint(train3, step)

    short = worker.execute_training(
        repo3, run_id3, spawner=FakeSpawner(setup=setup_short), env={"E": "1"}, install_signals=False
    )
    assert short["status"] == "failed" and "last step 30 != expected 60" in (short["error"] or "")

    repo4, run_id4 = prepared_repo(tmp_path / "missing_ckpt")
    train4 = repo4 / "artifacts" / "runs" / "train" / run_id4
    log4 = repo4 / "artifacts" / "logs" / run_id4 / "train.log"

    def setup_missing(_argv):
        write_log(log4, list(range(1, 61)))
        make_checkpoint(train4, 30)

    missing = worker.execute_training(
        repo4, run_id4, spawner=FakeSpawner(setup=setup_missing), env={"E": "1"}, install_signals=False
    )
    assert missing["status"] == "failed" and "checkpoint-60 missing" in (missing["error"] or "")


def test_execute_training_preflight_failure_does_not_spawn(tmp_path: Path) -> None:
    repo, run_id = prepared_repo(tmp_path)
    experiment = repo / "artifacts" / "runs" / "experiments" / run_id
    (experiment / "preflight.json").write_text(
        json.dumps({"ok": False, "checks": [{"id": "lora: bad", "status": "fail"}]}), encoding="utf-8"
    )
    spawner = FakeSpawner()
    result = worker.execute_training(repo, run_id, spawner=spawner, env={"E": "1"}, install_signals=False)
    assert result["status"] == "error" and result["exit_code"] is None
    assert "preflight" in (result["error"] or "")
    assert spawner.calls == []

    (experiment / "preflight.json").unlink()
    missing = worker.execute_training(repo, run_id, spawner=spawner, env={"E": "1"}, install_signals=False)
    assert missing["status"] == "error" and "missing" in (missing["error"] or "")


def test_execute_training_disk_guard_stops_child_and_checks_after_new_checkpoint(tmp_path: Path) -> None:
    repo, run_id = prepared_repo(tmp_path)
    spawner = FakeSpawner(child_factory=lambda: FakeChild(rc=None, polls_before_rc=None, stop_on_signal=True))
    result = worker.execute_training(
        repo,
        run_id,
        spawner=spawner,
        env={"E": "1"},
        disk_free=lambda _: 10 * GB,
        clock=Clock().now,
        sleep=Clock().sleep,
        poll_interval=0.01,
        scan_interval=0.0,
        disk_interval=0.0,
        child_stop_grace=0.05,
        install_signals=False,
    )
    assert result["status"] == "error" and result["error"] == "disk_guard"
    assert spawner.child.signals and spawner.child.signals[0] == worker.STOP_SIGNAL

    repo2, run_id2 = prepared_repo(tmp_path / "trigger")
    train2 = repo2 / "artifacts" / "runs" / "train" / run_id2

    def on_poll(child):
        if child.polls >= 2:
            make_checkpoint(train2, 30)

    clock = Clock()
    child = FakeChild(rc=None, polls_before_rc=None, stop_on_signal=True, on_poll=on_poll)
    spawner2 = FakeSpawner(child_factory=lambda: child)

    def free_after_checkpoint(_root):
        return 10 * GB if (train2 / "checkpoint-30").is_dir() else 500 * GB

    result2 = worker.execute_training(
        repo2,
        run_id2,
        spawner=spawner2,
        env={"E": "1"},
        disk_free=free_after_checkpoint,
        clock=clock.now,
        sleep=clock.sleep,
        poll_interval=0.01,
        scan_interval=0.0,
        disk_interval=1000.0,
        child_stop_grace=0.05,
        install_signals=False,
    )
    assert result2["status"] == "error" and result2["error"] == "disk_guard"
    assert (train2 / "checkpoint-30").is_dir()
    assert worker.STOP_SIGNAL in child.signals


def test_disk_guard_escalates_to_sigkill_when_child_ignores_sigterm(tmp_path: Path) -> None:
    repo, run_id = prepared_repo(tmp_path)
    child = FakeChild(rc=None, polls_before_rc=None, stop_on_signal=False)
    clock = Clock()
    result = worker.execute_training(
        repo,
        run_id,
        spawner=FakeSpawner(child_factory=lambda: child),
        env={"E": "1"},
        disk_free=lambda _: 10 * GB,
        clock=clock.now,
        sleep=clock.sleep,
        poll_interval=0.01,
        scan_interval=0.0,
        disk_interval=0.0,
        child_stop_grace=0.05,
        install_signals=False,
    )
    assert result["status"] == "error" and result["error"] == "disk_guard"
    assert child.signals[:2] == [worker.STOP_SIGNAL, worker.KILL_SIGNAL]


def test_disk_helpers_forecast_and_decisions() -> None:
    assert disk.precheck_disk(200 * GB, 12)["ok"] is True
    low = disk.precheck_disk(60 * GB, 12)
    assert low["ok"] is False and low["forecast_bytes"] == 12 * int(3.25 * GB) + disk.EVAL_FORECAST_BYTES
    assert disk.disk_guard_decision(200 * GB, 10 * GB, 2, 12)["ok"] is True
    assert disk.disk_guard_decision(50 * GB, 10 * GB, 2, 12)["ok"] is False


def test_write_train_result_json_contents_and_lock_busy(tmp_path: Path) -> None:
    repo, run_id = prepared_repo(tmp_path)
    experiment = repo / "artifacts" / "runs" / "experiments" / run_id
    result_file = experiment / paths.TRAIN_RESULT_JSON
    evidence = worker.result_doc(
        "ok",
        0,
        "2026-12-29T15:31:00+00:00",
        "2026-12-29T15:40:00+00:00",
        [
            {
                "step": 60,
                "path": "artifacts/runs/train/x/checkpoint-60",
                "files": 3,
                "bytes": 10,
                "complete": True,
                "reason": None,
            }
        ],
        [30, 60],
        None,
        [],
    )
    doc = trainer.write_train_result(result_file, run_id, evidence)
    stored = common.read_json(result_file)
    assert stored == doc
    assert stored["status"] == "ok" and stored["exit_code"] == 0 and stored["error"] is None
    assert stored["started_at"] == "2026-12-29T15:31:00+00:00"
    assert stored["finished_at"] == "2026-12-29T15:40:00+00:00"
    assert stored["checkpoints"][0]["step"] == 60 and stored["expected_steps"] == [30, 60]
    assert stored["run_id"] == run_id and stored["kind"] == "train"

    error_doc = trainer.write_train_result(
        result_file,
        run_id,
        worker.result_doc(
            "error", None, "2026-12-29T15:31:00+00:00", "2026-12-29T15:31:01+00:00", [], [30, 60], "disk_guard"
        ),
    )
    assert error_doc["status"] == "error" and error_doc["exit_code"] is None and error_doc["error"] == "disk_guard"

    with jobs.exclusive_job(repo, run_id, "train"):
        busy = trainer.run_trainer(repo, run_id, env=worker.worker_env(repo))
    assert busy["status"] == "lock_busy"
    assert common.read_json(result_file)["status"] == "error"
    assert common.read_json(jobs.lock_busy_path(result_file))["status"] == "lock_busy"

    ok_doc = trainer.write_train_result(result_file, run_id, evidence)
    assert ok_doc["status"] == "ok"
    with jobs.exclusive_job(repo, run_id, "train"):
        busy_again = trainer.run_trainer(repo, run_id, env=worker.worker_env(repo))
    assert busy_again["status"] == "lock_busy"
    assert common.read_json(result_file)["status"] == "ok"
    assert common.read_json(jobs.lock_busy_path(result_file))["status"] == "lock_busy"


def test_run_trainer_end_to_end_records_worker_error_result(tmp_path: Path) -> None:
    repo, run_id = prepared_repo(tmp_path)
    env = worker.worker_env(repo)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(project_paths.repo_root()), str(repo), str(repo / "vendor" / "OmniVoice"), env.get("PYTHONPATH", "")]
    )
    result = trainer.run_trainer(repo, run_id, env=env)
    experiment = repo / "artifacts" / "runs" / "experiments" / run_id
    stored = common.read_json(experiment / paths.TRAIN_RESULT_JSON)
    assert stored["status"] == "error" and stored["exit_code"] is None
    assert stored["checkpoints"] == [] and stored["expected_steps"] == [30, 60]
    assert "cannot start trainer" in (stored["error"] or "")
    assert not (experiment / trainer.EVIDENCE_NAME).exists()
    assert result["status"] == "error"
    assert checkpoints.expected_checkpoint_steps(60, 30) == [30, 60]

