"""Offline tests for the shared remote foundation modules (no ssh, GPU or network)."""

from __future__ import annotations

import json
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mita.remote import checkpoints, common, jobs, manifests, paths, transport

RUN = "mita_v2_dropout_0-4800-20261229T153012Z"


# ---------------------------------------------------------------------------
# common


def test_common_atomic_json_roundtrip_and_sha256(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "doc.json"
    common.atomic_write_json(target, {"a": 1, "b": "x"})
    common.atomic_write_json(target, {"a": 2})
    assert common.read_json(target) == {"a": 2}
    assert [p.name for p in target.parent.iterdir()] == ["doc.json"]
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"hello")
    assert common.sha256_file(sample) == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    with pytest.raises(common.RemoteError):
        common.read_json(tmp_path / "missing.json")
    assert common.utc_stamp(datetime(2026, 12, 29, 15, 30, 12, tzinfo=UTC)) == "20261229T153012Z"


# ---------------------------------------------------------------------------
# paths


def test_paths_layout_and_root_validation() -> None:
    assert paths.DEFAULT_HOST == "work-ai"
    assert paths.DEFAULT_ROOT == paths.PurePosixPath("/deploy/train")
    layout = paths.server_layout()
    assert layout.project == paths.PurePosixPath("/deploy/train/omnivoice")
    assert layout.runtime == paths.PurePosixPath("/deploy/train/.runtime")
    assert layout.project_python == paths.PurePosixPath("/deploy/train/omnivoice/.venv/bin/python")
    assert layout.vendor_python == paths.PurePosixPath(
        "/deploy/train/omnivoice/vendor/OmniVoice/.venv/bin/python"
    )
    assert layout.eval_v2_python == paths.PurePosixPath(
        "/deploy/train/omnivoice/artifacts/cache/eval_v2/.venv/bin/python"
    )
    assert layout.managed_python == paths.PurePosixPath("/deploy/train/.runtime/python")
    assert layout.hf_home == paths.PurePosixPath("/deploy/train/omnivoice/artifacts/cache/hf")
    assert layout.hf_hub_cache == layout.hf_home / "hub"
    custom = paths.server_layout("/srv/train")
    assert custom.root == paths.PurePosixPath("/srv/train")
    assert custom.project == paths.PurePosixPath("/srv/train/omnivoice")

    assert paths.normalize_root("/srv/train/") == paths.PurePosixPath("/srv/train")
    assert paths.normalize_root("\\srv\\train") == paths.PurePosixPath("/srv/train")
    assert paths.normalize_root("/deploy/train") == paths.PurePosixPath("/deploy/train")
    assert paths.normalize_root("//deploy/train") == paths.PurePosixPath("/deploy/train")
    assert paths.normalize_root("C:/msys64/deploy/train") == paths.PurePosixPath("/deploy/train")
    assert paths.normalize_root("c:\\msys32\\deploy\\train") == paths.PurePosixPath("/deploy/train")
    assert paths.normalize_root("C:/msys/deploy/train") == paths.PurePosixPath("/deploy/train")
    assert paths.normalize_root("C:/Program Files/Git/deploy/train") == paths.PurePosixPath("/deploy/train")
    assert paths.server_layout("C:/msys64/deploy/train").root == paths.PurePosixPath("/deploy/train")
    for bad in (
        "relative/root",
        "/",
        "/deploy/../etc",
        "/deploy/train\n",
        "/deploy/tra in",
        "C:/deploy/train",
        "C:/msys64e/deploy/train",
        "C:/msys64/../etc",
    ):
        with pytest.raises(paths.PathError):
            paths.normalize_root(bad)

    assert paths.classify_external_path(paths.EXTERNAL_UV) == "execute"
    assert paths.classify_external_path(paths.EXTERNAL_HF_CACHE_READONLY) == "read-only"
    assert paths.classify_external_path(paths.FORBIDDEN_EXTERNAL_PYTHON) == "forbidden"
    assert paths.classify_external_path("/deploy/train/x") is None
    assert paths.validate_remote_path(paths.EXTERNAL_UV, allow_external="execute") == paths.PurePosixPath(
        paths.EXTERNAL_UV
    )
    with pytest.raises(paths.PathError):
        paths.validate_remote_path(paths.FORBIDDEN_EXTERNAL_PYTHON, allow_external="execute")


def test_paths_posix_within_and_local_within(tmp_path: Path) -> None:
    root = paths.PurePosixPath("/deploy/train")
    assert paths.posix_within(root, "/deploy/train/omnivoice/../configs/x.json") == paths.PurePosixPath(
        "/deploy/train/configs/x.json"
    )
    assert paths.posix_within(root, "omnivoice/mita") == paths.PurePosixPath("/deploy/train/omnivoice/mita")
    for bad in ("/deploy/train2/x", "/deploy/train/../other", "/etc/passwd", "a;rm -rf /", "a\\b"):
        with pytest.raises(paths.PathError):
            paths.posix_within(root, bad)
    with pytest.raises(paths.PathError):
        paths.posix_within(root, root, allow_equal=False)

    local_root = tmp_path / "local"
    (local_root / "a").mkdir(parents=True)
    assert paths.local_path_within(local_root, "a/b.json") == (local_root / "a" / "b.json").resolve()
    for bad in ("../escape", "/abs", "a/../b", "a\\b", "", "C:/x"):
        with pytest.raises(paths.PathError):
            paths.local_path_within(local_root, bad)


def test_paths_run_ids_and_new_run_id() -> None:
    assert paths.validate_run_id(RUN) == RUN
    for bad in ("", ".", "..", "a/b", "a\\b", "../x", "-leading", "trailing.", "a b", "a\nb", None, 5):
        with pytest.raises(paths.PathError):
            paths.validate_run_id(bad)
    assert paths.validate_run_id("x" * 160) == "x" * 160
    with pytest.raises(paths.PathError):
        paths.validate_run_id("x" * 161)

    now = datetime(2026, 12, 29, 15, 30, 12, tzinfo=UTC)
    run_id = paths.new_run_id("configs/train_config_mita_v2_dropout_0.json", 4800, now=now)
    assert run_id == RUN
    assert paths.new_run_id("smoke.json", 10, now=now) == "smoke-10-20261229T153012Z"
    long_id = paths.new_run_id("x" * 300 + ".json", 4800, now=now)
    assert len(long_id) <= 160
    paths.validate_run_id(long_id)
    with pytest.raises(paths.PathError):
        paths.new_run_id("cfg.json", 0, now=now)
    collision = paths.new_run_id("cfg.json", 4800, now=now)
    with pytest.raises(paths.PathError):
        paths.new_run_id("cfg.json", 4800, now=now, existing=[collision])


def test_paths_run_dirs_and_config_resolution(tmp_path: Path) -> None:
    layout = paths.server_layout()
    assert paths.train_dir(layout, RUN) == layout.project / "artifacts/runs/train" / RUN
    assert paths.eval_dir(layout, RUN) == layout.project / "artifacts/runs/eval" / RUN
    assert paths.experiment_dir(layout, RUN) == layout.project / "artifacts/runs/experiments" / RUN
    assert paths.report_dir(layout, RUN) == paths.experiment_dir(layout, RUN) / "report"
    assert paths.logs_dir(layout, RUN) == layout.project / "artifacts/logs" / RUN
    with pytest.raises(paths.PathError):
        paths.train_dir(layout, "../escape")
    assert paths.validate_config_name("train_config_smoke.json") == "train_config_smoke.json"
    with pytest.raises(paths.PathError):
        paths.validate_config_name("../x.json")

    repo = tmp_path / "repo"
    conf = repo / "configs"
    conf.mkdir(parents=True)
    cfg = conf / "train_config_smoke.json"
    cfg.write_text("{}", encoding="utf-8")
    assert paths.resolve_config_path("train_config_smoke.json", repo=repo).resolve() == cfg.resolve()
    assert paths.resolve_config_path("configs/train_config_smoke.json", repo=repo).resolve() == cfg.resolve()
    assert paths.resolve_config_path(cfg, repo=repo).resolve() == cfg.resolve()
    txt = conf / "notes.txt"
    txt.write_text("x", encoding="utf-8")
    with pytest.raises(paths.PathError):
        paths.resolve_config_path("notes.txt", repo=repo)
    with pytest.raises(paths.PathError):
        paths.resolve_config_path("nope.json", repo=repo)


# ---------------------------------------------------------------------------
# transport


def test_transport_prefers_msys2_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = tmp_path / "msys64" / "usr" / "bin"
    fake_bin.mkdir(parents=True)
    (fake_bin / "ssh.exe").write_bytes(b"")
    (fake_bin / "rsync.exe").write_bytes(b"")
    monkeypatch.setattr(transport, "MSYS2_USR_BIN", fake_bin)
    monkeypatch.setattr(transport.shutil, "which", lambda name: f"/path/{name}")
    ssh_path = transport.resolve_local_ssh()
    rsync_path = transport.resolve_local_rsync()
    assert ssh_path == (fake_bin / "ssh.exe").as_posix()
    assert rsync_path == (fake_bin / "rsync.exe").as_posix()

    (fake_bin / "ssh.exe").unlink()
    assert transport.resolve_local_ssh() == "/path/ssh"
    monkeypatch.setattr(transport.shutil, "which", lambda name: None)
    assert transport.resolve_local_ssh() is None
    assert transport.resolve_local_tool("curl") is None


def test_transport_ssh_and_rsync_builders(tmp_path: Path) -> None:
    expected_ssh = transport.resolve_local_ssh() or "ssh"
    argv = transport.ssh_argv("work-ai", "echo hi")
    assert argv[0] == expected_ssh
    assert argv[1:5] == ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    assert argv[-2:] == ["work-ai", "echo hi"]
    for bad_host in ("-oProxyCommand=x", "bad host", "h;rm -rf /", "", "--"):
        with pytest.raises(ValueError):
            transport.ssh_argv(bad_host, "true")
    with pytest.raises(ValueError):
        transport.ssh_argv("work-ai", "")
    script = "echo 'a'; rm -rf /"
    assert shlex.split(transport.remote_shell(script)) == ["sh", "-c", script]
    assert transport.remote_target("work-ai", "/deploy/train/omnivoice/mita") == (
        "work-ai:/deploy/train/omnivoice/mita"
    )

    local_dir = tmp_path / "download"
    remote_dir = "/deploy/train/omnivoice/artifacts/runs/eval/r"
    download = transport.build_rsync_download_argv("work-ai", remote_dir, local_dir)
    assert download[0] == (transport.resolve_local_rsync() or "rsync")
    assert download[-2] == "work-ai:/deploy/train/omnivoice/artifacts/runs/eval/r/"
    assert "--dry-run" not in download
    assert "--delete" not in download
    assert "-e" in download and download[download.index("-e") + 1] == expected_ssh
    assert "--dry-run" in transport.build_rsync_download_argv(
        "work-ai", "/deploy/train/omnivoice/x", local_dir, dry_run=True
    )
    with pytest.raises(paths.PathError):
        transport.build_rsync_download_argv("work-ai", "/deploy/train/../etc", local_dir)
    with pytest.raises(paths.PathError):
        transport.build_rsync_download_argv("work-ai", "/deploy/train", local_dir)
    with pytest.raises(ValueError):
        transport.rsync_argv("-bad", "work-ai:/deploy/train/x")
    if transport.os.name == "nt":
        assert transport.local_rsync_path("C:\\develop\\repo") == "/c/develop/repo"


def test_transport_isolation_env_and_python_module_helpers() -> None:
    layout = paths.server_layout()
    env = transport.isolation_env(layout)
    assert env["HOME"] == "/deploy/train/.runtime/home"
    assert env["HF_HOME"] == str(layout.hf_home)
    assert env["HF_HUB_CACHE"] == str(layout.hf_hub_cache)
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["HF_DATASETS_OFFLINE"] == "1"
    assert env["PYTHONNOUSERSITE"] == "1"
    online = transport.isolation_env(layout, offline=False)
    assert online["HF_HUB_OFFLINE"] == "0"
    prefix = transport.env_prefix({"B": "x y;rm -rf /", "A": "o'k"})
    assert shlex.split(prefix) == ["env", "A=o'k", "B=x y;rm -rf /"]
    assert transport.env_argv({"B": "x y", "A": "1"}) == ["env", "A=1", "B=x y"]
    assert transport.env_prefix({}) == "env"
    with pytest.raises(ValueError):
        transport.env_prefix({"BAD-KEY": "x"})

    argv = transport.python_module_argv(
        layout, layout.project_python, "mita.remote.run_train", ["--run-id", RUN, "--config", "a b;x"]
    )
    assert argv[0] == "env"
    assert "HF_HUB_OFFLINE=1" in argv
    assert argv[-7:] == [
        str(layout.project_python),
        "-m",
        "mita.remote.run_train",
        "--run-id",
        RUN,
        "--config",
        "a b;x",
    ]
    script = transport.python_module_script(layout, layout.project_python, "mita.remote.run_eval", ["--run-id", RUN])
    assert script.startswith("cd /deploy/train/omnivoice && env ")
    assert "mita.remote.run_eval" in script
    ssh_args = transport.python_module_ssh_argv(
        "work-ai", layout, layout.project_python, "mita.remote.run_eval", ["--run-id", RUN]
    )
    assert ssh_args[-2] == "work-ai"
    assert "cd /deploy/train/omnivoice" in ssh_args[-1]
    with pytest.raises(ValueError):
        transport.python_module_argv(layout, layout.project_python, "bad module")
    with pytest.raises(paths.PathError):
        transport.python_module_argv(layout, "/usr/bin/python3", "mita.mod")


def test_transport_run_uses_runner_and_subprocess() -> None:
    seen: list[tuple[list[str], str | None]] = []

    def fake_runner(argv: list[str], input_text: str | None) -> transport.CommandResult:
        seen.append((argv, input_text))
        return transport.CommandResult(0, "ok", "")

    result = transport.run(["ssh", "host"], input_text="in", runner=fake_runner)
    assert result.ok and result.stdout == "ok"
    assert seen == [(["ssh", "host"], "in")]
    real = transport.run([sys.executable, "-c", "print('hi'); import sys; sys.exit(3)"])
    assert not real.ok and real.returncode == 3
    assert real.stdout.strip() == "hi"
    assert real.argv[0] == sys.executable


# ---------------------------------------------------------------------------
# jobs


def test_jobs_locks_and_paths(tmp_path: Path) -> None:
    lock_file = tmp_path / "locks" / "one.lock"
    assert not jobs.is_locked(lock_file)
    with jobs.try_lock(lock_file):
        assert jobs.is_locked(lock_file)
        with pytest.raises(jobs.LockBusy):
            with jobs.try_lock(lock_file):
                pass
    assert not jobs.is_locked(lock_file)

    repo = tmp_path / "repo"
    assert jobs.gpu_lock_path(repo) == repo / "artifacts" / "runs" / ".gpu.lock"
    assert jobs.job_lock_path(repo, RUN, "train") == (
        repo / "artifacts" / "runs" / "experiments" / RUN / ".train.lock"
    )
    with pytest.raises(jobs.JobError):
        jobs.job_lock_path(repo, RUN, "other")
    with pytest.raises(paths.PathError):
        jobs.job_lock_path(repo, "../bad", "train")

    with jobs.exclusive_job(repo, RUN, "train"):
        assert jobs.is_locked(jobs.gpu_lock_path(repo))
        assert jobs.is_locked(jobs.job_lock_path(repo, RUN, "train"))
        with pytest.raises(jobs.LockBusy):
            with jobs.exclusive_job(repo, "other-run", "eval"):
                pass
    assert not jobs.is_locked(jobs.gpu_lock_path(repo))
    assert not jobs.is_locked(jobs.job_lock_path(repo, RUN, "train"))


def test_jobs_detached_script_and_launch_argv() -> None:
    layout = paths.server_layout()
    log_path = jobs.job_log_path(layout, RUN, "train")
    pid_path = log_path.with_name("train.pid")
    script = jobs.detached_script(
        workdir=layout.project,
        log_path=log_path,
        pid_path=pid_path,
        argv=[layout.project_python.as_posix(), "-m", "mita.remote.run_train", "--run-id", RUN],
        env={"HF_HUB_OFFLINE": "1"},
        root=layout.root,
    )
    assert "set -eu" in script
    assert "cd /deploy/train/omnivoice" in script
    assert "setsid" in script and "nohup" in script and "exec" in script
    assert f">>{log_path.as_posix()} 2>&1 &" in script
    assert "echo $!" in script
    assert "HF_HUB_OFFLINE=1" in script
    with pytest.raises(ValueError):
        jobs.detached_script(
            workdir=layout.project,
            log_path=log_path,
            pid_path=pid_path,
            argv=["python", "-m", "x"],
            root=layout.root,
        )
    argv = jobs.launch_job_ssh_argv(
        "work-ai",
        layout,
        RUN,
        "train",
        [layout.project_python.as_posix(), "-m", "mita.remote.run_train"],
    )
    assert argv[-2] == "work-ai"
    assert argv[-1].startswith("sh -c ")
    assert "setsid" in argv[-1]


def test_jobs_write_result_and_run_worker(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    experiment = repo / "artifacts" / "runs" / "experiments" / RUN
    result_file = jobs.result_path(experiment, "train")
    assert result_file.name == "train.result.json"
    with pytest.raises(jobs.JobError):
        jobs.result_path(experiment, "bad")
    doc = jobs.write_result(result_file, status="ok", exit_code=0, started_at="t0", finished_at="t1")
    assert doc == {
        "status": "ok",
        "exit_code": 0,
        "started_at": "t0",
        "finished_at": "t1",
        "error": None,
    }
    assert common.read_json(result_file) == doc

    ok = jobs.run_worker(
        repo, RUN, "train", result_file, [sys.executable, "-c", "import sys; sys.exit(0)"]
    )
    assert ok["status"] == "ok" and ok["exit_code"] == 0 and ok["error"] is None
    failed = jobs.run_worker(
        repo, RUN, "train", result_file, [sys.executable, "-c", "import sys; sys.exit(2)"]
    )
    assert failed["status"] == "failed" and failed["exit_code"] == 2 and "2" in failed["error"]
    assert common.read_json(result_file)["status"] == "failed"
    jobs.write_result(result_file, status="ok", exit_code=0, started_at="t0", finished_at="t1")
    with jobs.exclusive_job(repo, RUN, "train"):
        busy = jobs.run_worker(
            repo, RUN, "train", result_file, [sys.executable, "-c", "import sys; sys.exit(0)"]
        )
    assert busy["status"] == "lock_busy" and busy["exit_code"] is None
    assert common.read_json(result_file)["status"] == "ok"
    sibling = jobs.lock_busy_path(result_file)
    assert sibling == experiment / "train.lock_busy.json"
    assert common.read_json(sibling)["status"] == "lock_busy"


# ---------------------------------------------------------------------------
# checkpoints


def make_checkpoint(train_dir: Path, step: int, *, complete: bool = True) -> Path:
    ckpt = train_dir / f"checkpoint-{step}"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "adapter_config.json").write_text(json.dumps({"r": 16}), encoding="utf-8")
    if complete:
        (ckpt / "adapter_model.safetensors").write_bytes(f"adapter-{step}".encode())
        (ckpt / "optimizer.bin").write_bytes(b"opt")
    return ckpt


def test_checkpoints_expected_steps_and_problem(tmp_path: Path) -> None:
    assert checkpoints.expected_checkpoint_steps(2400, 480) == [480, 960, 1440, 1920, 2400]
    assert checkpoints.expected_checkpoint_steps(100, 40) == [40, 80, 100]
    assert checkpoints.expected_checkpoint_steps(30, 40) == [30]
    with pytest.raises(checkpoints.CheckpointError):
        checkpoints.expected_checkpoint_steps(0, 40)
    with pytest.raises(checkpoints.CheckpointError):
        checkpoints.expected_checkpoint_steps(10, 0)

    ckpt = make_checkpoint(tmp_path, 50)
    assert checkpoints.checkpoint_problem(ckpt) is None
    assert "missing" in (checkpoints.checkpoint_problem(tmp_path / "absent") or "")
    (ckpt / "adapter_model.safetensors").write_bytes(b"")
    assert checkpoints.checkpoint_problem(ckpt) == "empty adapter_model.safetensors"
    (ckpt / "adapter_model.safetensors").write_bytes(b"data")
    (ckpt / "adapter_config.json").write_text("{bad", encoding="utf-8")
    assert "invalid adapter_config.json" in (checkpoints.checkpoint_problem(ckpt) or "")
    (ckpt / "adapter_config.json").write_text("[]", encoding="utf-8")
    assert checkpoints.checkpoint_problem(ckpt) == "adapter_config.json is not an object"


def test_checkpoints_discover_and_tree_bytes(tmp_path: Path) -> None:
    train_dir = tmp_path / "train"
    make_checkpoint(train_dir, 100)
    make_checkpoint(train_dir, 50)
    incomplete = make_checkpoint(train_dir, 75)
    (incomplete / "adapter_model.safetensors").unlink()
    (train_dir / "checkpoint-0").mkdir()
    (train_dir / "checkpoint-foo").mkdir()
    records = checkpoints.discover_checkpoints(train_dir)
    assert [item["step"] for item in records] == [50, 75, 100]
    assert [item["complete"] for item in records] == [True, False, True]
    assert records[0]["files"] == 3
    assert records[0]["bytes"] == checkpoints.tree_bytes(train_dir / "checkpoint-50")
    summary = checkpoints.checkpoint_summary(records)
    assert summary["count"] == 3 and summary["complete"] == 2
    assert summary["bytes"] == records[0]["bytes"] + records[2]["bytes"]
    assert checkpoints.tree_bytes(tmp_path / "missing") == 0


def test_checkpoints_verify_training_completion(tmp_path: Path) -> None:
    train_dir = tmp_path / "train"
    make_checkpoint(train_dir, 50)
    make_checkpoint(train_dir, 100)
    log = "".join(f"Step {step} | loss: 1.0\n" for step in (25, 50, 75, 100))
    ok = checkpoints.verify_training_completion(
        train_dir, steps=100, save_steps=50, logging_steps=25, log_text=log
    )
    assert ok["ok"] and ok["problems"] == []
    assert ok["expected_steps"] == [50, 100]
    assert ok["log"]["max_step"] == 100

    log_file = tmp_path / "train.log"
    log_file.write_text(log, encoding="utf-8", newline="\n")
    via_file = checkpoints.verify_training_completion(
        train_dir, steps=100, save_steps=50, logging_steps=25, log_path=log_file
    )
    assert via_file["ok"]

    bad_exit = checkpoints.verify_training_completion(
        train_dir, steps=100, save_steps=50, logging_steps=25, log_text=log, exit_code=1
    )
    assert not bad_exit["ok"] and any("exit code 1" in p for p in bad_exit["problems"])

    extra = checkpoints.verify_training_completion(
        train_dir,
        steps=100,
        save_steps=50,
        logging_steps=25,
        log_text=log + "Step 125 | loss: 1.0\n",
    )
    assert any("exceeds configured steps 100" in p for p in extra["problems"])

    short_log = checkpoints.verify_training_completion(
        train_dir, steps=100, save_steps=50, logging_steps=25, log_text="Step 75 | loss: 1.0\n"
    )
    assert any("last step 75 != expected 100" in p for p in short_log["problems"])
    empty_log = checkpoints.verify_training_completion(
        train_dir, steps=100, save_steps=50, logging_steps=25, log_text=""
    )
    assert any("no 'Step <N> |' lines" in p for p in empty_log["problems"])

    (train_dir / "checkpoint-100" / "adapter_model.safetensors").unlink()
    make_checkpoint(train_dir, 150)
    missing = checkpoints.verify_training_completion(
        train_dir, steps=100, save_steps=50, logging_steps=25, log_text=log
    )
    assert any("checkpoint-100 incomplete" in p for p in missing["problems"])
    assert any("unexpected checkpoint steps present: [150]" in p for p in missing["problems"])


# ---------------------------------------------------------------------------
# manifests


def make_export_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    experiment = repo / "artifacts" / "runs" / "experiments" / RUN
    report = experiment / "report"
    report.mkdir(parents=True)
    (report / "report.md").write_text("# report\n", encoding="utf-8")
    (report / "summary.json").write_text("{}\n", encoding="utf-8")
    eval_dir = repo / "artifacts" / "runs" / "eval" / RUN
    eval_dir.mkdir(parents=True)
    (eval_dir / "eval.json").write_text('{"status": "ok"}\n', encoding="utf-8")
    train_dir = repo / "artifacts" / "runs" / "train" / RUN
    make_checkpoint(train_dir, 50)
    make_checkpoint(train_dir, 100)
    return repo, RUN


def test_manifests_build_and_validate(tmp_path: Path) -> None:
    repo, run_id = make_export_repo(tmp_path)
    manifest = manifests.build_manifest(repo, run_id)
    keys = [group["key"] for group in manifest["groups"]]
    assert keys == ["report", "eval", "train-50", "train-100"]
    assert manifest["manifest_sha256"] == manifests.entries_digest(manifest["entries"])
    assert manifest["total_files"] == len(manifest["entries"]) == 9
    assert manifest["total_bytes"] == sum(entry["size"] for entry in manifest["entries"])
    for entry in manifest["entries"]:
        assert set(entry) == {"group", "step", "rel", "size", "sha256"}
        if entry["group"] == "train":
            assert entry["step"] in {50, 100}
        else:
            assert entry["step"] is None
    validated = manifests.validate_manifest(manifest, local_root=repo)
    assert [entry["rel"] for entry in validated] == [entry["rel"] for entry in manifest["entries"]]
    report_entry = next(entry for entry in validated if entry["group"] == "report")
    assert report_entry["prefix"] == manifests.group_prefix(run_id, "report")

    subset = manifests.build_manifest(repo, run_id, include_report=False, include_eval=False, checkpoint_steps=[100])
    assert [group["key"] for group in subset["groups"]] == ["train-100"]
    with pytest.raises(manifests.ManifestError):
        manifests.build_manifest(repo, run_id, checkpoint_steps=[999])
    with pytest.raises(manifests.ManifestError):
        manifests.build_manifest(repo, run_id, include_report=False, include_eval=False, checkpoint_steps=[])

    (repo / "artifacts" / "runs" / "train" / run_id / "checkpoint-100" / "adapter_model.safetensors").unlink()
    with pytest.raises(manifests.ManifestError):
        manifests.build_manifest(repo, run_id, checkpoint_steps=[100])


def test_manifests_reject_tampering_and_escapes(tmp_path: Path) -> None:
    repo, run_id = make_export_repo(tmp_path)
    manifest = manifests.build_manifest(repo, run_id)

    tampered = json.loads(json.dumps(manifest))
    tampered["entries"][0]["size"] += 1
    with pytest.raises(manifests.ManifestError):
        manifests.validate_manifest(tampered, local_root=repo)

    escape = json.loads(json.dumps(manifest))
    escape["entries"][0]["rel"] = f"artifacts/runs/experiments/{run_id}/report/../../../../evil.txt"
    escape["manifest_sha256"] = manifests.entries_digest(escape["entries"])
    with pytest.raises(manifests.ManifestError):
        manifests.validate_manifest(escape, local_root=repo)

    report_index = next(index for index, entry in enumerate(manifest["entries"]) if entry["group"] == "report")
    outside_prefix = json.loads(json.dumps(manifest))
    outside_prefix["entries"][report_index]["rel"] = f"artifacts/runs/eval/{run_id}/report.md"
    outside_prefix["manifest_sha256"] = manifests.entries_digest(outside_prefix["entries"])
    with pytest.raises(manifests.ManifestError):
        manifests.validate_manifest(outside_prefix, local_root=repo)

    bad_step = json.loads(json.dumps(manifest))
    bad_step["entries"][0]["step"] = 5
    bad_step["manifest_sha256"] = manifests.entries_digest(bad_step["entries"])
    with pytest.raises(manifests.ManifestError):
        manifests.validate_manifest(bad_step, local_root=repo)

    bad_schema = dict(manifest, schema_version=99)
    with pytest.raises(manifests.ManifestError):
        manifests.validate_manifest(bad_schema)
    with pytest.raises(manifests.ManifestError):
        manifests.local_entry_status({"rel": "../evil", "size": 1, "sha256": "0" * 64}, repo)


def test_manifests_local_entry_status(tmp_path: Path) -> None:
    repo, run_id = make_export_repo(tmp_path)
    manifest = manifests.build_manifest(repo, run_id)
    entries = manifests.validate_manifest(manifest, local_root=repo)
    report_entry = next(entry for entry in entries if entry["rel"].endswith("report.md"))
    target = repo / report_entry["rel"]
    assert manifests.local_entry_status(report_entry, repo) == "ok"
    assert manifests.local_entry_status(report_entry, repo, verify=False) == "ok"

    target.write_text("# changed\n", encoding="utf-8")
    assert manifests.local_entry_status(report_entry, repo) == "size_mismatch"
    target.write_text("# report\n", encoding="utf-8")
    assert manifests.local_entry_status(report_entry, repo) == "ok"
    original = target.read_bytes()
    target.write_bytes(b"X" + original[1:])
    assert manifests.local_entry_status(report_entry, repo) == "sha_mismatch"
    assert manifests.local_entry_status(report_entry, repo, verify=False) == "ok"
    target.unlink()
    assert manifests.local_entry_status(report_entry, repo) == "missing"
    target.mkdir()
    assert manifests.local_entry_status(report_entry, repo) == "not_file"
    target.rmdir()


def test_manifests_receipts_and_export_status(tmp_path: Path) -> None:
    repo, run_id = make_export_repo(tmp_path)
    assert manifests.export_receipts_path(repo, run_id) == (
        repo / "artifacts" / "runs" / "experiments" / run_id / "exports.json"
    )
    assert manifests.export_status(repo, run_id, "report")["exported"] is False

    manifest = manifests.build_manifest(repo, run_id, checkpoint_steps=[50])
    doc = manifests.record_export(
        repo, run_id, ["report", "eval", "train-50"],
        manifest_sha256=manifest["manifest_sha256"], bindings=manifests.manifest_bindings(manifest),
    )
    assert set(doc["groups"]) == {"report", "eval", "train-50"}
    assert manifests.export_receipts_path(repo, run_id).is_file()
    for key in ("report", "eval", "train-50"):
        status = manifests.export_status(repo, run_id, key)
        assert status["exported"] is True
        assert status["matches"] is True, status
        assert status["reason"] is None
    assert manifests.export_status(repo, run_id, "train-100")["exported"] is False

    report_file = repo / "artifacts" / "runs" / "experiments" / run_id / "report" / "report.md"
    report_file.write_text("# changed\n", encoding="utf-8")
    changed = manifests.export_status(repo, run_id, "report")
    assert changed["exported"] is True and changed["matches"] is False
    assert "changed since export" in (changed["reason"] or "")
    assert manifests.export_status(repo, run_id, "train-50")["matches"] is True

    eval_dir = repo / "artifacts" / "runs" / "eval" / run_id
    (eval_dir / "extra.txt").write_text("new\n", encoding="utf-8")
    assert manifests.export_status(repo, run_id, "eval")["matches"] is False

    receipts_path = manifests.export_receipts_path(repo, run_id)
    stored = common.read_json(receipts_path)
    stored["groups"]["train-50"]["digest"] = "0" * 64
    common.atomic_write_json(receipts_path, stored)
    digest_only = manifests.export_status(repo, run_id, "train-50")
    assert digest_only["matches"] is False
    assert "digest mismatch" in (digest_only["reason"] or "")

    train_ckpt = repo / "artifacts" / "runs" / "train" / run_id / "checkpoint-50"
    for path in sorted(train_ckpt.rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    train_ckpt.rmdir()
    missing = manifests.export_status(repo, run_id, "train-50")
    assert missing["exported"] is True and missing["matches"] is False
    assert missing["reason"] == "missing on server"

    bad_binding = {"digest": "0" * 64, "fingerprint": "0" * 64}
    with pytest.raises(manifests.ManifestError):
        manifests.record_export(
            repo, run_id, ["bogus"], manifest_sha256="0" * 64, bindings={"bogus": bad_binding}
        )
    with pytest.raises(manifests.ManifestError):
        manifests.record_export(
            repo, run_id, ["train-999"], manifest_sha256="0" * 64, bindings={"train-999": bad_binding}
        )
    with pytest.raises(manifests.ManifestError):
        manifests.record_export(repo, run_id, [], manifest_sha256="0" * 64, bindings={})


def test_manifests_group_key_roundtrip() -> None:
    assert manifests.group_key("report") == "report"
    assert manifests.group_key("eval") == "eval"
    assert manifests.group_key("train", 4800) == "train-4800"
    assert manifests.parse_group_key("report") == ("report", None)
    assert manifests.parse_group_key("train-4800") == ("train", 4800)
    for bad in ("train-0", "train-x", "other", ""):
        with pytest.raises(manifests.ManifestError):
            manifests.parse_group_key(bad)
