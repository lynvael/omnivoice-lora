"""Offline tests for run_pull, run_clean and their server-side CLIs (no ssh/server)."""

from __future__ import annotations

import hashlib
import io
import json
import shlex
import shutil
from pathlib import Path

import pytest

from mita.remote import (
    clean_server,
    common,
    jobs,
    manifests,
    paths,
    pull_server,
    pull_sync,
    run_clean,
    run_pull,
    transport,
)

RUN = "mita_v2_dropout_0-2400-20261229T153012Z"
HOST = "work-ai"
ROOT = "/deploy/train"


def make_checkpoint(train_dir: Path, step: int, *, complete: bool = True) -> Path:
    ckpt = train_dir / f"checkpoint-{step}"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "adapter_config.json").write_text(json.dumps({"r": 16}), encoding="utf-8")
    if complete:
        (ckpt / "adapter_model.safetensors").write_bytes(f"adapter-{step}-payload".encode())
        (ckpt / "optimizer.bin").write_bytes(b"opt")
        (ckpt / "tokenizer.json").write_text("{}", encoding="utf-8")
    return ckpt


def make_server_repo(
    tmp_path: Path,
    *,
    run_id: str = RUN,
    checkpoints: tuple[int, ...] = (200, 400),
    incomplete: tuple[int, ...] = (),
    expected_steps: list[int] | None = None,
    with_report: bool = True,
    with_eval: bool = True,
    name: str = "server_omnivoice",
) -> Path:
    repo = tmp_path / name
    train_dir = repo / "artifacts" / "runs" / "train" / run_id
    for step in checkpoints:
        make_checkpoint(train_dir, step)
    for step in incomplete:
        make_checkpoint(train_dir, step, complete=False)
    if with_eval:
        eval_dir = repo / "artifacts" / "runs" / "eval" / run_id
        audio = eval_dir / "run_eval" / "audio" / f"{run_id}-s200"
        audio.mkdir(parents=True)
        (audio / "p01.wav").write_bytes(b"wav-bytes")
        for step in checkpoints:
            measure = eval_dir / "measure" / f"s{step}"
            measure.mkdir(parents=True, exist_ok=True)
            (measure / "run.json").write_text(json.dumps({"step": step}), encoding="utf-8")
    if with_report:
        report = repo / "artifacts" / "runs" / "experiments" / run_id / "report"
        report.mkdir(parents=True)
        (report / "report.md").write_text(f"# report {run_id}\n", encoding="utf-8")
        (report / "summary.json").write_text('{"overall_status": "ok"}\n', encoding="utf-8")
        (report / "checkpoints.csv").write_text("step\n200\n400\n", encoding="utf-8")
    experiment = repo / "artifacts" / "runs" / "experiments" / run_id
    experiment.mkdir(parents=True, exist_ok=True)
    expected = list(expected_steps) if expected_steps is not None else list(checkpoints) + list(incomplete)
    (experiment / "run.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": run_id,
                "steps": 2400,
                "save_steps": 200,
                "eval_steps": 100,
                "logging_steps": 10,
                "expected_checkpoints": expected,
                "data": {"rows": 1, "shards": 1},
            }
        ),
        encoding="utf-8",
    )
    (experiment / "config.json").write_text('{"steps": 2400}\n', encoding="utf-8")
    logs = repo / "artifacts" / "logs" / run_id
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "train.log").write_text("Step 2400 | loss: 1\n", encoding="utf-8")
    return repo


def snapshot(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            result[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


class FakeServer:
    MODULES = {
        "mita.remote.pull_server": pull_server,
        "mita.remote.clean_server": clean_server,
    }

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self.calls: list[dict] = []

    def __call__(self, argv, stdin_text):
        body = shlex.split(argv[-1])[-1]
        tokens = shlex.split(body)
        index = tokens.index("-m")
        module_name = tokens[index + 1]
        args = tokens[index + 2:]
        args = [
            str(self.repo) if pos > 0 and args[pos - 1] == "--repo-root" else value
            for pos, value in enumerate(args)
        ]
        self.calls.append({"module": module_name, "args": args, "argv": list(argv)})
        code, payload = self.MODULES[module_name].run_cli(args)
        return transport.CommandResult(
            returncode=code, stdout=json.dumps(payload), stderr="", argv=tuple(argv)
        )


def make_downloader(server_repo: Path, log: list[str] | None = None, *, corrupt: bool = False):
    def download(prefix: str, dest: Path) -> None:
        if log is not None:
            log.append(prefix)
        src = server_repo / Path(*prefix.split("/"))
        shutil.copytree(src, dest, dirs_exist_ok=True)
        if corrupt:
            for path in sorted(dest.rglob("*")):
                if path.is_file():
                    path.write_bytes(b"corrupted")
                    break

    return download


def record_groups(
    repo: Path,
    keys: tuple[str, ...] = ("report", "eval", "train-200", "train-400"),
    run_id: str = RUN,
):
    steps = [int(key.split("-", 1)[1]) for key in keys if key.startswith("train-")]
    manifest = manifests.build_manifest(
        repo, run_id, include_report="report" in keys, include_eval="eval" in keys, checkpoint_steps=steps
    )
    return manifests.record_export(
        repo, run_id, list(keys),
        manifest_sha256=manifest["manifest_sha256"], bindings=manifests.manifest_bindings(manifest),
    )


def record_all(repo: Path, run_id: str = RUN, keys: tuple[str, ...] = ("report", "eval", "train-200", "train-400")):
    return record_groups(repo, keys, run_id)


# ---------------------------------------------------------------------------
# pull: selection, parsing, dry-run plan


def test_pull_selection_flags_and_step_parsing(tmp_path: Path) -> None:
    assert run_pull.select_groups(False, False, False) == "report"
    assert run_pull.select_groups(True, False, False) == "report"
    assert run_pull.select_groups(False, True, False) == "checkpoints"
    assert run_pull.select_groups(False, False, True) == "both"
    with pytest.raises(ValueError):
        run_pull.select_groups(True, True, False)
    assert run_pull.parse_steps_arg("400, 200,200") == [200, 400]
    assert run_pull.parse_steps_arg(None) is None
    assert run_pull.normalize_steps([400, 200]) == [200, 400]
    for bad in ("", "0", "abc", "-5", "200,,x"):
        with pytest.raises(ValueError):
            run_pull.parse_steps_arg(bad)
    with pytest.raises(ValueError):
        run_pull.normalize_steps([])

    repo = make_server_repo(tmp_path)
    server = FakeServer(repo)
    local = tmp_path / "local"
    out = io.StringIO()
    code = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="report", steps="200", write=False,
        runner=server, local_root=local, out=out,
    )
    assert code == 1 and "cannot be combined" in out.getvalue()
    assert server.calls == [] and not local.exists()


def test_pull_dry_run_report_checkpoints_and_both(tmp_path: Path) -> None:
    repo = make_server_repo(tmp_path)
    server = FakeServer(repo)
    local = tmp_path / "local"
    before = snapshot(repo)

    out = io.StringIO()
    code = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="report", write=False, runner=server, local_root=local, out=out
    )
    assert code == 0, out.getvalue()
    assert "DRY-RUN" in out.getvalue() and "DRY RUN: nothing downloaded" in out.getvalue()
    args = server.calls[-1]["args"]
    assert "--include-report" in args and "--include-eval" in args and "--include-checkpoints" not in args
    assert "report" in out.getvalue() and "eval" in out.getvalue()
    assert "train-200" not in out.getvalue()
    assert not local.exists() and snapshot(repo) == before

    out = io.StringIO()
    code = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="checkpoints", steps="200", write=False,
        runner=server, local_root=local, out=out,
    )
    assert code == 0, out.getvalue()
    args = server.calls[-1]["args"]
    assert "--include-checkpoints" in args and "--include-report" not in args and "--include-eval" not in args
    assert "--steps" in args and args[args.index("--steps") + 1] == "200"
    assert "train-200" in out.getvalue() and "train-400" not in out.getvalue()
    assert "checkpoints complete=[200, 400]" in out.getvalue()

    out = io.StringIO()
    code = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="both", write=False, runner=server, local_root=local, out=out
    )
    assert code == 0, out.getvalue()
    args = server.calls[-1]["args"]
    assert "--include-report" in args and "--include-eval" in args and "--include-checkpoints" in args
    assert "report" in out.getvalue() and "eval" in out.getvalue() and "train-200" in out.getvalue()

    out = io.StringIO()
    code = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="checkpoints", steps="999", write=False,
        runner=server, local_root=local, out=out,
    )
    assert code == 1 and "not found" in out.getvalue()


def test_pull_checkpoint_diagnostics_print_incomplete_and_missing_expected(tmp_path: Path) -> None:
    repo = make_server_repo(tmp_path, checkpoints=(200,), incomplete=(400,), expected_steps=[200, 400, 600])
    server = FakeServer(repo)
    out = io.StringIO()
    code = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="checkpoints", write=False,
        runner=server, local_root=tmp_path / "local", out=out,
    )
    assert code == 0, out.getvalue()
    text = out.getvalue()
    assert "complete=[200] expected=[200, 400, 600]" in text
    assert "[incomplete] checkpoint-400: missing adapter_model.safetensors" in text
    assert "[missing] expected checkpoint-600 is not present on server" in text
    assert "train-400" not in text.split("checkpoints complete=")[0]

    out2 = io.StringIO()
    code2 = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="checkpoints", steps="400", write=False,
        runner=server, local_root=tmp_path / "local", out=out2,
    )
    assert code2 == 1 and "incomplete" in out2.getvalue()


# ---------------------------------------------------------------------------
# pull: plan statuses, staging, verification, receipts


def test_pull_write_report_skips_identical_blocks_mismatch_and_force(tmp_path: Path) -> None:
    repo = make_server_repo(tmp_path)
    server = FakeServer(repo)
    local = tmp_path / "local"
    downloads: list[str] = []
    downloader = make_downloader(repo, downloads)

    code = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="report", write=True, runner=server,
        downloader=downloader, local_root=local, out=io.StringIO(),
    )
    assert code == 0
    assert downloads == [
        f"artifacts/runs/experiments/{RUN}/report",
        f"artifacts/runs/eval/{RUN}",
    ]
    report_local = local / "artifacts" / "runs" / "experiments" / RUN / "report" / "report.md"
    assert report_local.read_text(encoding="utf-8") == f"# report {RUN}\n"
    assert (local / "artifacts" / "runs" / "eval" / RUN / "run_eval" / "audio" / f"{RUN}-s200" / "p01.wav").is_file()
    assert not (local / "artifacts" / "runs" / "train").exists()
    for key in ("report", "eval"):
        status = manifests.export_status(repo, RUN, key)
        assert status["exported"] is True and status["matches"] is True, status
    assert manifests.export_status(repo, RUN, "train-200")["exported"] is False
    assert not (local / "artifacts" / "scratch" / "remote_pull").exists()

    count = len(downloads)
    code = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="report", write=True, runner=server,
        downloader=downloader, local_root=local, out=io.StringIO(),
    )
    assert code == 0 and len(downloads) == count

    report_local.write_bytes(b"X" * report_local.stat().st_size)
    blocked_snapshot = snapshot(repo)
    out = io.StringIO()
    code = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="report", write=False, runner=server,
        downloader=downloader, local_root=local, out=out,
    )
    assert code == 1 and "BLOCKED" in out.getvalue() and "--force" in out.getvalue()
    assert len(downloads) == count and snapshot(repo) == blocked_snapshot
    out = io.StringIO()
    code = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="report", write=True, runner=server,
        downloader=downloader, local_root=local, out=out,
    )
    assert code == 1 and len(downloads) == count

    out = io.StringIO()
    code = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="report", write=True, force=True, runner=server,
        downloader=downloader, local_root=local, out=out,
    )
    assert code == 0, out.getvalue()
    assert downloads[count:] == [f"artifacts/runs/experiments/{RUN}/report"]
    assert report_local.read_text(encoding="utf-8") == f"# report {RUN}\n"
    assert manifests.export_status(repo, RUN, "eval")["matches"] is True


def test_pull_staged_verification_failure_cleans_up_and_does_not_mark_export(tmp_path: Path) -> None:
    repo = make_server_repo(tmp_path)
    server = FakeServer(repo)
    local = tmp_path / "local"
    downloader = make_downloader(repo, corrupt=True)
    out = io.StringIO()
    code = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="checkpoints", steps="200", write=True,
        runner=server, downloader=downloader, local_root=local, out=out,
    )
    assert code == 1
    text = out.getvalue()
    assert "staged verification failed" in text and "export was not marked" in text
    assert not (local / "artifacts" / "runs" / "train" / RUN).exists()
    assert not (local / "artifacts" / "scratch" / "remote_pull").exists()
    assert not manifests.export_receipts_path(repo, RUN).exists()
    assert [call["module"] for call in server.calls] == ["mita.remote.pull_server"]
    assert "--action" in server.calls[0]["args"] and "manifest" in server.calls[0]["args"]


def test_pull_checkpoints_steps_restricted_and_local_layout(tmp_path: Path) -> None:
    repo = make_server_repo(tmp_path)
    server = FakeServer(repo)
    local = tmp_path / "local"
    downloads: list[str] = []
    downloader = make_downloader(repo, downloads)
    out = io.StringIO()
    code = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="checkpoints", steps=[200], write=True,
        runner=server, downloader=downloader, local_root=local, out=out,
    )
    assert code == 0, out.getvalue()
    ckpt = local / "artifacts" / "runs" / "train" / RUN / "checkpoint-200"
    assert (ckpt / "adapter_model.safetensors").read_bytes() == b"adapter-200-payload"
    assert (ckpt / "optimizer.bin").is_file()
    assert not (local / "artifacts" / "runs" / "train" / RUN / "checkpoint-400").exists()
    assert manifests.export_status(repo, RUN, "train-200")["matches"] is True
    assert manifests.export_status(repo, RUN, "train-400")["exported"] is False
    recorded = common.read_json(manifests.export_receipts_path(repo, RUN))
    assert set(recorded["groups"]) == {"train-200"}

    downloads.clear()
    out2 = io.StringIO()
    code2 = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="both", write=True, runner=server,
        downloader=downloader, local_root=local, out=out2,
    )
    assert code2 == 0, out2.getvalue()
    assert downloads == [
        f"artifacts/runs/experiments/{RUN}/report",
        f"artifacts/runs/eval/{RUN}",
        f"artifacts/runs/train/{RUN}/checkpoint-400",
    ]
    assert (local / "artifacts" / "runs" / "eval" / RUN / "measure" / "s200" / "run.json").is_file()
    assert (local / "artifacts" / "runs" / "experiments" / RUN / "report" / "report.md").is_file()
    recorded2 = common.read_json(manifests.export_receipts_path(repo, RUN))
    assert set(recorded2["groups"]) == {"report", "eval", "train-200", "train-400"}
    for key in ("report", "eval", "train-200", "train-400"):
        assert manifests.export_status(repo, RUN, key)["matches"] is True


def test_pull_record_failure_returns_one_after_local_verification(tmp_path: Path) -> None:
    repo = make_server_repo(tmp_path)
    server = FakeServer(repo)
    local = tmp_path / "local"
    real_call = server.__call__

    def failing_record(argv, stdin_text):
        if "record-export" in argv[-1]:
            return transport.CommandResult(
                returncode=1, stdout='{"ok": false, "error": "boom"}', stderr="", argv=tuple(argv)
            )
        return real_call(argv, stdin_text)

    out = io.StringIO()
    code = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="report", write=True, runner=failing_record,
        downloader=make_downloader(repo), local_root=local, out=out,
    )
    assert code == 1 and "export confirmation failed" in out.getvalue()
    assert (local / "artifacts" / "runs" / "experiments" / RUN / "report" / "report.md").is_file()
    assert not manifests.export_receipts_path(repo, RUN).exists()


def test_pull_records_receipts_bound_to_manifest_digests(tmp_path: Path) -> None:
    repo = make_server_repo(tmp_path)
    manifest = manifests.build_manifest(repo, RUN, include_report=True, include_eval=True, checkpoint_steps=[])
    server = FakeServer(repo)
    local = tmp_path / "local"
    code = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="report", write=True, runner=server,
        downloader=make_downloader(repo), local_root=local, out=io.StringIO(),
    )
    assert code == 0
    doc = common.read_json(manifests.export_receipts_path(repo, RUN))
    groups = {group["key"]: group for group in manifest["groups"]}
    assert set(doc["groups"]) == {"report", "eval"}
    for key in ("report", "eval"):
        receipt = doc["groups"][key]
        assert receipt["digest"] == groups[key]["digest"]
        assert receipt["fingerprint"] == groups[key]["fingerprint"]
    record_call = next(call for call in server.calls if "record-export" in call["args"])
    args = record_call["args"]
    assert args[args.index("--manifest-sha256") + 1] == manifest["manifest_sha256"]
    for key in ("report", "eval"):
        binding = f"{key}:{groups[key]['digest']}:{groups[key]['fingerprint']}"
        assert binding in args


def test_pull_record_refuses_when_server_changes_after_manifest(tmp_path: Path) -> None:
    repo = make_server_repo(tmp_path)
    record_groups(repo, ("train-200",))
    receipts_path = manifests.export_receipts_path(repo, RUN)
    receipts_before = receipts_path.read_text(encoding="utf-8")
    server = FakeServer(repo)
    real_call = server.__call__
    mutated = False

    def runner(argv, stdin_text):
        nonlocal mutated
        if not mutated and "record-export" in argv[-1]:
            mutated = True
            late = repo / "artifacts" / "runs" / "experiments" / RUN / "report" / "late.txt"
            late.write_text("late\n", encoding="utf-8")
        return real_call(argv, stdin_text)

    out = io.StringIO()
    code = run_pull.cmd_pull(
        RUN, HOST, ROOT, selection="report", write=True, runner=runner,
        downloader=make_downloader(repo), local_root=tmp_path / "local", out=out,
    )
    assert code == 1
    assert "export confirmation failed" in out.getvalue() and "re-run pull" in out.getvalue()
    assert receipts_path.read_text(encoding="utf-8") == receipts_before
    assert set(common.read_json(receipts_path)["groups"]) == {"train-200"}


def test_pull_blocks_local_directory_conflict_even_with_force(tmp_path: Path) -> None:
    repo = make_server_repo(tmp_path)
    server = FakeServer(repo)
    local = tmp_path / "local"
    blocker = local / "artifacts" / "runs" / "experiments" / RUN / "report" / "report.md"
    blocker.mkdir(parents=True)
    (blocker / "keep.txt").write_text("keep", encoding="utf-8")
    downloads: list[str] = []
    for write, force in ((False, False), (True, False), (True, True)):
        out = io.StringIO()
        code = run_pull.cmd_pull(
            RUN, HOST, ROOT, selection="report", write=write, force=force,
            runner=server, downloader=make_downloader(repo, downloads), local_root=local, out=out,
        )
        assert code == 1
        assert "not a regular file" in out.getvalue()
        assert downloads == []
        assert not manifests.export_receipts_path(repo, RUN).exists()
    assert (blocker / "keep.txt").is_file()

    manifest = manifests.build_manifest(repo, RUN, include_report=True, include_eval=False)
    local2 = tmp_path / "local2"
    plan = pull_sync.plan_pull(manifest, local2)
    assert plan["allowed"]
    target = local2 / "artifacts" / "runs" / "experiments" / RUN / "report" / "report.md"
    target.mkdir(parents=True)
    out = io.StringIO()
    code = pull_sync.execute_pull(
        plan, HOST, ROOT, local_root=local2, downloader=make_downloader(repo),
        runner=server, out=out,
    )
    assert code == 1 and "not a regular file" in out.getvalue()
    assert not manifests.export_receipts_path(repo, RUN).exists()
    assert target.is_dir() and not any(target.iterdir())

    staged = tmp_path / "staged.txt"
    staged.write_text("staged", encoding="utf-8")
    with pytest.raises(common.RemoteError, match="non-regular"):
        pull_sync._move_into_place(staged, blocker)
    assert (blocker / "keep.txt").is_file() and staged.is_file()


def test_clean_timeouts_cover_large_checkpoint_hashing() -> None:
    assert run_clean.TIMEOUT_PLAN >= 3600.0
    assert run_clean.TIMEOUT_CLEAN >= 3600.0


def test_pull_refuses_active_run_locks(tmp_path: Path) -> None:
    for kind in ("train", "eval"):
        repo = make_server_repo(tmp_path, name=f"server_{kind}")
        server = FakeServer(repo)
        local = tmp_path / f"local_{kind}"
        with jobs.job_lock(repo, RUN, kind):
            out = io.StringIO()
            code = run_pull.cmd_pull(
                RUN, HOST, ROOT, selection="report", write=False,
                runner=server, local_root=local, out=out,
            )
        assert code == 1 and "active" in out.getvalue()
        assert not local.exists()
    repo = make_server_repo(tmp_path, name="server_record_active")
    binding = {"digest": "0" * 64, "fingerprint": "0" * 64}
    with jobs.job_lock(repo, RUN, "eval"):
        with pytest.raises(pull_server.RunActiveError):
            pull_server.record_server_export(
                repo, RUN, ["report"], manifest_sha256="0" * 64, bindings={"report": binding}
            )


def test_pull_default_downloader_uses_rsync_download_argv(tmp_path: Path) -> None:
    captured: list[list[str]] = []

    def fake_rsync(argv, stdin_text):
        captured.append(list(argv))
        return transport.CommandResult(returncode=0, stdout="", stderr="", argv=tuple(argv))

    download = pull_sync._make_downloader(HOST, ROOT, rsync_runner=fake_rsync)
    dest = tmp_path / "stage"
    download(f"artifacts/runs/experiments/{RUN}/report", dest)
    argv = captured[0]
    assert argv[-2] == f"{HOST}:/deploy/train/omnivoice/artifacts/runs/experiments/{RUN}/report/"
    assert "--dry-run" not in argv and "--delete" not in argv
    assert transport.local_rsync_path(dest) == argv[-1]

    def failing_rsync(argv, stdin_text):
        return transport.CommandResult(returncode=12, stdout="", stderr="rsync boom", argv=tuple(argv))

    with pytest.raises(common.RemoteError, match="rsync failed"):
        pull_sync._make_downloader(HOST, ROOT, rsync_runner=failing_rsync)(
            f"artifacts/runs/experiments/{RUN}/report", dest
        )


# ---------------------------------------------------------------------------
# clean: policy, deletion, protections


def test_clean_default_discard_semantics_and_idempotent_repeat(tmp_path: Path) -> None:
    repo = make_server_repo(tmp_path)
    server = FakeServer(repo)
    before = snapshot(repo)
    out = io.StringIO()
    code = run_clean.cmd_clean(RUN, HOST, ROOT, write=False, runner=server, out=out)
    assert code == 1
    text = out.getvalue()
    assert "checkpoint-200 is not exported" in text and "--discard-unexported" in text
    assert "BLOCKED" in text
    assert snapshot(repo) == before

    out = io.StringIO()
    code = run_clean.cmd_clean(
        RUN, HOST, ROOT, write=False, discard_unexported=True, runner=server, out=out
    )
    assert code == 0, out.getvalue()
    text = out.getvalue()
    assert "discard unexported checkpoints: [200, 400]" in text
    assert f"delete: artifacts/runs/train/{RUN}" in text
    assert f"artifacts/runs/eval/{RUN}" in text and "eval: exists=True" in text
    assert "report: exists=True" in text
    assert "DRY RUN: nothing deleted" in text
    assert snapshot(repo) == before
    assert "freed:" in text

    out = io.StringIO()
    code = run_clean.cmd_clean(RUN, HOST, ROOT, write=True, discard_unexported=True, runner=server, out=out)
    assert code == 0, out.getvalue()
    assert repo.joinpath("artifacts", "runs", "train", RUN).exists() is False
    assert (repo / "artifacts" / "runs" / "eval" / RUN).is_dir()
    assert (repo / "artifacts" / "runs" / "experiments" / RUN / "report" / "report.md").is_file()
    assert (repo / "artifacts" / "runs" / "experiments" / RUN / "run.json").is_file()
    assert (repo / "artifacts" / "runs" / "experiments" / RUN / "config.json").is_file()
    assert (repo / "artifacts" / "logs" / RUN / "train.log").is_file()
    assert "freed " in out.getvalue() and "removed:" in out.getvalue()

    out = io.StringIO()
    code = run_clean.cmd_clean(RUN, HOST, ROOT, write=True, discard_unexported=True, runner=server, out=out)
    assert code == 0 and "already clean; no changes" in out.getvalue()
    assert (repo / "artifacts" / "runs" / "eval" / RUN).is_dir()


def test_clean_exports_allow_all_checkpoints_and_discard_only_missing_receipts(tmp_path: Path) -> None:
    repo = make_server_repo(tmp_path)
    record_groups(repo, ("train-200",))
    server = FakeServer(repo)
    out = io.StringIO()
    code = run_clean.cmd_clean(RUN, HOST, ROOT, write=False, discard_unexported=True, runner=server, out=out)
    assert code == 0, out.getvalue()
    assert "discard unexported checkpoints: [400]" in out.getvalue()
    assert "exported checkpoints: [200]" in out.getvalue()
    out = io.StringIO()
    code = run_clean.cmd_clean(RUN, HOST, ROOT, write=False, runner=server, out=out)
    assert code == 1 and "checkpoint-400 is not exported" in out.getvalue()
    assert "checkpoint-200 is not exported" not in out.getvalue()

    record_groups(repo, ("train-400",))
    out = io.StringIO()
    code = run_clean.cmd_clean(RUN, HOST, ROOT, write=True, runner=server, out=out)
    assert code == 0, out.getvalue()
    assert not repo.joinpath("artifacts", "runs", "train", RUN).exists()
    assert (repo / "artifacts" / "runs" / "eval" / RUN).is_dir()
    assert (repo / "artifacts" / "runs" / "experiments" / RUN / "report").is_dir()


def test_clean_changed_fingerprint_blocks_even_with_discard(tmp_path: Path) -> None:
    repo = make_server_repo(tmp_path)
    record_all(repo)
    ckpt = repo / "artifacts" / "runs" / "train" / RUN / "checkpoint-200" / "adapter_model.safetensors"
    ckpt.write_bytes(b"changed-after-export-longer")
    server = FakeServer(repo)
    out = io.StringIO()
    code = run_clean.cmd_clean(
        RUN, HOST, ROOT, write=False, discard_unexported=True, runner=server, out=out
    )
    assert code == 1
    assert "checkpoint-200 changed on the server since export" in out.getvalue()
    assert repo.joinpath("artifacts", "runs", "train", RUN).is_dir()
    out = io.StringIO()
    code = run_clean.cmd_clean(
        RUN, HOST, ROOT, write=True, discard_unexported=True, runner=server, out=out
    )
    assert code == 1 and repo.joinpath("artifacts", "runs", "train", RUN).is_dir()

    repo2 = make_server_repo(tmp_path, name="report_changed")
    record_all(repo2)
    report_md = repo2 / "artifacts" / "runs" / "experiments" / RUN / "report" / "report.md"
    report_md.write_text("# changed report\n", encoding="utf-8")
    server2 = FakeServer(repo2)
    out2 = io.StringIO()
    code2 = run_clean.cmd_clean(
        RUN, HOST, ROOT, include_report=True, discard_unexported=True, write=False, runner=server2, out=out2
    )
    assert code2 == 1 and "report changed on the server since export" in out2.getvalue()


def test_clean_report_requires_exports_and_deletes_report_eval_after_train(tmp_path: Path) -> None:
    repo = make_server_repo(tmp_path)
    server = FakeServer(repo)
    record_groups(repo, ("train-200", "train-400"))
    out = io.StringIO()
    code = run_clean.cmd_clean(RUN, HOST, ROOT, include_report=True, write=False, runner=server, out=out)
    assert code == 1
    text = out.getvalue()
    assert "report is not exported" in text and "eval is not exported" in text

    record_groups(repo, ("report", "eval"))
    out = io.StringIO()
    code = run_clean.cmd_clean(RUN, HOST, ROOT, include_report=True, write=False, runner=server, out=out)
    assert code == 0, out.getvalue()
    text = out.getvalue()
    assert f"delete: artifacts/runs/train/{RUN}" in text
    assert f"delete: artifacts/runs/eval/{RUN}" in text
    assert f"delete: artifacts/runs/experiments/{RUN}/report" in text
    assert repo.joinpath("artifacts", "runs", "train", RUN).is_dir()

    out = io.StringIO()
    code = run_clean.cmd_clean(RUN, HOST, ROOT, write=True, runner=server, out=out)
    assert code == 0, out.getvalue()
    assert not repo.joinpath("artifacts", "runs", "train", RUN).exists()
    assert (repo / "artifacts" / "runs" / "eval" / RUN).is_dir()
    assert (repo / "artifacts" / "runs" / "experiments" / RUN / "report").is_dir()

    out = io.StringIO()
    code = run_clean.cmd_clean(RUN, HOST, ROOT, include_report=True, write=True, runner=server, out=out)
    assert code == 0, out.getvalue()
    text = out.getvalue()
    assert f"delete: artifacts/runs/eval/{RUN}" in text
    assert f"delete: artifacts/runs/experiments/{RUN}/report" in text
    assert f"delete: artifacts/runs/train/{RUN}" not in text
    assert not (repo / "artifacts" / "runs" / "eval" / RUN).exists()
    assert not (repo / "artifacts" / "runs" / "experiments" / RUN / "report").exists()
    assert (repo / "artifacts" / "runs" / "experiments" / RUN / "run.json").is_file()
    assert (repo / "artifacts" / "runs" / "experiments" / RUN / "config.json").is_file()
    assert (repo / "artifacts" / "runs" / "experiments" / RUN / paths.EXPORTS_JSON).is_file()
    assert (repo / "artifacts" / "logs" / RUN / "train.log").is_file()

    out = io.StringIO()
    code = run_clean.cmd_clean(RUN, HOST, ROOT, include_report=True, write=True, runner=server, out=out)
    assert code == 0 and "already clean; no changes" in out.getvalue()
    out = io.StringIO()
    code = run_clean.cmd_clean(RUN, HOST, ROOT, include_report=True, write=False, runner=server, out=out)
    assert code == 0 and "action: noop" in out.getvalue()



def test_clean_blocks_active_and_global_gpu_lock(tmp_path: Path) -> None:
    repo = make_server_repo(tmp_path)
    server = FakeServer(repo)
    record_all(repo)
    with jobs.job_lock(repo, RUN, "train"):
        out = io.StringIO()
        code = run_clean.cmd_clean(RUN, HOST, ROOT, write=True, runner=server, out=out)
    assert code == 1 and "active" in out.getvalue()
    assert repo.joinpath("artifacts", "runs", "train", RUN).is_dir()

    repo2 = make_server_repo(tmp_path, name="gpu_locked")
    server2 = FakeServer(repo2)
    record_all(repo2)
    with jobs.gpu_lock(repo2):
        out = io.StringIO()
        code = run_clean.cmd_clean(
            RUN, HOST, ROOT, write=True, discard_unexported=True, runner=server2, out=out
        )
    assert code == 1 and "global GPU job lock" in out.getvalue()
    assert repo2.joinpath("artifacts", "runs", "train", RUN).is_dir()


def test_clean_refuses_path_escape_file_target_and_symlinks(tmp_path: Path, monkeypatch) -> None:
    repo = make_server_repo(tmp_path)
    with pytest.raises(clean_server.CleanError):
        clean_server.safe_target(repo, ("artifacts", "..", "escape"))
    out = io.StringIO()
    assert run_clean.cmd_clean("../evil", HOST, ROOT, write=True, out=out) == 1
    assert "ERROR" in out.getvalue()

    file_target = tmp_path / "file_target" / "omnivoice"
    target = file_target / "artifacts" / "runs" / "train" / RUN
    target.parent.mkdir(parents=True)
    target.write_text("not a dir", encoding="utf-8")
    server = FakeServer(file_target)
    out = io.StringIO()
    code = run_clean.cmd_clean(RUN, HOST, ROOT, write=True, discard_unexported=True, runner=server, out=out)
    assert code == 1 and "not a directory" in out.getvalue()
    assert target.is_file()

    repo2 = tmp_path / "symlink_repo"
    (repo2 / "artifacts" / "runs" / "train").mkdir(parents=True)
    external = tmp_path / "external_run"
    external.mkdir()
    (external / "keep.txt").write_text("keep", encoding="utf-8")
    link = repo2 / "artifacts" / "runs" / "train" / RUN
    link.mkdir()
    real_is_symlink = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == link or real_is_symlink(self))
    server2 = FakeServer(repo2)
    out2 = io.StringIO()
    code2 = run_clean.cmd_clean(RUN, HOST, ROOT, write=True, discard_unexported=True, runner=server2, out=out2)
    assert code2 == 1 and "symlink" in out2.getvalue()
    assert (external / "keep.txt").is_file()


def test_clean_refuses_symlink_inside_deletion_tree(tmp_path: Path, monkeypatch) -> None:
    repo = make_server_repo(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    link = repo / "artifacts" / "runs" / "train" / RUN / "checkpoint-200" / "evil-link"
    link.write_text("placeholder", encoding="utf-8")
    real_is_symlink = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == link or real_is_symlink(self))
    server = FakeServer(repo)
    out = io.StringIO()
    code = run_clean.cmd_clean(RUN, HOST, ROOT, write=True, discard_unexported=True, runner=server, out=out)
    assert code == 1 and "symlink" in out.getvalue()
    assert outside.is_file()
    assert repo.joinpath("artifacts", "runs", "train", RUN).is_dir()
