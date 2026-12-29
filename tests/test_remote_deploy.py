"""Offline tests for the new deploy subsystem (no real ssh/rsync/network calls)."""

from __future__ import annotations

import json
import re
import sys
import types
from collections.abc import Sequence
from pathlib import Path

import pytest

from mita.remote import deploy, paths, transport
from mita.remote.setup import checks, environments, models, sync

DEFAULT_GPU = "0, NVIDIA H200 NVL, 143771, 0, 143771, 0\n"
DEFAULT_PYTHON = "path=/usr/bin/python3\nresolved=/usr/bin/python3.13\npolicy=allowed_not_executed\n"
DF_ROW = "/dev/nvme0n1 1031798784 720000000 270000000 73% {mount}\n"


def _result(argv: list[str], rc: int = 0, stdout: str = "", stderr: str = "") -> transport.CommandResult:
    return transport.CommandResult(returncode=rc, stdout=stdout, stderr=stderr, argv=tuple(argv))


def _is_tool(argv: Sequence[str], name: str) -> bool:
    if not argv:
        return False
    base = str(argv[0]).replace("\\", "/").rsplit("/", 1)[-1].lower()
    return base == name or base == f"{name}.exe"


def _is_ssh_arg(argv: Sequence[str]) -> bool:
    return _is_tool(argv, "ssh")


def _is_rsync_arg(argv: Sequence[str]) -> bool:
    return _is_tool(argv, "rsync")


def _msys_tool(name: str) -> str:
    return f"{transport.MSYS2_USR_BIN.as_posix().rstrip('/')}/{name}.exe"


@pytest.fixture(autouse=True)
def _fake_local_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transport, "resolve_local_tool", lambda name: _msys_tool(name))


def _preflight_result(
    argv: list[str],
    script: str,
    *,
    gpu: str = DEFAULT_GPU,
    python_out: str = DEFAULT_PYTHON,
) -> transport.CommandResult | None:
    if "nvidia-smi" in script:
        return _result(argv, stdout=gpu)
    if "df -Pk " in script:
        match = re.search(r"df -Pk (\S+)", script)
        mount = match.group(1) if match else "/deploy/train"
        df_out = "Filesystem 1024-blocks Used Available Capacity Mounted on\n" + DF_ROW.format(mount=mount)
        return _result(argv, stdout=df_out)
    if "test -w " in script:
        return _result(argv, stdout="OK\n")
    if 'iso "$UV_BIN" --version' in script:
        return _result(argv, stdout="uv 0.11.14\n")
    if "for snap in" in script:
        return _result(
            argv,
            stdout="/home/trainer/.cache/huggingface/hub/models--k2-fsa--OmniVoice/snapshots/3fc979d1\n",
        )
    if "command -v python3" in script:
        return _result(argv, stdout=python_out)
    if "for tool in rsync" in script:
        return _result(argv, stdout="rsync setsid nohup sh ok\n")
    if "iso uname -s" in script:
        return _result(argv, stdout="Linux\n")
    return None


class PrepRunner:
    def __init__(self, *, gpu: str = DEFAULT_GPU, python_out: str = DEFAULT_PYTHON) -> None:
        self.calls: list[list[str]] = []
        self.gpu = gpu
        self.python_out = python_out

    def __call__(self, argv: list[str], input_text: str | None = None) -> transport.CommandResult:
        del input_text
        self.calls.append(list(argv))
        script = argv[-1]
        result = _preflight_result(argv, script, gpu=self.gpu, python_out=self.python_out)
        if result is not None:
            return result
        return _result(argv, rc=9, stderr=f"unexpected prep script: {script[:120]}")


class DeployRunner:
    def __init__(self, fail_on: str | None = None) -> None:
        self.calls: list[list[str]] = []
        self.fail_on = fail_on

    def __call__(self, argv: list[str], input_text: str | None = None) -> transport.CommandResult:
        del input_text
        self.calls.append(list(argv))
        if _is_rsync_arg(argv):
            return _result(argv, stdout="")
        script = argv[-1] if _is_ssh_arg(argv) else ""
        preflight = _preflight_result(argv, script)
        if preflight is not None:
            return preflight
        if self.fail_on and self.fail_on in script:
            return _result(argv, rc=1, stderr="boom")
        if "_copy-hf-cache" in script:
            payload = {
                "copied": True,
                "already_current": False,
                "files_verified": 7,
                "bytes_verified": 1234,
                "snapshot_path": "snapshots/rev",
            }
            return _result(argv, stdout=json.dumps(payload) + "\n")
        if "_download-hf-repo" in script:
            payload = {"repo_id": "x/y", "skipped": False, "bytes": 42, "path": "/deploy/train/x"}
            return _result(argv, stdout=json.dumps(payload) + "\n")
        return _result(argv, stdout="ok\n")


@pytest.fixture(scope="module")
def default_plan() -> deploy.Plan:
    original = transport.resolve_local_tool
    transport.resolve_local_tool = lambda name: _msys_tool(name)
    try:
        return deploy.build_plan()
    finally:
        transport.resolve_local_tool = original


def _scripts(plan: deploy.Plan) -> dict[str, str]:
    return {action.name: action.argv[-1] for action in plan.actions if _is_ssh_arg(action.argv)}


def _ssh_scripts(plan: deploy.Plan) -> list[tuple[str, str, tuple[str, ...]]]:
    result: list[tuple[str, str, tuple[str, ...]]] = []
    for name, argv in plan.preflight:
        result.append((name, argv[-1], argv))
    for action in plan.actions:
        if _is_ssh_arg(action.argv):
            result.append((action.name, action.argv[-1], action.argv))
    return result


# ---------------------------------------------------------------------------
# local checks / sync allowlists


def test_sync_allowlists_and_excludes() -> None:
    assert [entry.source for entry in sync.CODE_SYNC_ENTRIES] == [
        "mita",
        "scripts",
        "configs",
        "eval",
        "requirements",
        "vendor/OmniVoice",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
    ]
    assert [entry.source for entry in sync.ARTIFACT_SYNC_ENTRIES] == [
        "artifacts/derived/omni_v2",
        "artifacts/inputs/dataset",
        "artifacts/inputs/raw",
        "artifacts/inputs/eval/random100.jsonl",
        "artifacts/runs/data_quality/20261227T182906Z-derived/manifest.jsonl",
        "artifacts/cache/eval_v2/models",
        "vendor/eval_models",
    ]
    assert all(entry.delete for entry in sync.CODE_SYNC_ENTRIES if entry.is_dir)
    assert all(not entry.delete for entry in sync.ARTIFACT_SYNC_ENTRIES)
    assert all(not entry.delete for entry in sync.CODE_SYNC_ENTRIES if not entry.is_dir)
    vendor = {entry.source: entry for entry in sync.ALL_SYNC_ENTRIES}["vendor/OmniVoice"]
    assert ".git/" in vendor.excludes and ".venv/" in vendor.excludes
    eval_models = {entry.source: entry for entry in sync.ALL_SYNC_ENTRIES}["vendor/eval_models"]
    assert "__pycache__/" in eval_models.excludes and ".cache/" in eval_models.excludes


def test_find_external_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "ok.txt").write_text("ok", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    link = root / "escape.txt"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("platform does not allow symlink creation")
    issues = sync.find_external_symlinks(root)
    assert any("escape.txt" in item and "outside" in item for item in issues)
    broken = root / "broken.txt"
    broken.symlink_to(root / "missing.txt")
    assert any("broken.txt (broken symlink)" in item for item in sync.find_external_symlinks(root))


def test_local_tools_check_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transport, "resolve_local_tool", lambda name: _msys_tool(name))
    ok, detail = checks.local_tools_check()
    assert ok and "(msys2)" in detail and "ssh=" in detail and "rsync=" in detail

    tools = {"ssh": "/usr/bin/ssh", "rsync": "/usr/bin/rsync"}
    monkeypatch.setattr(transport, "resolve_local_tool", lambda name: tools.get(name))
    ok, detail = checks.local_tools_check()
    assert ok and "ssh=/usr/bin/ssh (PATH)" in detail

    tools = {"ssh": r"C:\Tools\OpenSSH-Win64\ssh.EXE", "rsync": _msys_tool("rsync")}
    monkeypatch.setattr(transport, "resolve_local_tool", lambda name: tools.get(name))
    ok, detail = checks.local_tools_check()
    assert not ok and "incompatible local tool pair" in detail and "MSYS2 rsync with non-MSYS2 ssh" in detail

    monkeypatch.setattr(transport, "resolve_local_tool", lambda name: None if name == "rsync" else _msys_tool("ssh"))
    ok, detail = checks.local_tools_check()
    assert not ok and "missing local tool(s): rsync" in detail
    assert "MSYS2" in detail and "nothing was installed automatically" in detail


# ---------------------------------------------------------------------------
# preflight checks


def test_preflight_and_dry_run_report() -> None:
    runner = PrepRunner()
    report = deploy.run_deploy(write=False, runner=runner)
    assert report.mode == "dry-run"
    assert report.ok, report.render()
    assert "=== deploy (dry-run) host=work-ai root=/deploy/train ===" in report.render()
    assert "[PLAN]" in report.render() and "[PASS]" in report.render() and "Result: OK" in report.render()
    by_name = {step.name: step for step in report.steps}
    for name in ("ssh-access", "root-exists-writable", "disk-free", "gpu", "uv-executable",
                 "hf-source-omnivoice", "python3-version", "server-tools"):
        assert by_name[name].ok is True
    assert "not executed" in by_name["python3-version"].detail
    assert "3.13" in by_name["python3-version"].detail
    assert "NVIDIA H200 NVL" in by_name["gpu"].detail
    assert "free" in by_name["disk-free"].detail
    assert "snapshots/3fc979d1" in by_name["hf-source-omnivoice"].detail
    plan = deploy.build_plan()
    assert len(runner.calls) == len(plan.preflight)
    for argv in runner.calls:
        assert _is_ssh_arg(argv)
        assert argv[1:5] == ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
        script = argv[-1]
        assert script.startswith("sh -c ")
        assert "kill" not in script.lower()
        for match in re.findall(r"/deploy[^\s'\";)]*", script):
            assert match == "/deploy/train" or match.startswith("/deploy/train/")
    action_steps = [step for step in report.steps if step.name in {a.name for a in plan.actions}]
    assert action_steps and all(step.ok is None for step in action_steps)


def test_preflight_python3_never_executes_interpreter() -> None:
    plan = deploy.build_plan()
    python_script = dict(plan.preflight)["python3-version"][-1]
    assert "command -v python3" in python_script
    assert "readlink -f" in python_script
    assert "iso python3" not in python_script
    assert "python3 --version" not in python_script
    assert "python3 -c" not in python_script

    forbidden = (
        "path=/home/u/.local/bin/python3.12\n"
        "resolved=/home/u/.local/bin/python3.12\n"
        "policy=forbidden_path_not_executed\n"
    )
    ok, detail = checks.parse_preflight(
        "python3-version", _result(["ssh"], stdout=forbidden)
    )
    assert not ok and "NOT executed" in detail and "forbidden" in detail and "managed Python 3.12" in detail

    missing = "path=\nresolved=\npolicy=not_found_not_required\n"
    ok, detail = checks.parse_preflight("python3-version", _result(["ssh"], stdout=missing))
    assert ok and "not required" in detail and "not executed" in detail


def test_preflight_gpu_and_disk_thresholds() -> None:
    def parse_gpu(row: str) -> tuple[bool, str]:
        return checks.parse_preflight("gpu", _result(["ssh"], stdout=row))

    ok, detail = parse_gpu("0, NVIDIA H200 NVL, 143771, 122234, 21537, 0\n")
    assert ok and "free VRAM >=" in detail and "free=21537 MiB" in detail and "used=122234 MiB" in detail
    ok, detail = parse_gpu("0, NVIDIA H200 NVL, 143771, 100000, 43771, 88\n")
    assert ok and "util=88%" in detail
    ok, detail = parse_gpu("0, NVIDIA H200 NVL, 143771, 138771, 5000, 42\n")
    assert not ok and "below 20480 MiB" in detail and "foreign processes not touched/listed" in detail
    ok, _ = parse_gpu("0, GPU A, 80000, 70000, 10000, 90\n1, GPU B, 80000, 50000, 30000, 0\n")
    assert ok
    ok, detail = parse_gpu("0, GPU A, 80000, 70000, 10000, 90\n1, GPU B, 80000, 70000, 10000, 0\n")
    assert not ok and "GPU free VRAM below" in detail

    df_out = (
        "Filesystem 1024-blocks Used Available Capacity Mounted on\n"
        "/dev/nvme0n1 1031798784 720000000 270000000 73% /deploy/train\n"
    )
    ok, detail = checks.parse_preflight("disk-free", _result(["ssh"], stdout=df_out))
    assert ok and "free (need 40 GB)" in detail
    ok, detail = checks.parse_preflight("disk-free", _result(["ssh"], stdout=df_out), min_free_gb=1000.0)
    assert not ok and "need 1000 GB" in detail


# ---------------------------------------------------------------------------
# plan: sync / env / model commands


def test_plan_sync_actions(default_plan: deploy.Plan) -> None:
    names = [action.name for action in default_plan.actions]
    expected = {
        "mkdirs",
        "sync-code:mita",
        "sync-code:scripts",
        "sync-code:configs",
        "sync-code:eval",
        "sync-code:requirements",
        "sync-code:vendor/OmniVoice",
        "sync-code:pyproject.toml",
        "sync-code:uv.lock",
        "sync-code:.python-version",
        "sync-artifact:artifacts/derived/omni_v2",
        "sync-artifact:artifacts/inputs/dataset",
        "sync-artifact:artifacts/inputs/raw",
        "sync-artifact:artifacts/inputs/eval/random100.jsonl",
        "sync-artifact:artifacts/runs/data_quality/20261227T182906Z-derived/manifest.jsonl",
        "sync-artifact:artifacts/cache/eval_v2/models",
        "sync-artifact:vendor/eval_models",
        "verify-vendor-eval-models",
        "snapshot-external-state",
        "install-managed-python",
        "install-vendor-venv",
        "verify-vendor-venv",
        "install-eval-v2-venv",
        "verify-eval-v2-venv",
        "install-project-venv",
        "verify-project-venv",
        "copy-hf-omnivoice",
        "download-eval-asr-model",
        "verify-project-wer-cuda",
        "verify-offline-hf",
        "verify-isolation",
    }
    assert set(names) == expected
    assert "download-qwen" not in names
    assert "sync-artifact:artifacts/derived/omni" not in names
    assert all(step.ok for step in default_plan.local_steps), [s for s in default_plan.local_steps if not s.ok]

    entries = {entry.source: entry for entry in sync.ALL_SYNC_ENTRIES}
    for action in default_plan.actions:
        if not _is_rsync_arg(action.argv):
            continue
        assert action.name.startswith(("sync-code:", "sync-artifact:"))
        argv = action.argv
        assert argv[-1].startswith("work-ai:/deploy/train/omnivoice/")
        assert "-e" in argv
        rsh_index = argv.index("-e")
        assert argv[rsh_index + 1] == (transport.resolve_local_ssh() or "ssh")
        assert rsh_index + 1 < len(argv) - 2
        source_rel = action.name.split(":", 1)[1]
        entry = entries[source_rel]
        src_arg = argv[-2]
        if entry.is_dir:
            assert src_arg.endswith("/"), (action.name, src_arg)
        else:
            assert not src_arg.endswith("/"), (action.name, src_arg)
        if action.name.startswith("sync-artifact:"):
            assert "--delete" not in argv
        elif entry.is_dir:
            assert "--delete" in argv, action.name
        else:
            assert "--delete" not in argv, action.name
        assert not any(part in src_arg for part in (".venv", ".git"))
    omni_sync = next(a for a in default_plan.actions if a.name == "sync-artifact:artifacts/derived/omni_v2")
    assert omni_sync.argv[-2].endswith("artifacts/derived/omni_v2/")
    assert omni_sync.argv[-1] == "work-ai:/deploy/train/omnivoice/artifacts/derived/omni_v2"
    vendor_sync = next(a for a in default_plan.actions if a.name == "sync-code:vendor/OmniVoice")
    assert "--exclude=.venv/" in vendor_sync.argv and "--exclude=.git/" in vendor_sync.argv
    eval_sync = next(a for a in default_plan.actions if a.name == "sync-artifact:vendor/eval_models")
    assert "--exclude=.cache/" in eval_sync.argv and "--exclude=__pycache__/" in eval_sync.argv

    verify_models = _scripts(default_plan)["verify-vendor-eval-models"]
    assert "sha256sum" in verify_models and "stat -c %s" in verify_models
    assert "vendor/eval_models/speaker_similarity/wavlm_large_finetune.pth" in verify_models
    assert "vendor/eval_models/speaker_similarity/wavlm_large/wavlm_large.pt" in verify_models
    assert "vendor/eval_models/speaker_similarity/hubconf.py" in verify_models
    assert "exit 50" in verify_models and "exit 51" in verify_models and "exit 52" in verify_models


def test_plan_environment_and_verification_commands(default_plan: deploy.Plan) -> None:
    scripts = _scripts(default_plan)
    managed = scripts["install-managed-python"]
    assert 'iso "$UV_BIN" python install 3.12' in managed
    assert "/deploy/train/.runtime/python/*)" in managed
    assert "python find 3.12" in managed

    vendor = scripts["install-vendor-venv"]
    for pin in environments.VENDOR_PINS:
        assert pin in vendor
    assert "https://download.pytorch.org/whl/cu128" in vendor
    assert "unsafe-best-match" in vendor
    assert "s3prl==0.4.18" in vendor
    assert "-e /deploy/train/omnivoice/vendor/OmniVoice" in vendor
    assert "if [ ! -x /deploy/train/omnivoice/vendor/OmniVoice/.venv/bin/python ]" in vendor
    vendor_verify = scripts["verify-vendor-venv"]
    assert "assert torch.cuda.is_available()" in vendor_verify
    assert "torch.ones(8, device=" in vendor_verify
    assert "float(x.sum().item()) == 8.0" in vendor_verify
    assert "5.3.0" in vendor_verify
    assert "vendor-freeze.txt" in vendor_verify

    eval_v2 = scripts["install-eval-v2-venv"]
    assert "-r /deploy/train/omnivoice/requirements/eval_v2.txt" in eval_v2
    assert "download.pytorch.org/whl/cu128" in eval_v2
    assert "eval_v2/.venv/bin/python" in eval_v2
    assert "eval_v2-freeze.txt" in scripts["verify-eval-v2-venv"]

    project = scripts["install-project-venv"]
    assert '"$UV_BIN" sync --locked --python 3.12' in project
    project_verify = scripts["verify-project-venv"]
    assert "find_spec(" in project_verify
    assert "torch leaked into project venv" in project_verify
    assert "project-freeze.txt" in project_verify

    snapshot = scripts["snapshot-external-state"]
    for sentinel in (".cache/uv", ".local/share/uv", ".config/uv", ".local/bin/uv", ".cache/huggingface"):
        assert f'"$REAL_HOME/{sentinel}"' in snapshot
    assert "/deploy/train/.runtime/locks/external-state.before" in snapshot

    wer_cuda = scripts["verify-project-wer-cuda"]
    assert "ctranslate2.get_cuda_device_count()" in wer_cuda
    assert "wer.load_asr()" in wer_cuda
    assert "assert device == " in wer_cuda and "float16" in wer_cuda
    assert "/deploy/train/omnivoice/.venv/lib/python*/site-packages/nvidia/*/lib" in wer_cuda
    assert 'NV_LIBS="${NV_LIBS:+$NV_LIBS:}$d"' in wer_cuda
    assert "iso LD_LIBRARY_PATH=" in wer_cuda
    assert "${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" in wer_cuda
    assert wer_cuda.index("iso LD_LIBRARY_PATH=") < wer_cuda.index(
        "/deploy/train/omnivoice/.venv/bin/python -c"
    )

    copy_hf = scripts["copy-hf-omnivoice"]
    assert "mita.remote.deploy _copy-hf-cache" in copy_hf
    assert "$REAL_HOME/.cache/huggingface/hub/models--k2-fsa--OmniVoice" in copy_hf
    assert "--dest /deploy/train/omnivoice/artifacts/cache/hf/hub/models--k2-fsa--OmniVoice" in copy_hf
    assert "--root /deploy/train" in copy_hf
    download_asr = scripts["download-eval-asr-model"]
    assert "mita.remote.deploy _download-hf-repo" in download_asr
    assert "Systran/faster-whisper-large-v3" in download_asr
    assert "--root /deploy/train" in download_asr
    assert "HF_HUB_OFFLINE=0" in download_asr
    offline = scripts["verify-offline-hf"]
    assert "snapshot_download(" in offline and "k2-fsa/OmniVoice" in offline
    assert "local_files_only=True" in offline and "AutoTokenizer.from_pretrained" in offline
    assert "Systran/faster-whisper-large-v3" in offline
    isolation = scripts["verify-isolation"]
    assert "external path state changed" in isolation
    assert "project-freeze.txt" in isolation and "vendor-freeze.txt" in isolation and "eval_v2-freeze.txt" in isolation

    for name, script, argv in _ssh_scripts(default_plan):
        assert "iso() { env " in script, name
        assert 'UV_BIN="$REAL_HOME/.local/bin/uv"' in script, name
        assert "UV_CACHE_DIR=/deploy/train/.runtime/uv/cache" in script, name
        assert "HOME=/deploy/train/.runtime/home" in script, name
        assert "HF_HOME=/deploy/train/omnivoice/artifacts/cache/hf" in script, name
        expected_offline = "HF_HUB_OFFLINE=0" if name == "download-eval-asr-model" else "HF_HUB_OFFLINE=1"
        assert expected_offline in script, name
        assert "kill" not in script.lower(), name
        assert "ls /deploy" not in script and "find /deploy" not in script, name
        assert "/deploy/train/.." not in script, name
        assert "mita.remote.bootstrap" not in script, name
        for match in re.findall(r"/deploy[^\s'\";)]*", script):
            assert match == "/deploy/train" or match.startswith("/deploy/train/"), (name, match)
        if name not in {"python3-version"}:
            assert ".local/bin/python3.12" not in script, name
        if name != "ssh-access":
            assert argv[-2] == "work-ai", name


def test_plan_custom_root_propagates(default_plan: deploy.Plan) -> None:
    original = transport.resolve_local_tool
    transport.resolve_local_tool = lambda name: _msys_tool(name)
    try:
        plan = deploy.build_plan(target="/srv/train-alt")
    finally:
        transport.resolve_local_tool = original
    scripts = _scripts(plan)
    assert plan.root == paths.PurePosixPath("/srv/train-alt")
    assert "--root /srv/train-alt" in scripts["copy-hf-omnivoice"]
    assert "--root /srv/train-alt" in scripts["download-eval-asr-model"]
    assert "/srv/train-alt/omnivoice/artifacts/cache/hf/hub/models--k2-fsa--OmniVoice" in scripts[
        "copy-hf-omnivoice"
    ]
    assert "HOME=/srv/train-alt/.runtime/home" in scripts["verify-isolation"]
    assert "/srv/train-alt/.runtime/locks/external-state.before" in scripts["verify-isolation"]
    for action in plan.actions:
        if _is_rsync_arg(action.argv):
            assert action.argv[-1].startswith("work-ai:/srv/train-alt/omnivoice/")
    preflight_root = dict(plan.preflight)["disk-free"][-1]
    assert "df -Pk /srv/train-alt" in preflight_root
    for match in re.findall(r"/srv[^\s'\";)]*", scripts["verify-project-wer-cuda"]):
        assert match == "/srv/train-alt" or match.startswith("/srv/train-alt/")


def test_plan_can_skip_eval_asr_model() -> None:
    original = transport.resolve_local_tool
    transport.resolve_local_tool = lambda name: _msys_tool(name)
    try:
        plan = deploy.build_plan(include_eval_asr_model=False)
    finally:
        transport.resolve_local_tool = original
    names = [action.name for action in plan.actions]
    assert "download-eval-asr-model" not in names
    scripts = _scripts(plan)
    offline = scripts["verify-offline-hf"]
    assert "faster-whisper" not in offline
    wer = scripts["verify-project-wer-cuda"]
    assert "ctranslate2.get_cuda_device_count()" in wer
    assert "wer.load_asr()" not in wer
    assert "skipped because include_eval_asr_model=False" in wer
    assert "iso LD_LIBRARY_PATH=" in wer and "site-packages/nvidia/*/lib" in wer


def test_qwen_requirement_detection(tmp_path: Path) -> None:
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "train_config_ok.json").write_text(
        json.dumps({"init_from_checkpoint": "k2-fsa/OmniVoice", "llm_name_or_path": "Qwen/Qwen3-0.6B"}),
        encoding="utf-8",
    )
    result = models.detect_qwen_requirement(configs)
    assert result["required"] is False
    assert result["checked"] == ["train_config_ok.json"]
    (configs / "train_config_fresh.json").write_text(
        json.dumps({"init_from_checkpoint": None, "llm_name_or_path": "Qwen/Qwen3-0.6B"}),
        encoding="utf-8",
    )
    result = models.detect_qwen_requirement(configs)
    assert result["required"] is True
    assert result["requiring"] == ["train_config_fresh.json"]
    (configs / "train_config_fresh.json").write_text("{bad json", encoding="utf-8")
    assert models.detect_qwen_requirement(configs)["required"] is True

    layout = paths.server_layout()
    with_qwen = environments.hf_actions("work-ai", layout, qwen_required=True)
    assert [a.name for a in with_qwen] == ["copy-hf-omnivoice", "download-eval-asr-model", "download-qwen"]
    qwen_script = with_qwen[-1].argv[-1]
    assert "Qwen/Qwen3-0.6B" in qwen_script and "HF_HUB_OFFLINE=0" in qwen_script
    without_qwen = environments.hf_actions("work-ai", layout, qwen_required=False)
    assert "download-qwen" not in [a.name for a in without_qwen]


# ---------------------------------------------------------------------------
# dry-run / write execution


def test_run_deploy_dry_run_makes_no_mutating_calls() -> None:
    class PreflightOnlyRunner:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def __call__(self, argv: list[str], input_text: str | None = None) -> transport.CommandResult:
            del input_text
            if _is_rsync_arg(argv):
                raise AssertionError(f"dry-run must not run rsync: {argv}")
            result = _preflight_result(argv, argv[-1])
            if result is None:
                raise AssertionError(f"dry-run must not run mutation script: {argv[-1][:120]}")
            self.calls.append(list(argv))
            return result

    runner = PreflightOnlyRunner()
    report = deploy.run_deploy(write=False, runner=runner)
    assert report.mode == "dry-run"
    assert report.ok
    plan = deploy.build_plan()
    assert len(runner.calls) == len(plan.preflight)
    assert "[PLAN]" in report.render() and "(dry-run)" in report.render()


def test_run_deploy_write_executes_actions_in_order() -> None:
    plan = deploy.build_plan()
    runner = DeployRunner()
    report = deploy.run_deploy(write=True, runner=runner)
    assert report.mode == "write" and report.ok, report.render()
    assert len(runner.calls) == len(plan.preflight) + len(plan.actions)
    assert all(_is_ssh_arg(call) or _is_rsync_arg(call) for call in runner.calls)
    assert all(_preflight_result(call, call[-1]) is not None for call in runner.calls[: len(plan.preflight)])
    action_calls = runner.calls[len(plan.preflight):]
    action_names = {action.argv: action.name for action in plan.actions}
    order = [action_names[tuple(call)] for call in action_calls]
    assert order == [action.name for action in plan.actions]
    by_name = {step.name: step for step in report.steps}
    assert by_name["copy-hf-omnivoice"].ok
    assert "copied=True" in by_name["copy-hf-omnivoice"].detail
    assert "files=7" in by_name["copy-hf-omnivoice"].detail
    assert by_name["download-eval-asr-model"].ok
    assert "skipped=False" in by_name["download-eval-asr-model"].detail
    assert order.index("mkdirs") < order.index("sync-code:mita") < order.index("install-project-venv")
    assert order[-1] == "verify-isolation"
    for argv in action_calls:
        if _is_ssh_arg(argv):
            assert argv[-2] == "work-ai"
            assert ".local/bin/python3.12" not in argv[-1]
            for match in re.findall(r"/deploy[^\s'\";)]*", argv[-1]):
                assert match == "/deploy/train" or match.startswith("/deploy/train/")


def test_run_deploy_write_stops_on_first_failure() -> None:
    plan = deploy.build_plan()
    runner = DeployRunner(fail_on="requirements/eval_v2.txt")
    report = deploy.run_deploy(write=True, runner=runner)
    assert report.mode == "write" and not report.ok
    failed = [step for step in report.steps if step.ok is False]
    assert [step.name for step in failed] == ["install-eval-v2-venv"]
    failed_index = [a.name for a in plan.actions].index("install-eval-v2-venv")
    assert len(runner.calls) == len(plan.preflight) + failed_index + 1
    skipped_names = [a.name for a in plan.actions[failed_index + 1:]]
    by_name = {step.name: step for step in report.steps}
    for name in skipped_names:
        assert by_name[name].ok is None
        assert "not run" in by_name[name].detail


def test_run_deploy_preflight_failure_blocks_write() -> None:
    runner = PrepRunner(gpu="0, NVIDIA H200 NVL, 143771, 138771, 5000, 42\n")
    report = deploy.run_deploy(write=True, runner=runner)
    assert report.mode == "write" and not report.ok
    plan = deploy.build_plan()
    assert len(runner.calls) == len(plan.preflight)
    failed = [step.name for step in report.steps if step.ok is False]
    assert failed == ["gpu"]
    for action in plan.actions:
        step = next(item for item in report.steps if item.name == action.name)
        assert step.ok is None and "not run (preflight failed)" in step.detail


def test_local_tools_failure_blocks_all_remote_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        transport, "resolve_local_tool", lambda name: None if name == "rsync" else _msys_tool("ssh")
    )

    class Boom:
        def __call__(self, argv: list[str], input_text: str | None = None) -> transport.CommandResult:
            raise AssertionError(f"must not run without local tools: {argv}")

    report = deploy.run_deploy(write=True, runner=Boom())
    assert not report.ok
    by_name = {step.name: step for step in report.steps}
    assert by_name["local-tools"].ok is False
    assert "not run (local tool missing)" in by_name["ssh-access"].detail
    assert all("not run" in step.detail for step in report.steps if step.name.startswith("sync-"))


# ---------------------------------------------------------------------------
# HF cache copy / download validation and hidden CLI


def test_validate_hf_download_target(tmp_path: Path) -> None:
    root = tmp_path / "root"
    hf_home = root / "omnivoice" / "artifacts" / "cache" / "hf"
    hub = hf_home / "hub"
    snapshot = hub / "models--Systran--faster-whisper-large-v3"
    snapshot.mkdir(parents=True)
    assert checks.validate_hf_download_target(
        snapshot, cache_root=hub, hf_home=hf_home, server_root=root
    ) == snapshot.resolve()
    outside_root = tmp_path / "outside.json"
    outside_root.write_text("{}", encoding="utf-8")
    inside_root_outside_hf = root / "elsewhere" / "x"
    inside_root_outside_hf.parent.mkdir(parents=True)
    with pytest.raises(models.HfCacheError):
        checks.validate_hf_download_target(outside_root, cache_root=hub, hf_home=hf_home, server_root=root)
    with pytest.raises(models.HfCacheError):
        checks.validate_hf_download_target(inside_root_outside_hf, cache_root=hub, hf_home=hf_home, server_root=root)
    with pytest.raises(models.HfCacheError):
        checks.validate_hf_download_target(
            snapshot, cache_root=root / "foreign-hub", hf_home=hf_home, server_root=root
        )
    with pytest.raises(models.HfCacheError):
        checks.validate_hf_download_target(snapshot, cache_root=hub, hf_home=tmp_path / "foreign-hf", server_root=root)
    assert checks.hf_cache_root_from_env({"HF_HUB_CACHE": "/x"}) == Path("/x")
    assert checks.hf_cache_root_from_env({"HF_HOME": "/h"}) == Path("/h") / "hub"
    with pytest.raises(models.HfCacheError):
        checks.hf_cache_root_from_env({})


def _make_hf_model(root: Path, *, allow_symlink: bool = True) -> tuple[Path, bool]:
    model = root / "models--k2-fsa--OmniVoice"
    snap = model / "snapshots" / "rev001"
    (model / "blobs").mkdir(parents=True, exist_ok=True)
    (model / "refs").mkdir(parents=True, exist_ok=True)
    snap.mkdir(parents=True, exist_ok=True)
    (model / "refs" / "main").write_text("rev001\n", encoding="utf-8")
    files = {
        "config.json": b'{"model_type": "omnivoice"}\n',
        "model.safetensors": b"weights-bytes" * 50,
        "tokenizer.json": b'{"version": "1"}\n',
        "tokenizer_config.json": b'{"tokenizer_class": "Qwen2Tokenizer"}\n',
        "chat_template.jinja": b"{{ messages }}\n",
        "audio_tokenizer/config.json": b'{"frame_rate": 25}\n',
    }
    symlink_works = False
    for index, (rel, content) in enumerate(files.items()):
        blob = model / "blobs" / f"blob{index}"
        blob.write_bytes(content)
        dest = snap / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        linked = False
        if allow_symlink:
            try:
                dest.symlink_to(Path("..", "..", "blobs", blob.name))
                linked = True
                symlink_works = True
            except (OSError, NotImplementedError):
                linked = False
        if not linked:
            dest.write_bytes(content)
    return model, symlink_works


def test_copy_hf_cache_model_idempotent_and_verified(tmp_path: Path) -> None:
    source_root = tmp_path / "source_hub"
    source, symlink_works = _make_hf_model(source_root)
    dest = tmp_path / "project_hub" / "models--k2-fsa--OmniVoice"
    source_manifest_before = models.tree_manifest(source)

    result = models.copy_hf_cache_model(source, dest)
    assert result.copied is True
    assert result.already_current is False
    assert result.files_verified == len(models.tree_manifest(dest))
    assert result.bytes_verified > 0
    assert result.snapshot_path == "snapshots/rev001"
    assert models.tree_manifest(dest) == source_manifest_before
    assert models.find_complete_snapshot(
        dest, models.HF_OMNIVOICE_REQUIRED_FILES, models.HF_OMNIVOICE_REQUIRED_DIRS
    )[0] is not None
    if symlink_works:
        assert (dest / "snapshots" / "rev001" / "config.json").is_symlink()
    assert models.tree_manifest(source) == source_manifest_before
    assert not list(dest.parent.glob("*.tmp-*"))

    again = models.copy_hf_cache_model(source, dest)
    assert again.copied is False and again.already_current is True
    assert again.files_verified == result.files_verified
    assert models.tree_manifest(dest) == source_manifest_before

    blob = next((dest / "blobs").iterdir())
    blob.write_bytes(b"corrupted")
    repaired = models.copy_hf_cache_model(source, dest)
    assert repaired.copied is True and repaired.already_current is False
    assert models.tree_manifest(dest) == source_manifest_before
    assert not list(dest.parent.glob("*.tmp-*"))


def test_copy_hf_cache_model_rejects_missing_files_and_external_symlink(tmp_path: Path) -> None:
    source, symlink_works = _make_hf_model(tmp_path / "source_hub")
    (source / "snapshots" / "rev001" / "model.safetensors").unlink()
    with pytest.raises(models.HfCacheError, match="incomplete"):
        models.copy_hf_cache_model(source, tmp_path / "dest_hub" / "models--k2-fsa--OmniVoice")
    assert not (tmp_path / "dest_hub" / "models--k2-fsa--OmniVoice").exists()

    if not symlink_works:
        pytest.skip("platform does not allow symlink creation")
    source2, _ = _make_hf_model(tmp_path / "source_hub2")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside-data", encoding="utf-8")
    link = source2 / "snapshots" / "rev001" / "config.json"
    link.unlink()
    link.symlink_to(outside)
    with pytest.raises(models.HfCacheError, match="symlink"):
        models.copy_hf_cache_model(source2, tmp_path / "dest_hub2" / "models--k2-fsa--OmniVoice")


def test_qwen_snapshot_requires_model_weights(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_dir = tmp_path / "models--Qwen--Qwen3-0.6B"
    snapshot = model_dir / "snapshots" / "rev1"
    (model_dir / "refs").mkdir(parents=True)
    snapshot.mkdir(parents=True)
    (model_dir / "refs" / "main").write_text("rev1\n", encoding="utf-8")
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (snapshot / name).write_text("{}", encoding="utf-8")
    assert "model.safetensors" in models.QWEN_REQUIRED_FILES
    found, missing, _ = models.find_complete_snapshot(model_dir, models.QWEN_REQUIRED_FILES, ())
    assert found is None
    assert any("model.safetensors" in item for item in missing)

    calls: list[dict[str, object]] = []

    def fake_snapshot_download(repo_id: str, **kwargs: object) -> str:
        calls.append({"repo_id": repo_id, **kwargs})
        return str(snapshot)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(snapshot_download=fake_snapshot_download),
    )
    with pytest.raises(models.HfCacheError, match="model.safetensors"):
        models.ensure_hf_snapshot("Qwen/Qwen3-0.6B", models.QWEN_REQUIRED_FILES)
    assert calls == [
        {"repo_id": "Qwen/Qwen3-0.6B", "local_files_only": True},
        {"repo_id": "Qwen/Qwen3-0.6B"},
    ]

    (snapshot / "model.safetensors").write_bytes(b"weights")
    found, missing, _ = models.find_complete_snapshot(model_dir, models.QWEN_REQUIRED_FILES, ())
    assert found == snapshot
    assert missing == []
    calls.clear()
    result = models.ensure_hf_snapshot("Qwen/Qwen3-0.6B", models.QWEN_REQUIRED_FILES)
    assert result["skipped"] is True
    assert calls == [{"repo_id": "Qwen/Qwen3-0.6B", "local_files_only": True}]


def test_hidden_cli_download_and_copy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = "/deploy/train-alt"
    layout = paths.server_layout(root)
    cache = Path(str(layout.hf_hub_cache))
    snapshot = cache / "models--Systran--faster-whisper-large-v3"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    monkeypatch.delenv("HF_HOME", raising=False)
    captured: dict[str, object] = {}

    def fake_download(repo_id: str, required_files: Sequence[str] = ()) -> dict[str, object]:
        captured["repo_id"] = repo_id
        captured["required"] = tuple(required_files)
        return {
            "repo_id": repo_id,
            "skipped": True,
            "bytes": 0,
            "path": str(snapshot),
            "required_files": list(required_files),
        }

    monkeypatch.setattr(models, "ensure_hf_snapshot", fake_download)
    rc = deploy.main([
        "_download-hf-repo", "--repo-id", "Systran/faster-whisper-large-v3",
        "--required-file", "model.bin", "--root", root,
    ])
    assert rc == 0
    out = capsys.readouterr().out.strip().splitlines()[-1]
    assert json.loads(out)["repo_id"] == "Systran/faster-whisper-large-v3"
    assert captured["required"] == ("model.bin",)

    monkeypatch.setattr(
        models,
        "ensure_hf_snapshot",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not download")),
    )
    rc = deploy.main([
        "_download-hf-repo", "--repo-id", "Systran/faster-whisper-large-v3", "--root", "/deploy/train-other",
    ])
    assert rc == 1
    assert "invalid HF download target" in capsys.readouterr().err

    source = tmp_path / ".cache" / "huggingface" / "hub" / "models--k2-fsa--OmniVoice"
    source.mkdir(parents=True)
    dest = "/deploy/train-alt/omnivoice/artifacts/cache/hf/hub/models--k2-fsa--OmniVoice"
    copy_calls: dict[str, object] = {}

    def fake_validate(dest_arg: str, *, root: str | object = paths.DEFAULT_ROOT) -> Path:
        copy_calls["dest"] = dest_arg
        copy_calls["root"] = str(root)
        return Path(dest_arg)

    def fake_copy(src: Path, dst: Path) -> models.HfCacheCopyResult:
        copy_calls["copy"] = (Path(src), Path(dst))
        return models.HfCacheCopyResult(
            copied=True, already_current=False, files_verified=2, bytes_verified=3, snapshot_path="snapshots/rev"
        )

    monkeypatch.setattr(checks, "validate_hf_cache_dest", fake_validate)
    monkeypatch.setattr(models, "copy_hf_cache_model", fake_copy)
    rc = deploy.main([
        "_copy-hf-cache", "--source", str(source), "--dest", dest,
        "--repo-id", "k2-fsa/OmniVoice", "--root", root,
    ])
    assert rc == 0
    assert copy_calls["root"] == root
    assert copy_calls["dest"] == dest
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["copied"] is True
    assert deploy.main(["_copy-hf-cache", "--source", "/x", "--dest", "/deploy/train/x", "--repo-id", "bad id"]) == 2


def test_cli_main_dry_run_and_write_dispatch(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[dict[str, object]] = []

    def fake_run_deploy(**kwargs: object) -> deploy.Report:
        calls.append(dict(kwargs))
        mode = "write" if kwargs["write"] else "dry-run"
        return deploy.Report(host=str(kwargs["host"]), root=str(kwargs["target"]), mode=mode,
                             steps=[deploy.Step("check", True, "ok")])

    monkeypatch.setattr(deploy, "run_deploy", fake_run_deploy)
    rc = deploy.main(["--host", "work-ai"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "deploy (dry-run)" in captured and "Result: OK" in captured
    assert calls[-1] == {"host": "work-ai", "target": "/deploy/train", "write": False}

    rc = deploy.main(["/srv/train", "--host", "work-ai", "--write"])
    assert rc == 0
    assert "deploy (write)" in capsys.readouterr().out
    assert calls[-1] == {"host": "work-ai", "target": "/srv/train", "write": True}

    # Invalid target/host fail before any remote call.
    monkeypatch.setattr(
        deploy, "run_deploy", lambda *, host, target, write: deploy.build_plan(host=host, target=target)
    )
    assert deploy.main(["/"]) == 2
    assert "ERROR:" in capsys.readouterr().err
    assert deploy.main(["/deploy/train", "--host", "bad host"]) == 2
    assert "ERROR:" in capsys.readouterr().err
