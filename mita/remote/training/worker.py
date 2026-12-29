"""Training execution core: locks are held by the caller; spawns accelerate and monitors disk."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from mita.remote import checkpoints, common, paths, transport
from mita.remote.run_paths import run_paths
from mita.remote.training import disk
from mita.remote.training.prepared import checkpoint_records, validate_prepared

POLL_SECONDS = 2.0
SCAN_INTERVAL_SECONDS = 5.0
CHILD_STOP_GRACE_SECONDS = 20.0
STOP_SIGNAL = int(getattr(signal, "SIGTERM", 15))
KILL_SIGNAL = int(getattr(signal, "SIGKILL", 9))


def build_train_argv(
    repo_root: str | Path,
    *,
    config_path: str | Path,
    data_config_path: str | Path,
    train_dir: str | Path,
) -> list[str]:
    accelerate = Path(repo_root) / "vendor" / "OmniVoice" / ".venv" / "bin" / "accelerate"
    return [
        str(accelerate),
        "launch",
        "--num_processes",
        "1",
        "-m",
        "mita.train.train_entry",
        "--train_config",
        str(config_path),
        "--data_config",
        str(data_config_path),
        "--output_dir",
        str(train_dir),
    ]


def worker_env(repo_root: str | Path) -> dict[str, str]:
    root = Path(repo_root)
    env = dict(os.environ)
    try:
        server_root = paths.PurePosixPath(root.as_posix()).parent
        env.update(transport.isolation_env(paths.server_layout(server_root)))
    except paths.PathError:
        pass
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([str(root), str(root / "vendor" / "OmniVoice"), existing]).rstrip(
        os.pathsep
    )
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    return env


class ChildHandle:
    def __init__(self, pid: int, pgid: int, process: Any) -> None:
        self.pid = pid
        self.pgid = pgid
        self._process = process

    def poll(self) -> int | None:
        return self._process.poll()

    def signal_group(self, sig: int) -> None:
        try:
            if hasattr(os, "killpg"):
                os.killpg(self.pgid, sig)
            else:
                self._process.send_signal(sig)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                self._process.send_signal(sig)
            except (ProcessLookupError, OSError):
                pass


class ProcessSpawner:
    def start(self, argv: list[str], *, cwd: Path, env: dict[str, str]) -> ChildHandle:
        process = subprocess.Popen(
            [str(item) for item in argv],
            cwd=str(cwd),
            env=dict(env),
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            shell=False,
        )
        pgid = process.pid
        if hasattr(os, "getpgid"):
            try:
                pgid = os.getpgid(process.pid)
            except OSError:
                pgid = process.pid
        return ChildHandle(process.pid, pgid, process)


def stop_child(child: Any, *, clock: Any, sleep: Any, grace: float) -> bool:
    if child.poll() is not None:
        return True
    child.signal_group(STOP_SIGNAL)
    deadline = clock() + grace
    while clock() < deadline:
        if child.poll() is not None:
            return True
        sleep(0.25)
    if child.poll() is None:
        child.signal_group(KILL_SIGNAL)
        kill_deadline = clock() + 5.0
        while clock() < kill_deadline:
            if child.poll() is not None:
                return True
            sleep(0.2)
    return child.poll() is not None


def result_doc(
    status: str,
    exit_code: int | None,
    started_at: str,
    finished_at: str,
    checkpoints_list: list[dict[str, Any]],
    expected_steps: list[int],
    error: str | None,
    problems: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "exit_code": exit_code,
        "started_at": started_at,
        "finished_at": finished_at,
        "checkpoints": checkpoints_list,
        "expected_steps": expected_steps,
        "problems": problems or [],
        "error": error,
    }


def _disk_check(train_dir: Path, expected: list[int], repo_root: Path, disk_free: Any) -> dict[str, Any]:
    ckpts = checkpoints.discover_checkpoints(train_dir)
    complete = [item for item in ckpts if item["complete"]]
    checkpoint_bytes = sum(int(item["bytes"]) for item in complete)
    free = int(disk_free(repo_root))
    return disk.disk_guard_decision(free, checkpoint_bytes, len(complete), len(expected))


def _install_signal_handlers(state: dict[str, Any]) -> list[tuple[int, Any]]:
    def handler(signum: int, _frame: Any) -> None:
        state["stop"] = True
        state["reason"] = "user_stop"

    saved: list[tuple[int, Any]] = []
    for name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            previous = signal.getsignal(sig)
            signal.signal(sig, handler)
            saved.append((sig, previous))
        except (ValueError, OSError):
            pass
    return saved


def execute_training(
    repo_root: str | Path,
    run_id: str,
    *,
    env: dict[str, str] | None = None,
    spawner: Any = None,
    disk_free: Any = None,
    clock: Any = time.monotonic,
    sleep: Any = time.sleep,
    poll_interval: float = POLL_SECONDS,
    scan_interval: float = SCAN_INTERVAL_SECONDS,
    disk_interval: float = disk.DISK_POLL_SECONDS,
    child_stop_grace: float = CHILD_STOP_GRACE_SECONDS,
    stop_event: Any = None,
    install_signals: bool = True,
) -> dict[str, Any]:
    repo = Path(repo_root)
    started_at = common.now_utc()
    rp = run_paths(repo, run_id)
    run_doc, problem = validate_prepared(repo, run_id)
    if problem is not None or run_doc is None:
        return result_doc("error", None, started_at, common.now_utc(), [], [], problem or "prepare invalid")
    steps = int(run_doc["steps"])
    save_steps = int(run_doc["save_steps"])
    logging_steps = int(run_doc["logging_steps"])
    expected = checkpoints.expected_checkpoint_steps(steps, save_steps)
    if not rp.train.is_dir():
        return result_doc("error", None, started_at, common.now_utc(), [], expected, f"train dir missing: {rp.train}")
    if any(rp.train.iterdir()):
        return result_doc(
            "error", None, started_at, common.now_utc(), [], expected, f"train output dir is not empty: {rp.train}"
        )
    argv = build_train_argv(
        repo,
        config_path=rp.config_json,
        data_config_path=rp.data_config_json,
        train_dir=rp.train,
    )
    run_env = env if env is not None else worker_env(repo)
    active_spawner = spawner if spawner is not None else ProcessSpawner()
    free_fn = disk_free if disk_free is not None else disk.disk_free_bytes
    signal_state: dict[str, Any] = {"stop": False, "reason": None}
    saved_handlers: list[tuple[int, Any]] = []
    try:
        child = active_spawner.start(argv, cwd=repo, env=run_env)
    except Exception as exc:
        return result_doc("error", None, started_at, common.now_utc(), [], expected, f"cannot start trainer: {exc}")
    if install_signals:
        saved_handlers = _install_signal_handlers(signal_state)
    observed_steps: set[int] = set()
    last_scan = float("-inf")
    last_disk = float("-inf")
    stop_reason: str | None = None
    rc: int | None = None
    try:
        while True:
            rc = child.poll()
            if rc is not None:
                break
            if signal_state["stop"] or (stop_event is not None and stop_event.is_set()):
                stop_reason = signal_state["reason"] or "user_stop"
                break
            now = clock()
            if now - last_scan >= scan_interval:
                last_scan = now
                ckpts = checkpoints.discover_checkpoints(rp.train)
                complete = {item["step"] for item in ckpts if item["complete"]}
                new_steps = complete - observed_steps
                if new_steps:
                    observed_steps.update(new_steps)
                    last_disk = float("-inf")
            if now - last_disk >= disk_interval:
                last_disk = now
                decision = _disk_check(rp.train, expected, repo, free_fn)
                if not decision["ok"]:
                    stop_reason = "disk_guard"
                    break
            sleep(poll_interval)
        if stop_reason is not None:
            stop_child(child, clock=clock, sleep=sleep, grace=child_stop_grace)
            records = checkpoint_records(repo, rp.train)
            return result_doc(
                "error",
                child.poll(),
                started_at,
                common.now_utc(),
                records,
                expected,
                stop_reason,
                [stop_reason],
            )
    except BaseException:
        stop_child(child, clock=clock, sleep=sleep, grace=child_stop_grace)
        raise
    finally:
        for sig, previous in saved_handlers:
            try:
                signal.signal(sig, previous)
            except (ValueError, OSError):
                pass

    log_path = rp.logs / "train.log"
    log_text = ""
    if log_path.is_file():
        try:
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            log_text = ""
    evidence = checkpoints.verify_training_completion(
        rp.train,
        steps=steps,
        save_steps=save_steps,
        logging_steps=logging_steps,
        log_text=log_text,
        exit_code=int(rc if rc is not None else -1),
    )
    records = checkpoint_records(repo, rp.train)
    problems = list(evidence["problems"])
    if rc == 0 and evidence["ok"]:
        return result_doc("ok", 0, started_at, common.now_utc(), records, expected, None, [])
    if not problems:
        problems.append(f"trainer exited with {rc}")
    return result_doc(
        "failed",
        rc,
        started_at,
        common.now_utc(),
        records,
        expected,
        "; ".join(problems),
        problems,
    )
