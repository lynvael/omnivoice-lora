"""Step execution: subprocess runner, stage records and quarantine-aware resume."""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mita.remote import common
from mita.remote.evaluation import generate, measure, metrics, validation
from mita.remote.evaluation import plan as eval_plan

Runner = Callable[[list[str], Path, dict[str, str], Path], tuple[int, float]]


def build_env(repo_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    python_paths = [str(repo_root), str(repo_root / "vendor" / "OmniVoice")]
    if env.get("PYTHONPATH"):
        python_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_HOME"] = str(repo_root / "artifacts" / "cache" / "hf")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    return env


def default_runner(cmd: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> tuple[int, float]:
    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    duration = time.time() - t0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        f"$ {' '.join(cmd)}\n"
        f"exit={proc.returncode} duration_s={duration:.2f}\n\n"
        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}\n",
        encoding="utf-8",
        newline="\n",
    )
    return proc.returncode, duration


def stage_result(
    status: str,
    *,
    duration: float | None = None,
    error: str | None = None,
    reason: str | None = None,
    command: list[str] | None = None,
    log: Path | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"status": status}
    if duration is not None:
        out["duration_s"] = round(duration, 2)
    if error:
        out["error"] = error
    if reason:
        out["reason"] = reason
    if command is not None:
        out["command"] = command
    if log is not None:
        out["log"] = str(log)
    return out


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def base_step_record(step_plan: eval_plan.StepPlan) -> dict[str, Any]:
    return {
        "step": step_plan.step,
        "variant": step_plan.variant,
        "checkpoint": str(step_plan.checkpoint.checkpoint),
        "checkpoint_status": step_plan.checkpoint.status,
        "checkpoint_reason": step_plan.checkpoint.reason,
        "stages": {"run_eval": {}, "measure": {}},
        "artifacts": {
            "audio_dir": str(step_plan.audio_dir),
            "result": str(step_plan.result_path),
            "measure_dir": str(step_plan.measure_dir),
        },
        "quarantined": [],
    }


def skipped_step(step_plan: eval_plan.StepPlan, reason: str) -> dict[str, Any]:
    record = base_step_record(step_plan)
    for name in ("run_eval", "measure"):
        record["stages"][name] = stage_result("skipped", reason=reason)
    record["metrics"] = metrics.collect_step_metrics(step_plan)
    return record


def _adapter_sha(checkpoint: Path, cache: dict[str, str]) -> str:
    key = str(checkpoint.resolve())
    if key not in cache:
        cache[key] = common.sha256_file(checkpoint / "adapter_model.safetensors")
    return cache[key]


def _quarantine(
    plan: eval_plan.EvalPlan,
    step_rec: dict[str, Any],
    target: Path,
    *,
    stage: str,
    step: int,
    reason: str,
    quarantine_log: list[dict[str, Any]],
) -> dict[str, Any]:
    entry = validation.quarantine_artifact(
        plan, target, stage=stage, step=step, reason=reason, quarantine_log=quarantine_log
    )
    step_rec["quarantined"].append(entry)
    return entry


def _run_stage_command(
    runner: Runner,
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
    *,
    label: str,
) -> tuple[int, float, str | None]:
    try:
        code, duration = runner(cmd, cwd, env, log_path)
        return code, duration, None
    except Exception as exc:  # noqa: BLE001 - runner failure is reported, not raised
        return 1, 0.0, _error_text(exc)


def _run_eval_stage(
    plan: eval_plan.EvalPlan,
    step_plan: eval_plan.StepPlan,
    step_rec: dict[str, Any],
    *,
    env: dict[str, str],
    runner: Runner,
    quarantine_log: list[dict[str, Any]],
    adapter_sha: str,
) -> dict[str, Any]:
    cmd = generate.build_run_eval_command(
        plan.repo_root,
        step_plan.variant,
        step_plan.checkpoint.checkpoint,
        step_plan.audio_root,
        step_plan.results_dir,
        plan.base_model,
    )
    stage: dict[str, Any] | None = None
    quarantined: list[dict[str, Any]] = []
    if step_plan.result_path.exists():
        problems = validation.validate_existing_result(plan, step_plan, adapter_sha)
        if not problems:
            stage = stage_result("reused", command=cmd, duration=0.0)
        else:
            reason = validation.result_partial_reason(step_plan.result_path) or "; ".join(problems[:3])
            quarantined.append(
                _quarantine(
                    plan, step_rec, step_plan.result_path,
                    stage="run_eval_result", step=step_plan.step, reason=reason, quarantine_log=quarantine_log,
                )
            )
    if stage is None:
        reuse_audio = False
        if step_plan.audio_dir.is_dir() and any(step_plan.audio_dir.iterdir()):
            audio_problems = validation.validate_existing_audio(plan, step_plan, adapter_sha)
            if not audio_problems:
                reuse_audio = True
            else:
                meta_path = step_plan.audio_dir / "generation_meta.json"
                if meta_path.is_file():
                    reason = validation.generation_meta_partial_reason(meta_path) or "; ".join(audio_problems[:3])
                else:
                    reason = "audio dir without generation_meta.json"
                quarantined.append(
                    _quarantine(
                        plan, step_rec, step_plan.audio_dir,
                        stage="audio_dir", step=step_plan.step, reason=reason, quarantine_log=quarantine_log,
                    )
                )
        cmd = generate.build_run_eval_command(
            plan.repo_root,
            step_plan.variant,
            step_plan.checkpoint.checkpoint,
            step_plan.audio_root,
            step_plan.results_dir,
            plan.base_model,
            reuse_audio=reuse_audio,
        )
        code, duration, runner_error = _run_stage_command(
            runner, cmd, plan.repo_root, env, step_plan.logs["run_eval"], label="run_eval"
        )
        if code != 0:
            stage = stage_result(
                "failed",
                duration=duration,
                error=runner_error or f"run_eval exited {code}",
                command=cmd,
                log=step_plan.logs["run_eval"],
            )
        else:
            post = validation.validate_existing_result(plan, step_plan, adapter_sha)
            if post:
                stage = stage_result(
                    "failed",
                    duration=duration,
                    error="run_eval exited 0 but outputs are invalid: " + "; ".join(post[:6]),
                    command=cmd,
                    log=step_plan.logs["run_eval"],
                )
            else:
                stage = stage_result("ok", duration=duration, command=cmd, log=step_plan.logs["run_eval"])
    if quarantined:
        stage["quarantined"] = list(quarantined)
    return stage


def _measure_stage(
    plan: eval_plan.EvalPlan,
    step_plan: eval_plan.StepPlan,
    step_rec: dict[str, Any],
    run_stage: dict[str, Any],
    *,
    env: dict[str, str],
    runner: Runner,
    quarantine_log: list[dict[str, Any]],
) -> dict[str, Any]:
    cmd = measure.build_measure_command(
        plan.repo_root, step_plan.audio_dir, step_plan.result_path, step_plan.measure_dir
    )
    if run_stage.get("status") not in ("ok", "reused") or not step_plan.result_path.is_file():
        return stage_result("skipped", reason="run_eval result unavailable", command=cmd)
    stage: dict[str, Any] | None = None
    quarantined: list[dict[str, Any]] = []
    if step_plan.measure_dir.exists():
        problems = validation.validate_existing_measure(
            plan,
            step_plan.measure_dir,
            step_plan.variant,
            result_path=step_plan.result_path,
            audio_dir=step_plan.audio_dir,
        )
        if not problems:
            stage = stage_result("reused", duration=0.0, command=cmd)
        else:
            reason = validation.measure_partial_reason(step_plan.measure_dir) or "; ".join(problems[:3])
            quarantined.append(
                _quarantine(
                    plan, step_rec, step_plan.measure_dir,
                    stage="measure", step=step_plan.step, reason=reason, quarantine_log=quarantine_log,
                )
            )
    if stage is None:
        code, duration, runner_error = _run_stage_command(
            runner, cmd, plan.repo_root, env, step_plan.logs["measure"], label="measure"
        )
        if code != 0:
            stage = stage_result(
                "failed",
                duration=duration,
                error=runner_error or f"extended measure exited {code}",
                command=cmd,
                log=step_plan.logs["measure"],
            )
        else:
            problems = validation.validate_existing_measure(
                plan,
                step_plan.measure_dir,
                step_plan.variant,
                result_path=step_plan.result_path,
                audio_dir=step_plan.audio_dir,
            )
            if problems:
                stage = stage_result(
                    "failed",
                    duration=duration,
                    error="extended measure exited 0 but outputs are invalid: " + "; ".join(problems[:6]),
                    command=cmd,
                    log=step_plan.logs["measure"],
                )
            else:
                stage = stage_result("ok", duration=duration, command=cmd, log=step_plan.logs["measure"])
    if quarantined:
        stage["quarantined"] = list(quarantined)
    return stage


def execute_step(
    plan: eval_plan.EvalPlan,
    step_plan: eval_plan.StepPlan,
    *,
    env: dict[str, str],
    runner: Runner,
    quarantine_log: list[dict[str, Any]],
    adapter_sha_cache: dict[str, str],
) -> dict[str, Any]:
    step_rec = base_step_record(step_plan)
    if step_plan.checkpoint.status != "complete":
        reason = f"checkpoint {step_plan.checkpoint.status}: {step_plan.checkpoint.reason}"
        for name in ("run_eval", "measure"):
            step_rec["stages"][name] = stage_result("skipped", reason=reason)
        step_rec["metrics"] = metrics.collect_step_metrics(step_plan)
        return step_rec
    adapter_sha = _adapter_sha(step_plan.checkpoint.checkpoint, adapter_sha_cache)
    run_stage = _run_eval_stage(
        plan,
        step_plan,
        step_rec,
        env=env,
        runner=runner,
        quarantine_log=quarantine_log,
        adapter_sha=adapter_sha,
    )
    step_rec["stages"]["run_eval"] = run_stage
    step_rec["stages"]["measure"] = _measure_stage(
        plan,
        step_plan,
        step_rec,
        run_stage,
        env=env,
        runner=runner,
        quarantine_log=quarantine_log,
    )
    step_rec["metrics"] = metrics.collect_step_metrics(step_plan)
    return step_rec
