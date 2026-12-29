"""Evaluation plan and run-input loading from experiment metadata (stdlib only)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mita.remote import checkpoints, common, paths
from mita.remote.common import RemoteError
from mita.remote.evaluation import protocol


@dataclass
class CheckpointPlan:
    step: int
    checkpoint: Path
    status: str
    reason: str | None = None


@dataclass
class StepPlan:
    step: int
    checkpoint: CheckpointPlan
    variant: str
    audio_root: Path
    audio_dir: Path
    results_dir: Path
    result_path: Path
    measure_dir: Path
    logs: dict[str, Path]


@dataclass
class EvalPlan:
    repo_root: Path
    run_id: str
    steps: tuple[int, ...]
    eval_base: Path
    report_dir: Path
    experiment_dir: Path
    phrases: Path
    phrases_ids: tuple[str, ...]
    phrases_sha256: str
    refs: Path
    manifest: Path
    data_audio_root: Path
    speaker_dir: Path
    nisqa_dir: Path
    base_model: str
    base_model_source: str
    interpreters: dict[str, str]
    steps_plan: list[StepPlan]
    preflight: dict[str, Any]


@dataclass
class RunInputs:
    experiment_dir: Path
    run_doc: dict[str, Any]
    config_doc: dict[str, Any]
    train_result: dict[str, Any]
    steps: int
    save_steps: int
    train_dir: Path
    expected_steps: tuple[int, ...]
    checkpoints: list[CheckpointPlan]


def _read_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise RemoteError(f"{label} not found: {path}")
    doc = common.read_json(path)
    if not isinstance(doc, dict):
        raise RemoteError(f"{label} is not a JSON object: {path}")
    return doc


def _positive_int(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise RemoteError(f"{label} must be a positive integer, got {value!r}")
    return value


def _checkpoint_plans(train_dir: Path, expected_steps: tuple[int, ...]) -> list[CheckpointPlan]:
    result: list[CheckpointPlan] = []
    for step in expected_steps:
        ckpt = train_dir / f"checkpoint-{step}"
        if not ckpt.is_dir():
            result.append(CheckpointPlan(step, ckpt, "missing", "checkpoint directory not found"))
            continue
        problem = checkpoints.checkpoint_problem(ckpt)
        if problem is not None:
            result.append(CheckpointPlan(step, ckpt, "incomplete", problem))
        else:
            result.append(CheckpointPlan(step, ckpt, "complete"))
    return result


def read_run_inputs(repo_root: Path, run_id: str) -> RunInputs:
    experiment_dir = repo_root / "artifacts" / "runs" / "experiments" / run_id
    run_doc = _read_object(experiment_dir / paths.RUN_JSON, "run metadata")
    recorded = run_doc.get("run_id")
    if recorded is not None and recorded != run_id:
        raise RemoteError(f"run metadata run_id {recorded!r} != {run_id!r}")
    config_doc = _read_object(experiment_dir / paths.CONFIG_JSON, "training config")
    steps = _positive_int(config_doc.get("steps"), "config steps")
    save_steps = _positive_int(config_doc.get("save_steps"), "config save_steps")
    train_result = _read_object(experiment_dir / paths.TRAIN_RESULT_JSON, "train result")
    status = train_result.get("status")
    if status != "ok":
        detail = train_result.get("error")
        suffix = f": {detail}" if detail else ""
        raise RemoteError(
            f"training did not complete successfully: {paths.TRAIN_RESULT_JSON} status={status!r}{suffix}"
        )
    expected = tuple(checkpoints.expected_checkpoint_steps(steps, save_steps))
    train_dir = repo_root / "artifacts" / "runs" / "train" / run_id
    return RunInputs(
        experiment_dir=experiment_dir,
        run_doc=run_doc,
        config_doc=config_doc,
        train_result=train_result,
        steps=steps,
        save_steps=save_steps,
        train_dir=train_dir,
        expected_steps=expected,
        checkpoints=_checkpoint_plans(train_dir, expected),
    )


def checkpoint_problems(plan: EvalPlan) -> list[str]:
    problems: list[str] = []
    for step_plan in plan.steps_plan:
        info = step_plan.checkpoint
        if info.status != "complete":
            reason = f" ({info.reason})" if info.reason else ""
            problems.append(f"step {info.step}: checkpoint {info.status}{reason}")
    return problems


def build_plan(repo_root: Path, run_id: str) -> EvalPlan:
    paths.validate_run_id(run_id)
    root = Path(repo_root).resolve()
    if not root.is_dir():
        raise RemoteError(f"repo root not found: {root}")
    inputs = read_run_inputs(root, run_id)
    phrases_ids, phrases_sha = protocol.load_frozen_phrases(root)
    refs = root / "eval" / "sim_refs.json"
    manifest = root.joinpath(*protocol.MANIFEST_REL)
    data_audio_root = root.joinpath(*protocol.DATA_AUDIO_REL)
    speaker_dir = root.joinpath(*protocol.SPEAKER_DIR_REL)
    nisqa_dir = root.joinpath(*protocol.NISQA_DIR_REL)
    base_model, base_source = protocol.resolve_hf_snapshot(root)
    eval_base = root / "artifacts" / "runs" / "eval" / run_id
    report_dir = inputs.experiment_dir / "report"
    preflight = protocol.check_eval_preflight(
        root,
        refs=refs,
        phrases=root / "eval" / "phrases.jsonl",
        frozen=root / "eval" / "frozen.json",
        manifest=manifest,
        data_audio_root=data_audio_root,
        speaker_dir=speaker_dir,
        nisqa_dir=nisqa_dir,
        base_model_source=base_source,
        train_run_dir=inputs.train_dir,
    )
    audio_root = eval_base / "run_eval" / "audio"
    results_dir = eval_base / "run_eval" / "results"
    logs_dir = eval_base / "logs"
    step_plans: list[StepPlan] = []
    for ckpt in inputs.checkpoints:
        variant = protocol.variant_for(run_id, ckpt.step)
        step_plans.append(
            StepPlan(
                step=ckpt.step,
                checkpoint=ckpt,
                variant=variant,
                audio_root=audio_root,
                audio_dir=audio_root / variant,
                results_dir=results_dir,
                result_path=results_dir / f"{variant}.json",
                measure_dir=eval_base / "measure" / f"s{ckpt.step}",
                logs={
                    "run_eval": logs_dir / f"run_eval_s{ckpt.step}.log",
                    "measure": logs_dir / f"measure_s{ckpt.step}.log",
                },
            )
        )
    return EvalPlan(
        repo_root=root,
        run_id=run_id,
        steps=inputs.expected_steps,
        eval_base=eval_base,
        report_dir=report_dir,
        experiment_dir=inputs.experiment_dir,
        phrases=root / "eval" / "phrases.jsonl",
        phrases_ids=phrases_ids,
        phrases_sha256=phrases_sha,
        refs=refs,
        manifest=manifest,
        data_audio_root=data_audio_root,
        speaker_dir=speaker_dir,
        nisqa_dir=nisqa_dir,
        base_model=base_model,
        base_model_source=base_source,
        interpreters={
            "vendor_python": str(protocol.vendor_python(root)),
            "eval_v2_python": str(protocol.eval_v2_python(root)),
            "project_python": str(protocol.project_python(root)),
            "run_eval": str(protocol.vendor_python(root)),
            "extended_measure": str(protocol.eval_v2_python(root)),
        },
        steps_plan=step_plans,
        preflight=preflight,
    )


def plan_to_dict(plan: EvalPlan) -> dict[str, Any]:
    return {
        "run_id": plan.run_id,
        "repo_root": str(plan.repo_root),
        "steps": list(plan.steps),
        "eval_base": str(plan.eval_base),
        "report_dir": str(plan.report_dir),
        "experiment_dir": str(plan.experiment_dir),
        "phrases": str(plan.phrases),
        "phrases_ids": list(plan.phrases_ids),
        "phrases_sha256": plan.phrases_sha256,
        "refs": str(plan.refs),
        "manifest": str(plan.manifest),
        "data_audio_root": str(plan.data_audio_root),
        "speaker_dir": str(plan.speaker_dir),
        "nisqa_dir": str(plan.nisqa_dir),
        "base_model": plan.base_model,
        "base_model_source": plan.base_model_source,
        "interpreters": plan.interpreters,
        "preflight": plan.preflight,
        "paths": {
            "eval_base": str(plan.eval_base),
            "run_eval_audio_root": str(plan.eval_base / "run_eval" / "audio"),
            "run_eval_results_dir": str(plan.eval_base / "run_eval" / "results"),
            "measure_root": str(plan.eval_base / "measure"),
            "logs_root": str(plan.eval_base / "logs"),
            "quarantine_root": str(plan.eval_base / "quarantine"),
            "report_dir": str(plan.report_dir),
            "eval_result": str(plan.experiment_dir / paths.EVAL_RESULT_JSON),
            "eval_log": str(plan.repo_root / "artifacts" / "logs" / plan.run_id / "eval.log"),
        },
        "steps_plan": [
            {
                "step": sp.step,
                "variant": sp.variant,
                "checkpoint": str(sp.checkpoint.checkpoint),
                "checkpoint_status": sp.checkpoint.status,
                "checkpoint_reason": sp.checkpoint.reason,
                "audio_root": str(sp.audio_root),
                "audio_dir": str(sp.audio_dir),
                "results_dir": str(sp.results_dir),
                "result_path": str(sp.result_path),
                "measure_dir": str(sp.measure_dir),
                "logs": {k: str(v) for k, v in sp.logs.items()},
            }
            for sp in plan.steps_plan
        ],
    }
