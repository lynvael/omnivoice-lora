"""Report generation: summary.json, report.md and checkpoints.csv (no comparisons/deltas)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from mita.remote import common
from mita.remote.evaluation import plan as eval_plan
from mita.remote.evaluation import protocol


def build_summary(
    plan: eval_plan.EvalPlan,
    created: str,
    steps_out: list[dict[str, Any]],
    failures: list[str],
    quarantine_log: list[dict[str, Any]],
) -> dict[str, Any]:
    overall = "ok" if not failures else "failed"
    return {
        "schema_version": protocol.SCHEMA_VERSION,
        "kind": protocol.SUITE_KIND,
        "created": created,
        "run_id": plan.run_id,
        "overall_status": overall,
        "exit_code": 0 if overall == "ok" else 1,
        "protocol": {
            **protocol.PROTOCOL,
            "phrases": "eval/phrases.jsonl",
            "phrases_sha256": plan.phrases_sha256,
        },
        "base_model": plan.base_model,
        "base_model_source": plan.base_model_source,
        "inputs": {
            "repo_root": str(plan.repo_root),
            "phrases": str(plan.phrases),
            "phrases_ids": list(plan.phrases_ids),
            "refs": str(plan.refs),
            "manifest": str(plan.manifest),
            "data_audio_root": str(plan.data_audio_root),
            "speaker_dir": str(plan.speaker_dir),
            "nisqa_dir": str(plan.nisqa_dir),
            "interpreters": plan.interpreters,
            "preflight": plan.preflight,
        },
        "preflight": plan.preflight,
        "paths": {
            "eval_base": str(plan.eval_base),
            "run_eval_audio_root": str(plan.eval_base / "run_eval" / "audio"),
            "run_eval_results_dir": str(plan.eval_base / "run_eval" / "results"),
            "measure_root": str(plan.eval_base / "measure"),
            "logs_root": str(plan.eval_base / "logs"),
            "quarantine_root": str(plan.eval_base / "quarantine"),
            "report_dir": str(plan.report_dir),
        },
        "steps": steps_out,
        "quarantine": quarantine_log,
        "failures": failures,
        "artifacts": {
            "result_json": {str(s["step"]): s["artifacts"]["result"] for s in steps_out},
            "measure_dir": {str(s["step"]): s["artifacts"]["measure_dir"] for s in steps_out},
        },
    }


def collect_failures(steps_out: list[dict[str, Any]]) -> list[str]:
    failures: list[str] = []
    for step_rec in steps_out:
        step = step_rec["step"]
        if step_rec["checkpoint_status"] != "complete":
            reason = f" ({step_rec['checkpoint_reason']})" if step_rec.get("checkpoint_reason") else ""
            failures.append(f"step {step}: checkpoint {step_rec['checkpoint_status']}{reason}")
        for stage in ("run_eval", "measure"):
            info = step_rec["stages"].get(stage) or {}
            if info.get("status") == "failed":
                failures.append(f"step {step}: {stage} failed: {info.get('error', 'unknown error')}")
    return failures


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _stage_cell(info: dict[str, Any]) -> str:
    if not info:
        return ""
    status = str(info.get("status", ""))
    if not status:
        return ""
    duration = info.get("duration_s")
    if isinstance(duration, (int, float)):
        return f"{status} ({duration:.1f}s)"
    reason = info.get("reason")
    if reason and status == "skipped":
        return f"{status}: {reason}"
    if info.get("error") and status == "failed":
        return f"{status}: {info['error']}"
    return status


def _checkpoint_cell(step_rec: dict[str, Any]) -> str:
    status = str(step_rec.get("checkpoint_status") or "")
    reason = step_rec.get("checkpoint_reason")
    return f"{status}: {reason}" if reason and status != "complete" else status


def _errors_cell(step_rec: dict[str, Any]) -> str:
    parts: list[str] = []
    for name in ("run_eval", "measure"):
        info = step_rec.get("stages", {}).get(name) or {}
        if info.get("error"):
            parts.append(f"{name}: {info['error']}")
    return "; ".join(parts).replace("|", "/").replace("\n", " ")


def render_report_md(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# Remote eval — {summary['run_id']}")
    lines.append("")
    lines.append(f"- Generated (UTC): {summary['created']}")
    lines.append(f"- Status: `{summary['overall_status']}`")
    proto = summary["protocol"]
    lines.append(
        f"- Protocol: instruct `{proto['instruct']}`, language `{proto['language']}` "
        f"({proto['language_note']}), num_step {proto['num_step']}, guidance_scale {proto['guidance_scale']}, "
        f"t_shift {proto['t_shift']}, seed {proto['seed']}, phrases {proto['n_phrases']} "
        f"(`eval/phrases.jsonl`, sha256 `{proto.get('phrases_sha256')}`)"
    )
    lines.append(f"- Base model: `{summary.get('base_model')}` ({summary.get('base_model_source')})")
    lines.append("- Missing values are empty cells, never invented numbers.")
    preflight = summary.get("preflight") or {}
    lines.append(f"- Preflight: `{'ok' if preflight.get('ok') else 'failed'}`")
    for problem in preflight.get("problems") or []:
        lines.append(f"  - preflight problem: {problem}")
    lines.append("")
    lines.append("## Per-step results")
    lines.append("")
    lines.append(
        "| step | WER % | SIM best | SIM centroid | NISQA MOS | F0 median Hz | "
        "speaker_drift_min_to_full_cos | run_eval | measure | checkpoint | errors |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for step_rec in summary.get("steps") or []:
        m = step_rec.get("metrics") or {}
        stages = step_rec.get("stages") or {}
        lines.append(
            "| {step} | {wer} | {sim_b} | {sim_c} | {nisqa} | {f0} | {spk} "
            "| {re} | {me} | {ckpt} | {errors} |".format(
                step=step_rec["step"],
                wer=_fmt(m.get("wer_pct"), 2),
                sim_b=_fmt(m.get("sim_best"), 4),
                sim_c=_fmt(m.get("sim_centroid"), 4),
                nisqa=_fmt(m.get("nisqa_mos"), 4),
                f0=_fmt(m.get("f0_median_hz"), 2),
                spk=_fmt(m.get("speaker_drift_min_to_full_cos"), 4),
                re=_stage_cell(stages.get("run_eval") or {}).replace("|", "/"),
                me=_stage_cell(stages.get("measure") or {}).replace("|", "/"),
                ckpt=_checkpoint_cell(step_rec).replace("|", "/"),
                errors=_errors_cell(step_rec),
            )
        )
    lines.append("")
    lines.append(
        "Metric sources: WER/SIM from `measure` (fallback `run_eval`), audio metrics from "
        "`measurements.jsonl` aggregates in `measure/run.json`. No cross-run or within-run "
        "comparisons are computed on the server; compare metrics locally."
    )
    lines.append("")
    lines.append("## Inputs")
    lines.append("")
    inputs = summary.get("inputs") or {}
    for key in ("phrases", "refs", "manifest", "data_audio_root", "speaker_dir", "nisqa_dir"):
        if inputs.get(key):
            lines.append(f"- {key}: `{inputs[key]}`")
    interpreters = inputs.get("interpreters") or {}
    if interpreters:
        lines.append(f"- interpreters: `{json.dumps(interpreters, ensure_ascii=False)}`")
    lines.append("")
    lines.append("## Failures and skipped stages")
    lines.append("")
    failures = summary.get("failures") or []
    if failures:
        for item in failures:
            lines.append(f"- FAIL: {item}")
    else:
        lines.append("- No failures.")
    for step_rec in summary.get("steps") or []:
        for stage_name, info in (step_rec.get("stages") or {}).items():
            if info.get("status") == "skipped":
                lines.append(f"- step {step_rec['step']} {stage_name}: {info.get('reason', 'skipped')}")
    lines.append("")
    quarantine = summary.get("quarantine") or []
    if quarantine:
        lines.append("## Quarantine")
        lines.append("")
        for item in quarantine:
            lines.append(
                f"- step {item.get('step')} {item.get('stage')}: `{item.get('path')}` -> "
                f"`{item.get('quarantined_to')}` ({item.get('reason')})"
            )
        lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    paths_info = summary.get("paths") or {}
    for key in (
        "eval_base",
        "run_eval_audio_root",
        "run_eval_results_dir",
        "measure_root",
        "logs_root",
        "quarantine_root",
        "report_dir",
    ):
        if key in paths_info:
            lines.append(f"- {key}: `{paths_info.get(key)}`")
    report = summary.get("report") or {}
    if report:
        lines.append(f"- report.md: `{report.get('report_md')}`")
        lines.append(f"- summary.json: `{report.get('summary_json')}`")
        lines.append(f"- checkpoints.csv: `{report.get('checkpoints_csv')}`")
    lines.append("")
    return "\n".join(lines)


def _csv_num(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{value:.6f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)
    return str(value)


def render_checkpoints_csv(summary: dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "step",
            "checkpoint_status",
            "run_eval_status",
            "measure_status",
            "wer_pct",
            "sim_best",
            "sim_centroid",
            "nisqa_mos",
            "f0_median_hz",
            "speaker_drift_min_to_full_cos",
            "duration_run_eval_s",
            "duration_measure_s",
            "error",
        ]
    )
    for step_rec in summary.get("steps") or []:
        m = step_rec.get("metrics") or {}
        stages = step_rec.get("stages") or {}
        errors: list[str] = []
        if step_rec.get("checkpoint_status") != "complete" and step_rec.get("checkpoint_reason"):
            errors.append(f"checkpoint: {step_rec['checkpoint_reason']}")
        for name in ("run_eval", "measure"):
            info = stages.get(name) or {}
            if info.get("error"):
                errors.append(f"{name}: {info['error']}")
        run_stage = stages.get("run_eval") or {}
        measure_stage = stages.get("measure") or {}
        writer.writerow(
            [
                step_rec["step"],
                step_rec.get("checkpoint_status", ""),
                run_stage.get("status", ""),
                measure_stage.get("status", ""),
                _csv_num(m.get("wer_pct")),
                _csv_num(m.get("sim_best")),
                _csv_num(m.get("sim_centroid")),
                _csv_num(m.get("nisqa_mos")),
                _csv_num(m.get("f0_median_hz")),
                _csv_num(m.get("speaker_drift_min_to_full_cos")),
                _csv_num(run_stage.get("duration_s")),
                _csv_num(measure_stage.get("duration_s")),
                "; ".join(errors),
            ]
        )
    return buf.getvalue()


def _report_files(report_dir: Path) -> dict[str, str]:
    return {
        "report_dir": str(report_dir),
        "report_md": str(report_dir / "report.md"),
        "summary_json": str(report_dir / "summary.json"),
        "checkpoints_csv": str(report_dir / "checkpoints.csv"),
    }


def write_report(plan: eval_plan.EvalPlan, summary: dict[str, Any]) -> dict[str, str]:
    report_dir = plan.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    summary["report"] = _report_files(report_dir)
    (report_dir / "report.md").write_text(render_report_md(summary), encoding="utf-8", newline="\n")
    (report_dir / "checkpoints.csv").write_text(
        render_checkpoints_csv(summary), encoding="utf-8", newline="\n"
    )
    common.atomic_write_json(report_dir / "summary.json", summary)
    return dict(summary["report"])


def minimal_summary(repo_root: Path, run_id: str, error: str) -> dict[str, Any]:
    report_dir = repo_root / "artifacts" / "runs" / "experiments" / run_id / "report"
    return {
        "schema_version": protocol.SCHEMA_VERSION,
        "kind": protocol.SUITE_KIND,
        "created": common.now_utc(),
        "run_id": run_id,
        "overall_status": "failed",
        "exit_code": 1,
        "protocol": {**protocol.PROTOCOL, "phrases": "eval/phrases.jsonl", "phrases_sha256": None},
        "base_model": protocol.MODEL_NAME,
        "base_model_source": None,
        "inputs": {"repo_root": str(repo_root)},
        "preflight": {"ok": False, "problems": [error]},
        "paths": {"report_dir": str(report_dir)},
        "steps": [],
        "quarantine": [],
        "failures": [error],
        "artifacts": {},
        "report": _report_files(report_dir),
    }


def write_minimal_report(repo_root: Path, run_id: str, summary: dict[str, Any]) -> dict[str, str]:
    report_dir = repo_root / "artifacts" / "runs" / "experiments" / run_id / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    summary["report"] = _report_files(report_dir)
    (report_dir / "report.md").write_text(render_report_md(summary), encoding="utf-8", newline="\n")
    (report_dir / "checkpoints.csv").write_text(
        render_checkpoints_csv(summary), encoding="utf-8", newline="\n"
    )
    common.atomic_write_json(report_dir / "summary.json", summary)
    return dict(summary["report"])
