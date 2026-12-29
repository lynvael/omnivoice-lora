"""Read-only metric extraction from run_eval results and measure outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mita.remote.evaluation import protocol


def _num(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def read_result_metrics(result_path: Path) -> dict[str, Any]:
    if not result_path.is_file():
        return {}
    doc = _read_json(result_path)
    if not isinstance(doc, dict):
        return {}
    wer = doc.get("wer") if isinstance(doc.get("wer"), dict) else {}
    sim = doc.get("sim") if isinstance(doc.get("sim"), dict) else {}
    return {
        "wer_pct": _num(wer.get("wer_pct")),
        "wer_verdict": doc.get("wer_verdict"),
        "sim_best": _num(sim.get("sim_best_mean")),
        "sim_centroid": _num(sim.get("sim_centroid_mean")),
        "flags": doc.get("flags") if isinstance(doc.get("flags"), list) else [],
    }


def read_measure_metrics(measure_dir: Path) -> dict[str, Any]:
    run_json = measure_dir / "run.json"
    if not run_json.is_file():
        return {}
    doc = _read_json(run_json)
    if not isinstance(doc, dict) or doc.get("kind") != "eval_extended_measure":
        return {}
    summary = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    wer = summary.get("wer") if isinstance(summary.get("wer"), dict) else {}
    sim = summary.get("sim") if isinstance(summary.get("sim"), dict) else {}
    audio = summary.get("audio") if isinstance(summary.get("audio"), dict) else {}
    metrics = audio.get("metrics") if isinstance(audio.get("metrics"), dict) else {}

    def stat_mean(key: str) -> float | None:
        block = metrics.get(key)
        if not isinstance(block, dict):
            return None
        value = block.get("mean")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value
        return None

    cer = summary.get("cer") if isinstance(summary.get("cer"), dict) else {}
    return {
        "wer_pct": _num(wer.get("micro_pct")),
        "cer_pct": _num(cer.get("micro_pct")),
        "sim_best": _num(sim.get("best_mean")),
        "sim_centroid": _num(sim.get("centroid_mean")),
        "nisqa_mos": stat_mean("nisqa_mos"),
        "f0_median_hz": stat_mean("f0_median_hz"),
        "speaker_drift_min_to_full_cos": stat_mean("speaker_drift_min_to_full_cos"),
        "speaker_drift_mean_adjacent_cos": stat_mean("speaker_drift_mean_adjacent_cos"),
        "duration_s": stat_mean("duration_s"),
        "audio_errors_by_kind": audio.get("errors_by_kind") if isinstance(audio.get("errors_by_kind"), dict) else {},
    }


def empty_metrics() -> dict[str, Any]:
    return {
        "wer_pct": None,
        "wer_verdict": None,
        "sim_best": None,
        "sim_centroid": None,
        "cer_pct": None,
        "nisqa_mos": None,
        "f0_median_hz": None,
        "speaker_drift_min_to_full_cos": None,
        "speaker_drift_mean_adjacent_cos": None,
        "duration_s": None,
        "source": None,
        "flags": [],
    }


def collect_step_metrics(step_plan: protocol.StepPlan) -> dict[str, Any]:
    result_metrics = read_result_metrics(step_plan.result_path)
    measure_metrics = read_measure_metrics(step_plan.measure_dir)
    metrics = empty_metrics()
    metrics["wer_verdict"] = result_metrics.get("wer_verdict")
    metrics["flags"] = result_metrics.get("flags", [])
    if measure_metrics:
        metrics.update(
            {
                "wer_pct": measure_metrics.get("wer_pct"),
                "cer_pct": measure_metrics.get("cer_pct"),
                "sim_best": measure_metrics.get("sim_best"),
                "sim_centroid": measure_metrics.get("sim_centroid"),
                "nisqa_mos": measure_metrics.get("nisqa_mos"),
                "f0_median_hz": measure_metrics.get("f0_median_hz"),
                "speaker_drift_min_to_full_cos": measure_metrics.get("speaker_drift_min_to_full_cos"),
                "speaker_drift_mean_adjacent_cos": measure_metrics.get("speaker_drift_mean_adjacent_cos"),
                "duration_s": measure_metrics.get("duration_s"),
                "source": "measure",
            }
        )
    elif result_metrics:
        metrics.update(
            {
                "wer_pct": result_metrics.get("wer_pct"),
                "sim_best": result_metrics.get("sim_best"),
                "sim_centroid": result_metrics.get("sim_centroid"),
                "source": "run_eval",
            }
        )
    return metrics
