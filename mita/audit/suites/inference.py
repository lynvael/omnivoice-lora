"""Inference suite: r16-2400 BF16 baseline, manual listening template and factor plan.

Artifacts are written under ``artifacts/runs/data_quality/<run_id>/inference/`` (or an explicit
new ``--out`` run directory):

    phrases.jsonl      independent inference-v1 phrase set (id, text, category)
    plan.json          single-factor comparison plan (only the baseline is run in V1.0)
    generations.jsonl  baseline generations with full parameters, model hashes and seeds
    audio/<id>.wav     lossless float32 WAV output (direct model output)
    listening.jsonl    empty manual listening template (owner fills verdicts/defects)
    settings.json      provenance, versions, GPU/VRAM, hashes, summaries, manual steps
    run.json           standalone run metadata (not written in --run attach mode)
"""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mita import paths
from mita.audit import __version__, artifacts
from mita.audit.cases import inference_v1
from mita.audit.cases.inference_v1 import BASELINE
from mita.audit.inventory import display_path, resolve_repo_path
from mita.audit.schema import SCHEMA_VERSION, sha256_file, utc_now
from mita.audit.suites.common import (
    OFFLINE_ENV,
    TargetError,
    resolve_model_path,
    resolve_runs_dir,
    run_worker_jsonl,
)
from mita.audit.suites.common import resolve_target as resolve_target_common

SUITE_DIR_NAME = "inference"
SUITE_SLUG = "inference"
VENDOR_PYTHON = paths.vendor_root() / "OmniVoice" / ".venv" / "Scripts" / "python.exe"
TTS_TIMEOUT_S = 2400
MODEL_FILENAMES = (
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "config.json",
    "audio_tokenizer/model.safetensors",
    "audio_tokenizer/config.json",
    "audio_tokenizer/preprocessor_config.json",
)

MANUAL_STEPS = [
    "Owner listens to inference/audio/*.wav and fills inference/listening.jsonl "
    "(verdict, defect codes A/B/F/H with start_s/end_s, comment).",
    "Do not change factors until every baseline phrase has been reviewed for A/B/F/H.",
]


class InferenceError(Exception):
    """Fatal inference-suite plan/run error."""


def _model_files(model_dir: Path, *, with_hashes: bool) -> dict[str, Any]:
    files: dict[str, Any] = {}
    for relative in MODEL_FILENAMES:
        path = model_dir / relative
        if path.is_file():
            entry: dict[str, Any] = {"exists": True, "bytes": path.stat().st_size}
            if with_hashes:
                entry["sha256"] = sha256_file(path)
            files[relative] = entry
        else:
            files[relative] = {"exists": False}
    return files


def _resolve_target(
    *,
    runs_dir: Path,
    run_id: str | None,
    out_dir: str | Path | None,
) -> dict[str, Any]:
    try:
        return resolve_target_common(
            runs_dir=runs_dir,
            suite_dir_name=SUITE_DIR_NAME,
            slug=SUITE_SLUG,
            run_id=run_id,
            out_dir=out_dir,
        )
    except TargetError as exc:
        raise InferenceError(str(exc)) from exc


def _load_phrases(phrases_path: str | Path | None) -> tuple[list[dict[str, Any]], str]:
    if phrases_path is None:
        return inference_v1.validate_phrases(inference_v1.builtin_phrases()), (
            "builtin:mita.audit.cases.inference_v1"
        )
    try:
        phrases = inference_v1.load_phrases_file(phrases_path)
    except ValueError as exc:
        raise InferenceError(str(exc)) from exc
    return phrases, display_path(resolve_repo_path(phrases_path))


def default_tts_runner(
    requests: list[dict[str, Any]],
    audio_dir: Path,
    params: dict[str, Any],
) -> dict[str, Any]:
    model_path = resolve_model_path(params["model_path"])
    cmd = [
        str(VENDOR_PYTHON),
        "-B",
        "-m",
        "mita.audit.workers.omnivoice_tts",
        "--model",
        str(model_path),
        "--audio-dir",
        str(audio_dir),
        "--device",
        str(params["device"]),
        "--dtype",
        str(params["dtype"]),
        "--instruct",
        str(params["instruct"]),
        "--language",
        str(params["language"]),
        "--num-step",
        str(params["num_step"]),
        "--guidance-scale",
        str(params["guidance_scale"]),
        "--t-shift",
        str(params["t_shift"]),
        "--seed",
        str(params["seed"]),
        "--speed",
        str(params["speed"]),
        "--layer-penalty-factor",
        str(params["layer_penalty_factor"]),
        "--position-temperature",
        str(params["position_temperature"]),
        "--class-temperature",
        str(params["class_temperature"]),
        "--chunk-duration",
        str(params["chunk_duration"]),
        "--chunk-threshold",
        str(params["chunk_threshold"]),
    ]
    if params.get("duration") is not None:
        cmd += ["--duration", str(params["duration"])]
    cmd += ["--no-denoise"] if not params["denoise"] else ["--denoise"]
    cmd += ["--no-preprocess-prompt"] if not params["preprocess_prompt"] else ["--preprocess-prompt"]
    return run_worker_jsonl(cmd, requests, timeout=TTS_TIMEOUT_S)


def _worker_params() -> dict[str, Any]:
    params = dict(BASELINE)
    params["device"] = "cuda:0"
    return params


def build_inference_plan(
    *,
    phrases_path: str | Path | None = None,
    runs_dir_override: str | Path | None = None,
    run_id: str | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    runs_dir = resolve_runs_dir(runs_dir_override)
    phrases, source = _load_phrases(phrases_path)
    target = _resolve_target(runs_dir=runs_dir, run_id=run_id, out_dir=out_dir)
    plan = inference_v1.validate_plan(inference_v1.build_plan())
    categories = Counter(phrase["category"] for phrase in phrases)
    model_dir = resolve_model_path(BASELINE["model_path"])
    return {
        "suite": SUITE_SLUG,
        "dataset_id": inference_v1.DATASET_ID,
        "phrases_source": source,
        "phrases_count": len(phrases),
        "phrase_categories": dict(sorted(categories.items())),
        "target": {
            "mode": target["mode"],
            "run_id": target["run_id"],
            "run_dir": display_path(target["run_dir"]),
            "suite_dir": display_path(target["suite_dir"]),
        },
        "baseline": dict(BASELINE),
        "model_dir": display_path(model_dir),
        "model_dir_exists": model_dir.is_dir(),
        "worker_python": display_path(VENDOR_PYTHON),
        "worker_python_exists": VENDOR_PYTHON.is_file(),
        "plan": plan,
    }


def format_inference_plan(plan: dict[str, Any]) -> str:
    baseline = plan["baseline"]
    lines = [
        f"Inference suite ({plan['dataset_id']}): {plan['phrases_count']} phrases from {plan['phrases_source']}",
        f"  categories: {plan['phrase_categories']}",
        f"Target: {plan['target']['mode']} run {plan['target']['run_id']} -> {plan['target']['suite_dir']}",
        f"Model: {plan['model_dir']} (exists={plan['model_dir_exists']}), worker python: "
        f"{plan['worker_python']} (exists={plan['worker_python_exists']})",
        (
            f"Baseline: {baseline['model_label']} {baseline['dtype']} {baseline['mode']} "
            f"instruct={baseline['instruct']!r} language={baseline['language']!r} "
            f"num_step={baseline['num_step']} guidance_scale={baseline['guidance_scale']} "
            f"t_shift={baseline['t_shift']} seed={baseline['seed']}"
        ),
        f"Extra params: speed={baseline['speed']} duration={baseline['duration']} "
        f"chunk_duration={baseline['chunk_duration']} chunk_threshold={baseline['chunk_threshold']} "
        f"denoise={baseline['denoise']} preprocess_prompt={baseline['preprocess_prompt']} postprocess_output=True",
        "Plan factors (planned only, not run):",
    ]
    for factor in plan["plan"]["factors"]:
        variants = ", ".join(
            f"{variant['value']}[{variant.get('v1_0_status', 'planned')}]" for variant in factor["variants"]
        )
        lines.append(f"  {factor['factor']}: {variants}")
    lines.append("Artifacts: phrases.jsonl, plan.json, generations.jsonl, audio/*.wav, listening.jsonl, settings.json")
    return "\n".join(lines)


def build_generation_rows(
    phrases: list[dict[str, Any]],
    audio_dir: Path,
    worker_result: dict[str, Any],
    params: dict[str, Any],
    model_provenance: dict[str, Any],
) -> list[dict[str, Any]]:
    responses = worker_result.get("responses") or {}
    diagnostics = worker_result.get("error")
    rows: list[dict[str, Any]] = []
    for phrase in phrases:
        case_id = phrase["case_id"]
        response = responses.get(case_id)
        base = {
            "case_id": case_id,
            "text": phrase["text"],
            "category": phrase["category"],
            "seed": params["seed"],
            "model": model_provenance,
            "parameters": {
                **{key: value for key, value in params.items() if key != "model_path"},
                "model_path": display_path(resolve_model_path(params["model_path"])),
            },
        }
        if response is None:
            rows.append(
                {
                    **base,
                    "status": "error",
                    "code": "missing_response",
                    "error": diagnostics or "no response from TTS worker",
                    "wav": None,
                    "wav_sha256": None,
                }
            )
            continue
        if response.get("status") != "ok":
            rows.append(
                {
                    **base,
                    "status": str(response.get("status", "error")),
                    "code": response.get("code"),
                    "error": response.get("message"),
                    "wav": None,
                    "wav_sha256": None,
                }
            )
            continue
        filename = response.get("wav")
        wav_path = audio_dir / filename if isinstance(filename, str) else None
        row: dict[str, Any] = {
            **base,
            "status": "ok",
            "code": None,
            "error": None,
            "wav": f"audio/{filename}" if isinstance(filename, str) else None,
            "wav_sha256": response.get("wav_sha256"),
            "wav_bytes": response.get("wav_bytes"),
            "wav_subtype": response.get("wav_subtype"),
            "sample_rate": response.get("sample_rate"),
            "samples": response.get("samples"),
            "duration_s": response.get("duration_s"),
            "rms": response.get("rms"),
            "peak": response.get("peak"),
            "wall_s": response.get("wall_s"),
            "worker_parameters": response.get("parameters"),
            "runtime": response.get("runtime"),
            "cuda_peak_allocated_mb": response.get("cuda_peak_allocated_mb"),
            "cuda_peak_reserved_mb": response.get("cuda_peak_reserved_mb"),
        }
        if wav_path is None or not wav_path.is_file():
            row["status"] = "error"
            row["code"] = "wav_missing"
            row["error"] = f"worker reported wav {filename!r} but file is missing"
        else:
            actual_sha = sha256_file(wav_path)
            if actual_sha != row["wav_sha256"]:
                row["status"] = "error"
                row["code"] = "wav_hash_mismatch"
                row["error"] = f"wav sha256 mismatch: worker {row['wav_sha256']} actual {actual_sha}"
                row["wav_sha256_actual"] = actual_sha
        rows.append(row)
    return rows


def summarize_generations(rows: list[dict[str, Any]]) -> dict[str, Any]:
    status_counts = Counter(str(row.get("status")) for row in rows)
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    wall_values = [row["wall_s"] for row in ok_rows if isinstance(row.get("wall_s"), (int, float))]
    durations = [row["duration_s"] for row in ok_rows if isinstance(row.get("duration_s"), (int, float))]
    vram_values = [
        row["cuda_peak_allocated_mb"] for row in ok_rows if isinstance(row.get("cuda_peak_allocated_mb"), (int, float))
    ]
    return {
        "total": len(rows),
        "status_counts": dict(sorted(status_counts.items())),
        "ok": len(ok_rows),
        "errors": [{"case_id": row["case_id"], "code": row.get("code"), "error": row.get("error")}
                   for row in rows if row.get("status") != "ok"],
        "total_wall_s": round(sum(wall_values), 2) if wall_values else None,
        "total_audio_s": round(sum(durations), 2) if durations else None,
        "max_cuda_peak_allocated_mb": max(vram_values) if vram_values else None,
    }


def run_inference(
    *,
    phrases_path: str | Path | None = None,
    runs_dir_override: str | Path | None = None,
    run_id: str | None = None,
    out_dir: str | Path | None = None,
    tts_runner: Callable[[list[dict[str, Any]], Path, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    tts_runner = tts_runner or default_tts_runner
    runs_dir = resolve_runs_dir(runs_dir_override)
    phrases, source = _load_phrases(phrases_path)
    target = _resolve_target(runs_dir=runs_dir, run_id=run_id, out_dir=out_dir)
    plan = inference_v1.validate_plan(inference_v1.build_plan())
    params = _worker_params()
    model_dir = resolve_model_path(params["model_path"])

    run_dir: Path = target["run_dir"]
    suite_dir: Path = target["suite_dir"]
    standalone = target["mode"] != "attach"
    created_run_dir = False
    run_meta: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": target["run_id"],
        "suite": SUITE_SLUG,
        "created_at": utc_now(),
        "tool": {"name": "mita.audit", "version": __version__},
        "status": "failed",
        "parameters": {
            "dataset_id": inference_v1.DATASET_ID,
            "phrases_source": source,
            "phrases_count": len(phrases),
            "baseline": params,
        },
        "artifacts": {},
    }
    try:
        if standalone:
            if target["mode"] == "standalone_out":
                try:
                    run_dir.mkdir(parents=True, exist_ok=False)
                except FileExistsError as exc:
                    raise InferenceError(f"output directory already exists, refusing to overwrite: {run_dir}") from exc
            else:
                run_dir = artifacts.create_run_dir(runs_dir, target["run_id"])
            created_run_dir = True
        try:
            suite_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise InferenceError(f"suite directory already exists, refusing to overwrite: {suite_dir}") from exc

        artifacts.write_jsonl(suite_dir / "phrases.jsonl", phrases)
        artifacts.write_json(suite_dir / "plan.json", plan)

        audio_dir = suite_dir / "audio"
        audio_dir.mkdir(exist_ok=False)
        requests = [{"id": phrase["case_id"], "text": phrase["text"]} for phrase in phrases]
        worker_result = tts_runner(requests, audio_dir, params)

        model_provenance = {
            "label": params["model_label"],
            "path": display_path(model_dir),
            "dtype": params["dtype"],
            "files": _model_files(model_dir, with_hashes=True),
        }
        rows = build_generation_rows(phrases, audio_dir, worker_result, params, model_provenance)
        artifacts.write_jsonl(suite_dir / "generations.jsonl", rows)

        listening_rows = [
            inference_v1.listening_template_row(row["case_id"], row["wav"])
            for row in rows
            if row.get("status") == "ok"
        ]
        artifacts.write_jsonl(suite_dir / "listening.jsonl", listening_rows)
        summary = summarize_generations(rows)

        runtime_info: dict[str, Any] = {}
        for row in rows:
            if row.get("status") == "ok" and isinstance(row.get("runtime"), dict):
                runtime_info = row["runtime"]
                break

        issues: list[str] = []
        if worker_result.get("error"):
            issues.append(f"tts worker: {worker_result['error']}")
        if summary["errors"]:
            issues.append(f"{len(summary['errors'])} generation(s) failed")
        status = "complete" if not issues else "partial"

        settings = {
            "schema_version": SCHEMA_VERSION,
            "suite": SUITE_SLUG,
            "created_at": utc_now(),
            "dataset_id": inference_v1.DATASET_ID,
            "phrases_source": source,
            "phrases_count": len(phrases),
            "phrases_sha256": sha256_file(suite_dir / "phrases.jsonl"),
            "plan": {"id": inference_v1.PLAN_ID, "path": "plan.json", "sha256": sha256_file(suite_dir / "plan.json")},
            "baseline": params,
            "model": model_provenance,
            "worker": {
                "name": "mita.audit.workers.omnivoice_tts",
                "python": display_path(VENDOR_PYTHON),
                "offline_env": OFFLINE_ENV,
                "runtime": runtime_info,
                "diagnostics": {
                    "error": worker_result.get("error"),
                    "returncode": worker_result.get("returncode"),
                    "parse_errors": worker_result.get("parse_errors", []),
                    "stderr_tail": worker_result.get("stderr_tail", ""),
                },
            },
            "summary": summary,
            "issues": issues,
            "manual_steps": list(MANUAL_STEPS),
            "pending_decisions": plan["pending_decisions"],
            "versions": {"mita_audit": __version__, "python": sys.version.split()[0]},
        }
        artifacts.write_json(suite_dir / "settings.json", settings)

        run_meta["status"] = status
        run_meta["finished_at"] = utc_now()
        run_meta["model"] = model_provenance
        run_meta["artifacts"] = {
            "phrases": "inference/phrases.jsonl",
            "plan": "inference/plan.json",
            "generations": "inference/generations.jsonl",
            "listening": "inference/listening.jsonl",
            "settings": "inference/settings.json",
            "audio_dir": "inference/audio",
        }
        run_meta["summary"] = summary
        if standalone:
            artifacts.write_json(run_dir / "run.json", run_meta)
        return {
            "suite": SUITE_SLUG,
            "status": status,
            "run_id": target["run_id"],
            "run_dir": run_dir,
            "suite_dir": suite_dir,
            "phrases_count": len(phrases),
            "generations_ok": summary["ok"],
            "summary": summary,
            "issues": issues,
            "standalone": standalone,
        }
    except Exception as exc:
        run_meta["status"] = "failed"
        run_meta["finished_at"] = utc_now()
        run_meta["error"] = f"{type(exc).__name__}: {exc}"
        if standalone and created_run_dir:
            try:
                artifacts.write_json(run_dir / "run.json", run_meta)
            except OSError:
                pass
        if isinstance(exc, (InferenceError, artifacts.ArtifactError)):
            raise
        raise InferenceError(f"inference suite failed: {exc}") from exc
