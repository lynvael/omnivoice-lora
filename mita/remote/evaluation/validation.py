"""Validation of existing eval artifacts, partial reasons and quarantine moves."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mita.remote.evaluation import artifact_checks, protocol
from mita.remote.evaluation import plan as eval_plan

_resolve_eq = artifact_checks.resolve_eq


def _read_json_file(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_existing_audio(plan: eval_plan.EvalPlan, step_plan: eval_plan.StepPlan, adapter_sha: str) -> list[str]:
    """Return problems with an existing audio dir (empty list = safe to reuse)."""
    return artifact_checks.validate_audio_dir(plan, step_plan, adapter_sha)


def validate_existing_result(plan: eval_plan.EvalPlan, step_plan: eval_plan.StepPlan, adapter_sha: str) -> list[str]:
    """Return problems with an existing run_eval result/audio pair (empty list = valid)."""
    problems: list[str] = []
    result_path = step_plan.result_path
    if not result_path.is_file():
        return [f"result not found: {result_path}"]
    try:
        doc = _read_json_file(result_path)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot parse result JSON {result_path}: {exc}"]
    if not isinstance(doc, dict):
        return [f"result JSON is not an object: {result_path}"]
    if doc.get("variant") != step_plan.variant:
        problems.append(f"variant {doc.get('variant')!r} != {step_plan.variant!r}")
    if doc.get("instruct") != protocol.PROTOCOL["instruct"]:
        problems.append(f"instruct {doc.get('instruct')!r} != {protocol.PROTOCOL['instruct']!r}")
    if doc.get("seed") != protocol.PROTOCOL["seed"]:
        problems.append(f"seed {doc.get('seed')!r} != {protocol.PROTOCOL['seed']}")
    if doc.get("n_phrases") != len(plan.phrases_ids):
        problems.append(f"n_phrases {doc.get('n_phrases')!r} != {len(plan.phrases_ids)}")
    if doc.get("phrases_sha256") != plan.phrases_sha256:
        problems.append("phrases_sha256 mismatch")
    if not _resolve_eq(doc.get("lora_adapter"), step_plan.checkpoint.checkpoint):
        problems.append(f"lora_adapter {doc.get('lora_adapter')!r} != checkpoint {step_plan.checkpoint.checkpoint}")
    raw_base = doc.get("base_model")
    if plan.base_model != protocol.MODEL_NAME:
        if not _resolve_eq(raw_base, plan.base_model):
            problems.append(f"base_model {raw_base!r} != expected {plan.base_model}")
    elif raw_base not in (None, protocol.MODEL_NAME):
        problems.append(f"base_model {raw_base!r} unexpected for default offline base")
    generation = doc.get("generation") if isinstance(doc.get("generation"), dict) else {}
    params = generation.get("params") if isinstance(generation.get("params"), dict) else {}
    for key in ("num_step", "guidance_scale", "t_shift"):
        if params.get(key) != protocol.PROTOCOL[key]:
            problems.append(f"generation.params.{key} {params.get(key)!r} != {protocol.PROTOCOL[key]!r}")
    for key in ("instruct", "phrases_sha256"):
        if key in generation and generation.get(key) != doc.get(key):
            problems.append(f"generation.{key} disagrees with result")
    if generation.get("seed") is not None and generation.get("seed") != protocol.PROTOCOL["seed"]:
        problems.append(f"generation.seed {generation.get('seed')!r} != {protocol.PROTOCOL['seed']}")
    if generation.get("adapter_sha256") != adapter_sha:
        problems.append(f"generation.adapter_sha256 {generation.get('adapter_sha256')!r} != {adapter_sha}")
    if not isinstance(doc.get("wer"), dict) or not isinstance(doc["wer"].get("per_phrase"), list):
        problems.append("wer.per_phrase missing")
    else:
        wer_ids = [p.get("id") for p in doc["wer"]["per_phrase"] if isinstance(p, dict)]
        if len(wer_ids) != len(plan.phrases_ids) or set(wer_ids) != set(plan.phrases_ids):
            problems.append("wer.per_phrase id set mismatch")
    if not isinstance(doc.get("sim"), dict) or not isinstance(doc["sim"].get("per_phrase"), list):
        problems.append("sim.per_phrase missing")
    else:
        sim_ids = [p.get("id") for p in doc["sim"]["per_phrase"] if isinstance(p, dict)]
        if len(sim_ids) != len(plan.phrases_ids) or set(sim_ids) != set(plan.phrases_ids):
            problems.append("sim.per_phrase id set mismatch")

    meta, meta_problems = artifact_checks.inspect_generation_meta(plan, step_plan, adapter_sha)
    problems.extend(meta_problems)
    if meta is not None:
        problems.extend(artifact_checks.validate_audio_wavs(plan, step_plan, meta))
        for key in (
            "seed",
            "instruct",
            "phrases_sha256",
            "lora_adapter",
            "base_model",
            "model",
            "adapter_sha256",
            "n_phrases",
        ):
            if key in generation and generation.get(key) != meta.get(key):
                problems.append(f"result.generation.{key} disagrees with generation_meta.json")
        gen_params = generation.get("params") if isinstance(generation.get("params"), dict) else {}
        meta_params = meta.get("params") if isinstance(meta.get("params"), dict) else {}
        for key in ("num_step", "guidance_scale", "t_shift"):
            if key in gen_params and gen_params.get(key) != meta_params.get(key):
                problems.append(f"result.generation.params.{key} disagrees with generation_meta.json")
        gen_per = generation.get("per_phrase")
        if isinstance(gen_per, list):
            gen_by_id = {p.get("id"): p for p in gen_per if isinstance(p, dict)}
            meta_per = meta.get("per_phrase")
            meta_by_id = (
                {p.get("id"): p for p in meta_per if isinstance(p, dict)}
                if isinstance(meta_per, list)
                else {}
            )
            if set(gen_by_id) != set(plan.phrases_ids):
                problems.append("result.generation.per_phrase id set mismatch")
            else:
                for pid in plan.phrases_ids:
                    for key in ("seed", "wav_sha256"):
                        if gen_by_id[pid].get(key) != meta_by_id.get(pid, {}).get(key):
                            problems.append(f"result.generation.per_phrase {key} mismatch for {pid}")
        elif gen_per is not None:
            problems.append("result.generation.per_phrase must be a list")
    return problems


def validate_existing_measure(
    plan: eval_plan.EvalPlan,
    measure_dir: Path,
    variant: str,
    *,
    result_path: Path | None = None,
    audio_dir: Path | None = None,
) -> list[str]:
    if not measure_dir.is_dir():
        return [f"measure dir not found: {measure_dir}"]
    run_json = measure_dir / "run.json"
    if not run_json.is_file():
        return [f"run.json missing in {measure_dir}"]
    try:
        doc = _read_json_file(run_json)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot parse {run_json}: {exc}"]
    if not isinstance(doc, dict):
        return [f"{run_json} is not an object"]
    problems: list[str] = []
    if doc.get("kind") != "eval_extended_measure" or doc.get("schema_version") != 1:
        problems.append("run.json is not an eval_extended_measure v1 document")
    if doc.get("variant") != variant:
        problems.append(f"variant {doc.get('variant')!r} != {variant!r}")
    if doc.get("seed") != protocol.PROTOCOL["seed"]:
        problems.append(f"seed {doc.get('seed')!r} != {protocol.PROTOCOL['seed']}")
    if doc.get("n_phrases") != len(plan.phrases_ids):
        problems.append(f"n_phrases {doc.get('n_phrases')!r} != {len(plan.phrases_ids)}")
    if doc.get("phrases_sha256") != plan.phrases_sha256:
        problems.append("phrases_sha256 mismatch")
    if doc.get("phrases") != list(plan.phrases_ids):
        problems.append("phrases list mismatch")
    measurements = measure_dir / "measurements.jsonl"
    rows: list[Any] | None = None
    if not measurements.is_file():
        problems.append("measurements.jsonl missing")
    else:
        try:
            rows = [
                json.loads(line)
                for line in measurements.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"cannot parse measurements.jsonl: {exc}")
            rows = []
        if len(rows) != len(plan.phrases_ids):
            problems.append(f"measurements.jsonl row count {len(rows)} != {len(plan.phrases_ids)}")
        elif [r.get("id") for r in rows] != list(plan.phrases_ids):
            problems.append("measurements.jsonl ids mismatch")
    if not (measure_dir / "profiles.json").is_file():
        problems.append("profiles.json missing")
    outputs = doc.get("outputs")
    if isinstance(outputs, list):
        for name in outputs:
            if isinstance(name, str) and not (measure_dir / name).is_file():
                problems.append(f"declared output missing: {name}")
    if result_path is None or audio_dir is None:
        for step_plan in plan.steps_plan:
            if _resolve_eq(step_plan.measure_dir, measure_dir):
                result_path = result_path or step_plan.result_path
                audio_dir = audio_dir or step_plan.audio_dir
                break
    problems.extend(
        artifact_checks.validate_measure_provenance(
            plan,
            doc,
            result_path=result_path,
            audio_dir=audio_dir,
            rows=rows,
        )
    )
    return problems


def result_partial_reason(result_path: Path) -> str | None:
    try:
        doc = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return f"result JSON unreadable/unparseable: {exc}"
    if not isinstance(doc, dict):
        return "result JSON is not an object"
    required = (
        "variant",
        "instruct",
        "seed",
        "n_phrases",
        "phrases_sha256",
        "lora_adapter",
        "wer",
        "sim",
        "generation",
    )
    missing = [key for key in required if key not in doc]
    if missing:
        return f"result JSON missing required keys: {missing}"
    if not isinstance(doc.get("wer"), dict) or not isinstance(doc["wer"].get("per_phrase"), list):
        return "result wer.per_phrase missing"
    if not isinstance(doc.get("sim"), dict) or not isinstance(doc["sim"].get("per_phrase"), list):
        return "result sim.per_phrase missing"
    if not isinstance(doc.get("generation"), dict):
        return "result generation missing/invalid"
    return None


def generation_meta_partial_reason(meta_path: Path) -> str | None:
    try:
        doc = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return f"generation_meta.json unreadable/unparseable: {exc}"
    if not isinstance(doc, dict):
        return "generation_meta.json is not an object"
    return None


def measure_partial_reason(measure_dir: Path) -> str | None:
    if not measure_dir.is_dir():
        return "measure path is not a directory"
    for name in ("run.json", "measurements.jsonl", "profiles.json"):
        if not (measure_dir / name).is_file():
            return f"measure dir missing required file {name}"
    try:
        run_doc = json.loads((measure_dir / "run.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return f"measure run.json unreadable/unparseable: {exc}"
    if not isinstance(run_doc, dict):
        return "measure run.json is not an object"
    required = ("kind", "schema_version", "variant", "n_phrases", "phrases", "outputs", "summary")
    missing = [key for key in required if key not in run_doc]
    if missing:
        return f"measure run.json missing required keys: {missing}"
    try:
        profiles = json.loads((measure_dir / "profiles.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return f"measure profiles.json unreadable/unparseable: {exc}"
    if not isinstance(profiles, dict):
        return "measure profiles.json is not an object"
    try:
        for lineno, line in enumerate((measure_dir / "measurements.jsonl").read_text(encoding="utf-8").splitlines(), 1):
            if line.strip() and not isinstance(json.loads(line), dict):
                return f"measurements.jsonl line {lineno} is not an object"
    except (OSError, json.JSONDecodeError) as exc:
        return f"measure measurements.jsonl unreadable/unparseable: {exc}"
    return None


def quarantine_artifact(
    plan: eval_plan.EvalPlan,
    target: Path,
    *,
    stage: str,
    step: int | None,
    reason: str,
    quarantine_log: list[dict[str, Any]],
) -> dict[str, Any]:
    """Move a partial/invalid artifact into ``<eval_base>/quarantine/<name>.<UTC>`` and record it."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    qdir = plan.eval_base / "quarantine"
    qdir.mkdir(parents=True, exist_ok=True)
    safe_stage = stage.replace("_", "-")
    base_name = f"{safe_stage}-{target.name}.{stamp}"
    dest = qdir / base_name
    counter = 1
    while dest.exists():
        dest = qdir / f"{base_name}.{counter}"
        counter += 1
    target.rename(dest)
    entry = {
        "stage": stage,
        "step": step,
        "path": str(target),
        "quarantined_to": str(dest),
        "reason": reason,
        "timestamp": stamp,
    }
    quarantine_log.append(entry)
    return entry
