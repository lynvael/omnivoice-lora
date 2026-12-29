"""Integrity checks for reusable audio dirs and measure provenance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mita.remote import common
from mita.remote.evaluation import protocol


def resolve_eq(a: str | Path | None, b: str | Path | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    try:
        return Path(str(a)).resolve() == Path(str(b)).resolve()
    except OSError:
        return Path(str(a)) == Path(str(b))


def _read_json_object(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, f"{path.name} missing in {path.parent}"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"cannot parse {path}: {exc}"
    if not isinstance(doc, dict):
        return None, f"{path} is not an object"
    return doc, None


def inspect_generation_meta(
    plan: Any, step_plan: Any, adapter_sha: str
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate generation_meta.json identity against the current plan/protocol/checkpoint."""
    meta_path = step_plan.audio_dir / "generation_meta.json"
    meta, error = _read_json_object(meta_path)
    if error or meta is None:
        return None, [error or f"cannot load {meta_path}"]
    problems: list[str] = []
    if meta.get("instruct") != protocol.PROTOCOL["instruct"]:
        problems.append(f"meta instruct {meta.get('instruct')!r} != {protocol.PROTOCOL['instruct']!r}")
    if meta.get("seed") != protocol.PROTOCOL["seed"]:
        problems.append(f"meta seed {meta.get('seed')!r} != {protocol.PROTOCOL['seed']}")
    if meta.get("phrases_sha256") != plan.phrases_sha256:
        problems.append("meta phrases_sha256 mismatch")
    if meta.get("n_phrases") != len(plan.phrases_ids):
        problems.append(f"meta n_phrases {meta.get('n_phrases')!r} != {len(plan.phrases_ids)}")
    if not resolve_eq(meta.get("lora_adapter"), step_plan.checkpoint.checkpoint):
        problems.append(
            f"meta lora_adapter {meta.get('lora_adapter')!r} != checkpoint {step_plan.checkpoint.checkpoint}"
        )
    if meta.get("adapter_sha256") != adapter_sha:
        problems.append(f"meta adapter_sha256 {meta.get('adapter_sha256')!r} != {adapter_sha}")
    meta_base = meta.get("base_model")
    if plan.base_model != protocol.MODEL_NAME:
        if not resolve_eq(meta_base, plan.base_model):
            problems.append(f"meta base_model {meta_base!r} != {plan.base_model}")
        base_sha = meta.get("base_model_sha256")
        if isinstance(base_sha, str) and base_sha:
            weights = Path(plan.base_model) / "model.safetensors"
            if not weights.is_file():
                problems.append(f"meta records base_model_sha256 but {weights} is missing")
            elif common.sha256_file(weights) != base_sha:
                problems.append("meta base_model_sha256 mismatch with disk base weights")
    elif meta_base is not None and not resolve_eq(meta_base, protocol.MODEL_NAME):
        problems.append(f"meta base_model {meta_base!r} unexpected for default base")
    meta_model = meta.get("model")
    if meta_model is not None:
        expected_model = plan.base_model if plan.base_model != protocol.MODEL_NAME else protocol.MODEL_NAME
        if not resolve_eq(meta_model, expected_model):
            problems.append(f"meta model {meta_model!r} != expected {expected_model!r}")
    meta_params = meta.get("params") if isinstance(meta.get("params"), dict) else {}
    for key in ("num_step", "guidance_scale", "t_shift"):
        if meta_params.get(key) != protocol.PROTOCOL[key]:
            problems.append(f"meta params.{key} {meta_params.get(key)!r} != {protocol.PROTOCOL[key]!r}")
    language = meta_params.get("language")
    if language is not None and language != protocol.PROTOCOL["language"]:
        problems.append(f"meta params.language {language!r} != {protocol.PROTOCOL['language']!r}")

    per_phrase = meta.get("per_phrase")
    if not isinstance(per_phrase, list) or len(per_phrase) != len(plan.phrases_ids):
        problems.append("meta per_phrase missing or count mismatch")
        return meta, problems
    by_id: dict[str, dict[str, Any]] = {}
    for entry in per_phrase:
        if not isinstance(entry, dict):
            problems.append("meta per_phrase entry is not an object")
            continue
        pid = entry.get("id")
        if not isinstance(pid, str) or not pid:
            problems.append("meta per_phrase entry missing id")
            continue
        if pid in by_id:
            problems.append(f"meta per_phrase duplicate id {pid!r}")
            continue
        by_id[pid] = entry
    if set(by_id) != set(plan.phrases_ids):
        problems.append("meta per_phrase id set mismatch")
    for idx, pid in enumerate(plan.phrases_ids):
        entry = by_id.get(pid)
        if entry is None:
            continue
        expected_seed = protocol.PROTOCOL["seed"] * 1000 + idx
        if entry.get("seed") != expected_seed:
            problems.append(f"meta per_phrase seed {entry.get('seed')!r} != {expected_seed} for {pid}")
        recorded = entry.get("wav_sha256")
        if not isinstance(recorded, str) or not recorded:
            problems.append(f"meta per_phrase wav_sha256 missing for {pid}")
        wav_bytes = entry.get("wav_bytes")
        if wav_bytes is not None and (
            not isinstance(wav_bytes, int) or isinstance(wav_bytes, bool) or wav_bytes < 0
        ):
            problems.append(f"meta per_phrase wav_bytes invalid for {pid}")
    return meta, problems


def validate_audio_wavs(plan: Any, step_plan: Any, meta: dict[str, Any]) -> list[str]:
    """Verify the wav files expected for the 20 phrases exist and match recorded hashes."""
    problems: list[str] = []
    audio_dir = step_plan.audio_dir
    per_phrase = meta.get("per_phrase")
    by_id: dict[str, dict[str, Any]] = {}
    if isinstance(per_phrase, list):
        for entry in per_phrase:
            if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                by_id.setdefault(entry["id"], entry)
    for pid in plan.phrases_ids:
        wav = audio_dir / f"{pid}.wav"
        if not wav.is_file():
            problems.append(f"missing audio {wav}")
            continue
        entry = by_id.get(pid)
        if entry is None:
            problems.append(f"meta per_phrase entry missing for {pid}")
            continue
        recorded = entry.get("wav_sha256")
        if isinstance(recorded, str) and recorded and common.sha256_file(wav) != recorded:
            problems.append(f"wav sha mismatch for {wav.name}")
        wav_bytes = entry.get("wav_bytes")
        if (
            isinstance(wav_bytes, int)
            and not isinstance(wav_bytes, bool)
            and wav.stat().st_size != wav_bytes
        ):
            problems.append(f"wav size mismatch for {wav.name}")
    wav_ids = {p.stem for p in audio_dir.glob("*.wav") if p.is_file()}
    if wav_ids != set(plan.phrases_ids):
        problems.append("audio wav id set mismatch")
    return problems


def validate_sim_refs_anchor(plan: Any, step_plan: Any) -> list[str]:
    """Mirror run_eval --reuse-audio: recorded sim.refs.refs_sha256 must match current refs."""
    refs_path = plan.refs
    if not refs_path.is_file():
        return []
    try:
        refs = json.loads(refs_path.read_text(encoding="utf-8"))["refs"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        return [f"cannot read SIM refs anchor {refs_path}: {exc}"]
    from mita.eval.speaker_sim import refs_sha256

    try:
        current = refs_sha256(refs)
    except SystemExit as exc:
        return [f"SIM refs anchor unusable: {exc.code}"]
    recorded: set[str] = set()
    results_dir = step_plan.results_dir
    if results_dir.is_dir():
        for path in results_dir.glob("*.json"):
            if path.name == "index.json":
                continue
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            sim = doc.get("sim") if isinstance(doc, dict) else None
            sim_refs = sim.get("refs") if isinstance(sim, dict) else None
            rec = sim_refs.get("refs_sha256") if isinstance(sim_refs, dict) else None
            if isinstance(rec, str) and rec:
                recorded.add(rec)
    if recorded and current not in recorded:
        return [
            f"SIM reference set changed: current refs_sha256 {current!r} != recorded {sorted(recorded)!r}"
        ]
    return []


def validate_audio_dir(plan: Any, step_plan: Any, adapter_sha: str) -> list[str]:
    if not step_plan.audio_dir.is_dir():
        return [f"audio dir not found: {step_plan.audio_dir}"]
    meta, problems = inspect_generation_meta(plan, step_plan, adapter_sha)
    if meta is None:
        return problems
    problems = [*problems, *validate_audio_wavs(plan, step_plan, meta)]
    problems.extend(validate_sim_refs_anchor(plan, step_plan))
    return problems


def validate_measure_provenance(
    plan: Any,
    doc: dict[str, Any],
    *,
    result_path: Path | None,
    audio_dir: Path | None,
    rows: list[Any] | None,
) -> list[str]:
    """Cross-check measure run.json against the current result file and audio wavs."""
    problems: list[str] = []
    ids = list(plan.phrases_ids)
    inputs = doc.get("inputs")
    result_info = inputs.get("result") if isinstance(inputs, dict) else None
    if not isinstance(result_info, dict):
        problems.append("run.json inputs.result missing")
        result_info = {}
    recorded_result_sha = result_info.get("sha256")
    if not isinstance(recorded_result_sha, str) or not recorded_result_sha:
        problems.append("run.json inputs.result.sha256 missing")
    else:
        if result_path is None:
            recorded_path = result_info.get("path")
            if isinstance(recorded_path, str) and recorded_path:
                result_path = Path(recorded_path)
        if result_path is None or not result_path.is_file():
            problems.append(f"result not found for measure provenance: {result_info.get('path')!r}")
        elif common.sha256_file(result_path) != recorded_result_sha:
            problems.append("run.json recorded result sha256 does not match current result")

    if audio_dir is None:
        recorded_audio = doc.get("audio_dir")
        if isinstance(recorded_audio, str) and recorded_audio:
            audio_dir = Path(recorded_audio)
    generation = doc.get("generation")
    if not isinstance(generation, dict):
        problems.append("run.json generation missing")
        return problems
    recorded_wavs = generation.get("wav_sha256")
    if not isinstance(recorded_wavs, dict) or set(recorded_wavs) != set(ids):
        problems.append("run.json generation.wav_sha256 missing or id set mismatch")
    else:
        if audio_dir is None or not audio_dir.is_dir():
            problems.append(f"audio dir not found for measure provenance: {audio_dir}")
        else:
            for pid in ids:
                wav = audio_dir / f"{pid}.wav"
                if not wav.is_file():
                    problems.append(f"audio wav missing for measure provenance: {wav.name}")
                elif common.sha256_file(wav) != recorded_wavs[pid]:
                    problems.append(f"audio wav sha mismatch for measure provenance: {wav.name}")
            wav_ids = {p.stem for p in audio_dir.glob("*.wav") if p.is_file()}
            if wav_ids != set(ids):
                problems.append("audio wav id set mismatch for measure provenance")
        if rows is not None:
            for row in rows:
                if not isinstance(row, dict):
                    continue
                pid = row.get("id")
                if pid in recorded_wavs and "wav_sha256" in row and row.get("wav_sha256") != recorded_wavs[pid]:
                    problems.append(f"measurements.jsonl wav_sha256 mismatch for {pid}")
    seeds = generation.get("per_phrase_seeds")
    if not isinstance(seeds, dict):
        problems.append("run.json generation.per_phrase_seeds missing")
    else:
        expected_seeds = {pid: protocol.PROTOCOL["seed"] * 1000 + idx for idx, pid in enumerate(ids)}
        if seeds != expected_seeds:
            problems.append("run.json generation.per_phrase_seeds mismatch")
    return problems
