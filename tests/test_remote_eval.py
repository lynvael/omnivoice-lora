"""Offline tests for the remote evaluation pipeline (no ssh, GPU or model runs)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import pytest

from mita.remote import checkpoints, jobs, paths, run_eval, transport
from mita.remote.evaluation import generate, measure, metrics, protocol, report, results, validation, worker
from mita.remote.evaluation import plan as eval_plan

RUN_ID = "exp-1"
VARIANT_200 = "exp-1-s200"
VARIANT_400 = "exp-1-s400"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, doc: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")


def _touch(path: Path, data: bytes = b"asset") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _create_required_assets(repo: Path) -> None:
    _touch(repo / "mita" / "eval" / "run_eval.py", b"# stub\n")
    _touch(repo / "vendor" / "OmniVoice" / ".venv" / "bin" / "python", b"#!/bin/sh\n")
    _touch(repo / "artifacts" / "cache" / "eval_v2" / ".venv" / "bin" / "python", b"#!/bin/sh\n")
    _touch(repo / ".venv" / "bin" / "python", b"#!/bin/sh\n")
    vmodels = repo / "vendor" / "eval_models" / "speaker_similarity"
    _touch(vmodels / "wavlm_large_finetune.pth")
    _touch(vmodels / "wavlm_large" / "wavlm_large.pt")
    _touch(vmodels / "wavlm_large" / "hubconf.py")
    emodels = repo / "artifacts" / "cache" / "eval_v2" / "models"
    _touch(emodels / "tts_eval_models" / "speaker_similarity" / "wavlm_large_finetune.pth")
    _touch(emodels / "tts_eval_models" / "speaker_similarity" / "wavlm_large" / "wavlm_large.pt")
    _touch(emodels / "nisqa" / "src" / "nisqa" / "NISQA_lib.py", b"# nisqa\n")
    _touch(emodels / "nisqa" / "src" / "weights" / "nisqa.tar")
    _touch(repo / "artifacts" / "runs" / "data_quality" / "20261227T182906Z-derived" / "manifest.jsonl", b"")
    (repo / "artifacts" / "inputs" / "dataset").mkdir(parents=True, exist_ok=True)


def _make_checkpoint(train_dir: Path, step: int, *, complete: bool = True) -> Path:
    ckpt = train_dir / f"checkpoint-{step}"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")
    if complete:
        (ckpt / "adapter_model.safetensors").write_bytes(f"adapter-{step}".encode())
    return ckpt


def _setup_repo(
    tmp_path: Path,
    *,
    steps: int = 400,
    save_steps: int = 200,
    run_id: str = RUN_ID,
    train_status: str = "ok",
) -> tuple[Path, tuple[str, ...], str]:
    repo = tmp_path / "repo"
    _create_required_assets(repo)
    phrases = [{"id": f"p{i:02d}", "text": f"Фраза {i}", "text_ref": f"Фраза {i}"} for i in range(1, 21)]
    phrases_path = repo / "eval" / "phrases.jsonl"
    phrases_path.parent.mkdir(parents=True, exist_ok=True)
    phrases_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in phrases), encoding="utf-8", newline="\n"
    )
    ids = tuple(row["id"] for row in phrases)
    sha = _sha(phrases_path.read_bytes())
    _write_json(repo / "eval" / "frozen.json", {"phrases_sha256": sha, "count": len(ids)})
    _write_json(repo / "eval" / "sim_refs.json", {"refs": []})
    snapshot = repo / "artifacts" / "cache" / "hf" / "hub" / "models--k2-fsa--OmniVoice" / "snapshots" / "rev1"
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").write_bytes(b"base")
    refs = snapshot.parents[1] / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text("rev1\n", encoding="utf-8")
    train = repo / "artifacts" / "runs" / "train" / run_id
    for step in checkpoints.expected_checkpoint_steps(steps, save_steps):
        _make_checkpoint(train, step)
    experiment = repo / "artifacts" / "runs" / "experiments" / run_id
    _write_json(experiment / "run.json", {"run_id": run_id, "exp_id": "exp-1"})
    _write_json(experiment / "config.json", {"steps": steps, "save_steps": save_steps})
    _write_json(
        experiment / "train.result.json",
        {
            "status": train_status,
            "exit_code": 0 if train_status == "ok" else 1,
            "run_id": run_id,
            "kind": "train",
            "started_at": "2026-12-29T00:00:00+00:00",
            "finished_at": "2026-12-29T01:00:00+00:00",
            "error": None if train_status == "ok" else "trainer failed",
        },
    )
    return repo, ids, sha


def _plan(repo: Path, run_id: str = RUN_ID) -> eval_plan.EvalPlan:
    return eval_plan.build_plan(repo, run_id)


def _adapter_sha(ckpt: Path) -> str:
    return _sha((ckpt / "adapter_model.safetensors").read_bytes())


def _write_audio_meta(
    audio_dir: Path, variant: str, ids: tuple[str, ...], plan: eval_plan.EvalPlan, ckpt: Path
) -> None:
    audio_dir.mkdir(parents=True, exist_ok=True)
    per_phrase = []
    for idx, pid in enumerate(ids):
        wav = audio_dir / f"{pid}.wav"
        data = f"wav-{variant}-{pid}".encode()
        wav.write_bytes(data)
        per_phrase.append(
            {
                "id": pid,
                "seed": protocol.PROTOCOL["seed"] * 1000 + idx,
                "wav_sha256": _sha(data),
                "wav_bytes": len(data),
                "flags": [],
            }
        )
    _write_json(
        audio_dir / "generation_meta.json",
        {
            "phrases_sha256": plan.phrases_sha256,
            "instruct": protocol.PROTOCOL["instruct"],
            "lora_adapter": str(ckpt),
            "adapter_sha256": _adapter_sha(ckpt),
            "seed": protocol.PROTOCOL["seed"],
            "params": {"num_step": 64, "guidance_scale": 2.0, "t_shift": 0.1, "language": "ru"},
            "model": plan.base_model,
            "base_model": plan.base_model,
            "n_phrases": len(ids),
            "per_phrase": per_phrase,
        },
    )


def _write_result(plan: eval_plan.EvalPlan, step_plan: eval_plan.StepPlan, ids: tuple[str, ...]) -> None:
    ckpt = step_plan.checkpoint.checkpoint
    _write_json(
        step_plan.result_path,
        {
            "variant": step_plan.variant,
            "instruct": protocol.PROTOCOL["instruct"],
            "seed": protocol.PROTOCOL["seed"],
            "n_phrases": len(ids),
            "phrases_sha256": plan.phrases_sha256,
            "lora_adapter": str(ckpt),
            "base_model": plan.base_model,
            "generation": {
                "seed": protocol.PROTOCOL["seed"],
                "instruct": protocol.PROTOCOL["instruct"],
                "phrases_sha256": plan.phrases_sha256,
                "adapter_sha256": _adapter_sha(ckpt),
                "params": {"num_step": 64, "guidance_scale": 2.0, "t_shift": 0.1},
            },
            "wer": {
                "wer_pct": 0.0,
                "per_phrase": [
                    {"id": pid, "S": 0, "D": 0, "I": 0, "ref_words": 1, "wer_pct": 0.0} for pid in ids
                ],
            },
            "sim": {"per_phrase": [{"id": pid, "sim_best": 0.6, "sim_centroid": 0.7} for pid in ids]},
            "flags": [],
        },
    )
    _write_audio_meta(step_plan.audio_dir, step_plan.variant, ids, plan, ckpt)


def _write_measure_dir(
    measure_dir: Path,
    variant: str,
    ids: tuple[str, ...],
    phrases_sha: str,
    *,
    result_path: Path | None = None,
    audio_dir: Path | None = None,
    wer: float = 0.0,
    sim_best: float = 0.675,
    sim_centroid: float = 0.729,
    nisqa: float = 4.17,
    f0: float = 212.5,
    speaker: float = 0.91,
) -> None:
    measure_dir.mkdir(parents=True, exist_ok=True)
    result_sha = _sha(result_path.read_bytes()) if result_path is not None else None
    wav_shas = (
        {pid: _sha((audio_dir / f"{pid}.wav").read_bytes()) for pid in ids}
        if audio_dir is not None
        else {}
    )
    rows = [
        {
            "id": pid,
            "seed": 1234 * 1000 + idx,
            "ref": "фраза",
            "hyp": "фраза",
            "wer": {"S": 0, "D": 0, "I": 0, "ref_words": 1, "wer_pct": wer},
            "cer": {"edits": 0, "ref_chars": 5, "hyp_chars": 5, "cer_pct": 0.0},
            "sim": {"sim_best": sim_best, "sim_centroid": sim_centroid},
            "metrics": {
                "nisqa_mos": nisqa,
                "f0_median_hz": f0,
                "speaker_drift_min_to_full_cos": speaker,
                "duration_s": 2.5,
            },
            "flags": [],
            "errors": [],
        }
        for idx, pid in enumerate(ids)
    ]
    (measure_dir / "measurements.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8", newline="\n"
    )
    _write_json(measure_dir / "profiles.json", {"kind": "eval_extended_profiles", "schema_version": 1, "groups": {}})
    _write_json(
        measure_dir / "run.json",
        {
            "schema_version": 1,
            "kind": "eval_extended_measure",
            "variant": variant,
            "seed": protocol.PROTOCOL["seed"],
            "n_phrases": len(ids),
            "phrases": list(ids),
            "phrases_sha256": phrases_sha,
            "audio_dir": str(audio_dir) if audio_dir is not None else None,
            "inputs": {
                "result": {
                    "path": str(result_path) if result_path is not None else None,
                    "sha256": result_sha,
                },
                "phrases": {"path": None, "sha256": phrases_sha},
            },
            "generation": {
                "per_phrase_seeds": {pid: protocol.PROTOCOL["seed"] * 1000 + idx for idx, pid in enumerate(ids)},
                "wav_sha256": wav_shas,
            },
            "outputs": ["run.json", "measurements.jsonl", "profiles.json"],
            "summary": {
                "wer": {"micro_pct": wer},
                "cer": {"micro_pct": 0.0},
                "sim": {"best_mean": sim_best, "centroid_mean": sim_centroid},
                "audio": {
                    "metrics": {
                        "nisqa_mos": {"n": len(ids), "mean": nisqa},
                        "f0_median_hz": {"n": len(ids), "mean": f0},
                        "speaker_drift_min_to_full_cos": {"n": len(ids), "mean": speaker},
                        "speaker_drift_mean_adjacent_cos": {"n": len(ids), "mean": speaker + 0.01},
                        "duration_s": {"n": len(ids), "mean": 2.5},
                    },
                    "errors_by_kind": {"unavailable": 0, "error": 0, "not_applicable": 0, "other": 0},
                },
            },
        },
    )


def _populate_valid_outputs(repo: Path, plan: eval_plan.EvalPlan, ids: tuple[str, ...]) -> None:
    for step_plan in plan.steps_plan:
        _write_result(plan, step_plan, ids)
        _write_measure_dir(
            step_plan.measure_dir,
            step_plan.variant,
            ids,
            plan.phrases_sha256,
            result_path=step_plan.result_path,
            audio_dir=step_plan.audio_dir,
            sim_best=0.675 + step_plan.step / 1_000_000,
        )


def _ok_payload(repo: Path, run_id: str = RUN_ID) -> str:
    return json.dumps(worker.inspect_run(repo, run_id))


def _dry_runner(repo: Path, run_id: str = RUN_ID):
    def runner(argv: list[str], input_text: str | None) -> transport.CommandResult:
        assert any("mita.remote.evaluation.worker" in token for token in argv)
        assert "--inspect" in argv[-1]
        return transport.CommandResult(0, _ok_payload(repo, run_id), "", tuple(argv))

    return runner


def test_protocol_constants_and_expected_steps_from_configs() -> None:
    assert protocol.PROTOCOL["instruct"] == "mita"
    assert protocol.PROTOCOL["language"] == "ru"
    assert protocol.PROTOCOL["num_step"] == 64
    assert protocol.PROTOCOL["guidance_scale"] == 2.0
    assert protocol.PROTOCOL["t_shift"] == 0.1
    assert protocol.PROTOCOL["seed"] == 1234
    assert protocol.PROTOCOL["n_phrases"] == 20
    assert protocol.variant_for("runs-1", 400) == "runs-1-s400"
    repo_root = Path(__file__).resolve().parents[1]
    smoke = json.loads((repo_root / "configs" / "train_config_smoke.json").read_text(encoding="utf-8"))
    assert checkpoints.expected_checkpoint_steps(smoke["steps"], smoke["save_steps"]) == [30, 60]
    v2 = json.loads((repo_root / "configs" / "train_config_mita_v2_dropout_0.json").read_text(encoding="utf-8"))
    assert checkpoints.expected_checkpoint_steps(2400, v2["save_steps"]) == list(range(200, 2401, 200))
    assert checkpoints.expected_checkpoint_steps(v2["steps"], v2["save_steps"]) == list(range(200, 4801, 200))


def test_run_id_and_root_validation() -> None:
    assert paths.validate_run_id("v2_base-2400-20261228T120000Z") == "v2_base-2400-20261228T120000Z"
    for bad in ("", "../x", "a/b", "a\\b", ".", "..", "trail."):
        with pytest.raises(paths.PathError):
            paths.validate_run_id(bad)
    with pytest.raises(paths.PathError):
        paths.normalize_root("relative/root")


def test_resolve_hf_snapshot_fallback_primary_and_ambiguous(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    assert protocol.resolve_hf_snapshot(repo) == (protocol.MODEL_NAME, "hf_repo_id_offline_fallback")
    snapshots = repo / "artifacts" / "cache" / "hf" / "hub" / "models--k2-fsa--OmniVoice" / "snapshots"
    s1 = snapshots / "rev1"
    s1.mkdir(parents=True)
    (s1 / "config.json").write_text("{}", encoding="utf-8")
    ref, source = protocol.resolve_hf_snapshot(repo)
    assert ref == s1.resolve().as_posix()
    assert source.startswith("hf_cache:")
    s2 = snapshots / "rev2"
    s2.mkdir()
    (s2 / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(Exception, match="ambiguous"):
        protocol.resolve_hf_snapshot(repo)


def test_command_builders_exact_protocol_args_and_env(tmp_path: Path) -> None:
    repo, ids, _ = _setup_repo(tmp_path, steps=200, save_steps=200)
    plan = _plan(repo)
    step_plan = plan.steps_plan[0]
    vendor_py = str(repo / "vendor" / "OmniVoice" / ".venv" / "bin" / "python")
    cmd = generate.build_run_eval_command(
        plan.repo_root,
        VARIANT_200,
        step_plan.checkpoint.checkpoint,
        step_plan.audio_root,
        step_plan.results_dir,
        plan.base_model,
    )
    expected = [
        vendor_py,
        "-m",
        "mita.eval.run_eval",
        "--variant",
        VARIANT_200,
        "--instruct",
        "mita",
        "--phrases",
        str(repo / "eval" / "phrases.jsonl"),
        "--audio-root",
        str(plan.eval_base / "run_eval" / "audio"),
        "--results-dir",
        str(plan.eval_base / "run_eval" / "results"),
        "--seed",
        "1234",
        "--lora-adapter",
        str(step_plan.checkpoint.checkpoint),
        "--base-model",
        plan.base_model,
        "--num-step",
        "64",
        "--guidance-scale",
        "2.0",
        "--t-shift",
        "0.1",
        "--device",
        "cuda:0",
    ]
    assert cmd == expected
    assert "--reuse-audio" not in cmd
    assert generate.build_run_eval_command(
        plan.repo_root,
        VARIANT_200,
        step_plan.checkpoint.checkpoint,
        step_plan.audio_root,
        step_plan.results_dir,
        plan.base_model,
        reuse_audio=True,
    ) == [*expected, "--reuse-audio"]

    measure_cmd = measure.build_measure_command(
        plan.repo_root, step_plan.audio_dir, step_plan.result_path, step_plan.measure_dir
    )
    assert measure_cmd == [
        str(repo / "artifacts" / "cache" / "eval_v2" / ".venv" / "bin" / "python"),
        "-m",
        "mita.eval.extended",
        "measure",
        "--audio-dir",
        str(step_plan.audio_dir),
        "--result",
        str(step_plan.result_path),
        "--phrases",
        str(repo / "eval" / "phrases.jsonl"),
        "--refs",
        str(repo / "eval" / "sim_refs.json"),
        "--manifest",
        str(repo / "artifacts" / "runs" / "data_quality" / "20261227T182906Z-derived" / "manifest.jsonl"),
        "--audio-root",
        str(repo / "artifacts" / "inputs" / "dataset"),
        "--f0",
        "--speaker-dir",
        str(repo / "artifacts" / "cache" / "eval_v2" / "models" / "tts_eval_models"),
        "--nisqa-dir",
        str(repo / "artifacts" / "cache" / "eval_v2" / "models" / "nisqa"),
        "--out",
        str(step_plan.measure_dir),
        "--write",
    ]
    env = results.build_env(repo)
    assert str(repo) in env["PYTHONPATH"] and "vendor" in env["PYTHONPATH"]
    assert Path(env["HF_HOME"]) == repo / "artifacts" / "cache" / "hf"
    assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == env["HF_DATASETS_OFFLINE"] == "1"


def test_plan_preflight_reports_all_assets_and_problems(tmp_path: Path) -> None:
    repo, _, _ = _setup_repo(tmp_path, steps=200, save_steps=200)
    plan = _plan(repo)
    assert plan.preflight["ok"] is True, plan.preflight["problems"]
    for key in (
        "project_layout",
        "refs",
        "phrases",
        "frozen",
        "manifest",
        "dataset_audio_root",
        "speaker_dir",
        "nisqa_dir",
        "vendor_eval_models",
        "base_snapshot",
        "vendor_python",
        "eval_v2_python",
        "project_python",
        "train_run_dir",
    ):
        assert plan.preflight[key] is True, key
    assert plan.base_model != protocol.MODEL_NAME
    for rel in (
        ("vendor", "eval_models", "speaker_similarity", "wavlm_large_finetune.pth"),
        ("vendor", "eval_models", "speaker_similarity", "wavlm_large", "wavlm_large.pt"),
        ("artifacts", "cache", "eval_v2", "models", "nisqa", "src", "weights", "nisqa.tar"),
        ("artifacts", "runs", "data_quality", "20261227T182906Z-derived", "manifest.jsonl"),
    ):
        (repo.joinpath(*rel)).unlink()
    plan2 = _plan(repo)
    assert plan2.preflight["ok"] is False
    assert plan2.preflight["vendor_eval_models"] is False
    assert plan2.preflight["nisqa_dir"] is False
    assert plan2.preflight["manifest"] is False
    joined = " | ".join(plan2.preflight["problems"])
    assert "vendor/eval_models" in joined and "NISQA" in joined and "dev profile manifest" in joined


def test_validate_existing_result_measure_and_metrics(tmp_path: Path) -> None:
    repo, ids, _ = _setup_repo(tmp_path, steps=200, save_steps=200)
    plan = _plan(repo)
    step_plan = plan.steps_plan[0]
    assert validation.validate_existing_result(plan, step_plan, _adapter_sha(step_plan.checkpoint.checkpoint))
    assert validation.validate_existing_measure(plan, step_plan.measure_dir, step_plan.variant)
    _write_result(plan, step_plan, ids)
    _write_measure_dir(
        step_plan.measure_dir, step_plan.variant, ids, plan.phrases_sha256,
        result_path=step_plan.result_path, audio_dir=step_plan.audio_dir,
        wer=0.5, sim_best=0.68, sim_centroid=0.73, nisqa=4.2, f0=210.0, speaker=0.9,
    )
    sha = _adapter_sha(step_plan.checkpoint.checkpoint)
    assert validation.validate_existing_result(plan, step_plan, sha) == []
    assert validation.validate_existing_measure(plan, step_plan.measure_dir, step_plan.variant) == []
    step_metrics = metrics.collect_step_metrics(step_plan)
    assert step_metrics["wer_pct"] == 0.5
    assert step_metrics["sim_best"] == pytest.approx(0.68)
    assert step_metrics["sim_centroid"] == pytest.approx(0.73)
    assert step_metrics["nisqa_mos"] == pytest.approx(4.2)
    assert step_metrics["f0_median_hz"] == pytest.approx(210.0)
    assert step_metrics["speaker_drift_min_to_full_cos"] == pytest.approx(0.9)
    assert step_metrics["duration_s"] == pytest.approx(2.5)
    assert step_metrics["source"] == "measure"
    assert not any(key.startswith("delta_") for key in step_metrics)
    result_doc = json.loads(step_plan.result_path.read_text(encoding="utf-8"))
    result_doc["variant"] = "wrong"
    _write_json(step_plan.result_path, result_doc)
    problems = validation.validate_existing_result(plan, step_plan, sha)
    assert problems and "variant" in problems[0]
    assert validation.result_partial_reason(step_plan.result_path) is None
    step_plan.result_path.write_text("{broken", encoding="utf-8")
    assert validation.result_partial_reason(step_plan.result_path) is not None
    (step_plan.measure_dir / "measurements.jsonl").unlink()
    assert validation.measure_partial_reason(step_plan.measure_dir) is not None


def test_execute_reuses_complete_valid_outputs_and_writes_reports(tmp_path: Path) -> None:
    repo, ids, _ = _setup_repo(tmp_path, steps=400, save_steps=200)
    plan = _plan(repo)
    _populate_valid_outputs(repo, plan, ids)

    def runner(cmd, cwd, env, log_path):
        raise AssertionError("runner must not be called when outputs are reused")

    summary, code = worker.execute_eval(repo, RUN_ID, runner=runner)
    assert code == 0, summary["failures"]
    assert summary["overall_status"] == "ok"
    assert summary["failures"] == []
    assert summary["run_id"] == RUN_ID
    assert "baseline_run_id" not in summary
    assert "intra_run_compare" not in summary
    for step_rec in summary["steps"]:
        assert step_rec["stages"]["run_eval"]["status"] == "reused"
        assert step_rec["stages"]["measure"]["status"] == "reused"
        assert step_rec["metrics"]["wer_pct"] == 0.0
        assert step_rec["metrics"]["nisqa_mos"] == pytest.approx(4.17)
        assert step_rec["metrics"]["f0_median_hz"] == pytest.approx(212.5)
        assert step_rec["metrics"]["speaker_drift_min_to_full_cos"] == pytest.approx(0.91)
        assert not any(key.startswith("delta_") for key in step_rec["metrics"])
    report_dir = plan.report_dir
    assert (report_dir / "report.md").is_file()
    assert (report_dir / "summary.json").is_file()
    assert (report_dir / "checkpoints.csv").is_file()
    md = (report_dir / "report.md").read_text(encoding="utf-8")
    assert "| 200 | 0.00 | 0.6752 | 0.7290 | 4.1700 | 212.50 | 0.9100 | reused (0.0s) | reused (0.0s) |" in md
    assert "Δ" not in md and "compare_baseline" not in md and "delta_" not in md
    saved = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["kind"] == protocol.SUITE_KIND
    assert saved["overall_status"] == "ok"
    assert saved["steps"][0]["metrics"]["sim_best"] == pytest.approx(0.6752)
    rows = list(csv.DictReader(io.StringIO((report_dir / "checkpoints.csv").read_text(encoding="utf-8"))))
    assert list(rows[0].keys()) == [
        "step", "checkpoint_status", "run_eval_status", "measure_status", "wer_pct", "sim_best",
        "sim_centroid", "nisqa_mos", "f0_median_hz", "speaker_drift_min_to_full_cos",
        "duration_run_eval_s", "duration_measure_s", "error",
    ]
    assert [row["step"] for row in rows] == ["200", "400"]
    assert rows[0]["wer_pct"] == "0"
    assert rows[0]["sim_best"] == "0.6752"


def test_run_eval_failure_is_structured_and_does_not_invent_metrics(tmp_path: Path) -> None:
    repo, _, _ = _setup_repo(tmp_path, steps=200, save_steps=200)
    plan = _plan(repo)
    calls: list[list[str]] = []

    def failing_runner(cmd, cwd, env, log_path):
        calls.append(cmd)
        return 1, 0.25

    summary, code = worker.execute_eval(repo, RUN_ID, runner=failing_runner)
    assert code == 1
    assert len(calls) == 1
    step_rec = summary["steps"][0]
    assert step_rec["stages"]["run_eval"]["status"] == "failed"
    assert "exited 1" in step_rec["stages"]["run_eval"]["error"]
    assert step_rec["stages"]["measure"]["status"] == "skipped"
    assert summary["overall_status"] == "failed"
    assert summary["failures"]
    for key in ("wer_pct", "sim_best", "sim_centroid", "nisqa_mos", "f0_median_hz", "speaker_drift_min_to_full_cos"):
        assert step_rec["metrics"][key] is None
    md = (plan.report_dir / "report.md").read_text(encoding="utf-8")
    row = next(line for line in md.splitlines() if line.startswith("| 200 |"))
    expected_cells = (
        "| 200 |  |  |  |  |  |  | failed (0.2s) | skipped: run_eval result unavailable | complete | "
        "run_eval: run_eval exited 1 |"
    )
    assert expected_cells in row
    rows = list(csv.DictReader(io.StringIO((plan.report_dir / "checkpoints.csv").read_text(encoding="utf-8"))))
    assert rows[0]["run_eval_status"] == "failed"
    assert rows[0]["measure_status"] == "skipped"
    assert rows[0]["wer_pct"] == "" and rows[0]["sim_best"] == "" and rows[0]["nisqa_mos"] == ""
    assert rows[0]["error"].startswith("run_eval:")
    assert rows[0]["duration_run_eval_s"] == "0.25"


def test_quarantine_partial_artifacts_and_resume_reuses(tmp_path: Path) -> None:
    repo, ids, _ = _setup_repo(tmp_path, steps=200, save_steps=200)
    plan = _plan(repo)
    step_plan = plan.steps_plan[0]
    step_plan.audio_dir.mkdir(parents=True)
    (step_plan.audio_dir / "p01.wav").write_bytes(b"partial-wav")
    step_plan.result_path.parent.mkdir(parents=True, exist_ok=True)
    step_plan.result_path.write_text("{not json", encoding="utf-8")
    step_plan.measure_dir.mkdir(parents=True)
    (step_plan.measure_dir / "measurements.jsonl").write_text("", encoding="utf-8")
    calls: list[list[str]] = []

    def runner(cmd, cwd, env, log_path):
        calls.append(cmd)
        if "mita.eval.run_eval" in cmd:
            _write_result(plan, step_plan, ids)
            return 0, 0.1
        if "measure" in cmd:
            _write_measure_dir(
                step_plan.measure_dir, step_plan.variant, ids, plan.phrases_sha256,
                result_path=step_plan.result_path, audio_dir=step_plan.audio_dir, sim_best=0.68,
            )
            return 0, 0.2
        raise AssertionError(f"unexpected command: {cmd}")

    summary, code = worker.execute_eval(repo, RUN_ID, runner=runner)
    assert code == 0, summary["failures"]
    assert len(calls) == 2
    assert len(summary["quarantine"]) == 3
    moved_from = {entry["path"] for entry in summary["quarantine"]}
    assert str(step_plan.audio_dir) in moved_from
    assert str(step_plan.result_path) in moved_from
    assert str(step_plan.measure_dir) in moved_from
    for entry in summary["quarantine"]:
        dest = Path(entry["quarantined_to"])
        assert dest.is_file() or dest.is_dir()
        assert dest.parent == plan.eval_base / "quarantine"
    md = (plan.report_dir / "report.md").read_text(encoding="utf-8")
    assert "## Quarantine" in md
    assert validation.validate_existing_result(
        plan, step_plan, _adapter_sha(step_plan.checkpoint.checkpoint)
    ) == []
    # Resume: every artifact is now valid and reused without running subprocesses.
    summary2, code2 = worker.execute_eval(repo, RUN_ID, runner=lambda *a: (_ for _ in ()).throw(AssertionError()))
    assert code2 == 0
    assert summary2["quarantine"] == []
    assert summary2["steps"][0]["stages"]["run_eval"]["status"] == "reused"
    assert summary2["steps"][0]["stages"]["measure"]["status"] == "reused"


def test_invalid_complete_result_is_quarantined_and_rerun_with_reuse_audio(tmp_path: Path) -> None:
    repo, ids, _ = _setup_repo(tmp_path, steps=200, save_steps=200)
    plan = _plan(repo)
    step_plan = plan.steps_plan[0]
    _write_result(plan, step_plan, ids)
    _write_measure_dir(
        step_plan.measure_dir, step_plan.variant, ids, plan.phrases_sha256,
        result_path=step_plan.result_path, audio_dir=step_plan.audio_dir,
    )
    doc = json.loads(step_plan.result_path.read_text(encoding="utf-8"))
    doc["variant"] = "conflict"
    _write_json(step_plan.result_path, doc)
    calls: list[list[str]] = []

    def runner(cmd, cwd, env, log_path):
        calls.append(cmd)
        if "mita.eval.run_eval" in cmd:
            _write_result(plan, step_plan, ids)
            return 0, 0.1
        raise AssertionError(f"unexpected command: {cmd}")

    summary, code = worker.execute_eval(repo, RUN_ID, runner=runner)
    assert code == 0, summary["failures"]
    assert len(calls) == 1
    assert "--reuse-audio" in calls[0]
    stages = summary["steps"][0]["stages"]
    assert stages["run_eval"]["status"] == "ok"
    assert stages["run_eval"]["quarantined"][0]["stage"] == "run_eval_result"
    assert stages["measure"]["status"] == "reused"
    assert len(summary["quarantine"]) == 1


def test_missing_checkpoint_is_explicit_error_and_worker_does_not_run_subset(tmp_path: Path) -> None:
    repo, _, _ = _setup_repo(tmp_path, steps=400, save_steps=200)
    train = repo / "artifacts" / "runs" / "train" / RUN_ID
    (train / "checkpoint-400" / "adapter_model.safetensors").unlink()
    payload = worker.inspect_run(repo, RUN_ID)
    assert payload["ok"] is False
    assert isinstance(payload["plan"], dict)
    assert payload["plan"]["steps_plan"][1]["checkpoint_status"] == "incomplete"
    assert "expected checkpoints incomplete" in payload["error"]
    assert "step 400: checkpoint incomplete" in payload["error"]
    captured = io.StringIO()
    import contextlib

    with contextlib.redirect_stderr(captured):
        code = run_eval.main([RUN_ID], runner=_dry_runner(repo))
    assert code == 2
    assert "expected checkpoints incomplete" in captured.getvalue()

    calls: list[list[str]] = []
    summary, wcode = worker.execute_eval(repo, RUN_ID, runner=lambda *a: calls.append(a) or (0, 0.0))
    assert wcode == 1
    assert calls == []
    assert summary["overall_status"] == "failed"
    assert summary["steps"][0]["stages"]["run_eval"]["status"] == "skipped"
    assert summary["steps"][1]["checkpoint_status"] == "incomplete"
    assert any("checkpoint incomplete" in item for item in summary["failures"])
    assert (eval_plan.build_plan(repo, RUN_ID).report_dir / "report.md").is_file()


def test_train_result_not_ok_is_explicit_error(tmp_path: Path) -> None:
    repo, _, _ = _setup_repo(tmp_path, steps=200, save_steps=200, train_status="failed")
    payload = worker.inspect_run(repo, RUN_ID)
    assert payload["ok"] is False and payload["plan"] is None
    assert "training did not complete successfully" in payload["error"]
    assert "train.result.json" in payload["error"]
    assert "failed" in payload["error"]
    captured = io.StringIO()
    import contextlib

    with contextlib.redirect_stderr(captured):
        code = run_eval.main([RUN_ID], runner=_dry_runner(repo))
    assert code == 2
    assert "training did not complete successfully" in captured.getvalue()
    summary, wcode = worker.execute_eval(repo, RUN_ID, runner=lambda *a: (0, 0.0))
    assert wcode == 2
    assert summary["overall_status"] == "failed"
    assert any("training did not complete successfully" in item for item in summary["failures"])
    report_dir = repo / "artifacts" / "runs" / "experiments" / RUN_ID / "report"
    assert (report_dir / "summary.json").is_file()


def test_preflight_failure_gates_execution_and_writes_report(tmp_path: Path) -> None:
    repo, _, _ = _setup_repo(tmp_path, steps=200, save_steps=200)
    (repo / "vendor" / "eval_models" / "speaker_similarity" / "wavlm_large_finetune.pth").unlink()
    plan = _plan(repo)
    assert plan.preflight["ok"] is False

    def runner(cmd, cwd, env, log_path):
        raise AssertionError("preflight gate must prevent stage execution")

    summary, code = worker.execute_eval(repo, RUN_ID, runner=runner)
    assert code == 1
    assert summary["overall_status"] == "failed"
    assert any("preflight failed" in item for item in summary["failures"])
    assert summary["steps"][0]["stages"]["run_eval"]["status"] == "skipped"
    assert summary["steps"][0]["metrics"]["wer_pct"] is None
    assert (plan.report_dir / "report.md").is_file()
    assert not (plan.eval_base / "run_eval").exists()


def test_dry_run_cli_prints_plan_and_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo, _, _ = _setup_repo(tmp_path, steps=400, save_steps=200)
    code = run_eval.main([RUN_ID], runner=_dry_runner(repo))
    assert code == 0
    out = capsys.readouterr().out
    assert "DRY-RUN" in out
    assert "steps: 200, 400" in out
    assert "preflight: OK" in out
    for expected in (
        "eval_base:",
        "run_eval_audio_root:",
        "run_eval_results_dir:",
        "measure_root:",
        "logs_root:",
        "quarantine_root:",
        "report_dir:",
        "eval_result:",
        "eval_log:",
        "[plan] step=200 variant=exp-1-s200 checkpoint=complete",
        "run_eval_s200.log",
        "measure_s200.log",
    ):
        assert expected in out, expected
    assert not (repo / "artifacts" / "runs" / "eval" / RUN_ID).exists()
    assert not (repo / "artifacts" / "runs" / "experiments" / RUN_ID / "report").exists()


def test_write_cli_launches_detached_worker_with_isolation_env(capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[list[str]] = []

    def runner(argv: list[str], input_text: str | None) -> transport.CommandResult:
        seen.append(argv)
        return transport.CommandResult(0, "4242\n", "", tuple(argv))

    code = run_eval.main([RUN_ID, "--write"], runner=runner)
    assert code == 0
    assert len(seen) == 1
    ssh_argv = seen[0]
    assert ssh_argv[-2] == paths.DEFAULT_HOST
    script = ssh_argv[-1]
    assert "mita.remote.evaluation.worker" in script
    assert "--repo-root /deploy/train/omnivoice" in script
    assert f"--run-id {RUN_ID}" in script
    assert "eval.log" in script and "eval.pid" in script
    assert "HF_HUB_OFFLINE=1" in script
    out = capsys.readouterr().out
    assert "eval worker launched" in out
    assert "4242" in out
    assert f"/deploy/train/omnivoice/artifacts/logs/{RUN_ID}/eval.log" in out
    assert f"/deploy/train/omnivoice/artifacts/runs/experiments/{RUN_ID}/eval.result.json" in out
    assert "monitor: ssh work-ai 'tail -n 80" in out


def test_worker_entry_uses_jobs_run_worker_and_writes_result_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, ids, _ = _setup_repo(tmp_path, steps=200, save_steps=200)
    plan = _plan(repo)
    _populate_valid_outputs(repo, plan, ids)
    # Simulate the executed child writing the report/summary.
    summary, _ = worker.execute_eval(repo, RUN_ID, runner=lambda *a: (0, 0.0))
    captured: dict[str, object] = {}

    def fake_run_worker(repo_root, run_id, kind, result_file, command, **kwargs):
        captured.update(
            repo_root=Path(repo_root), run_id=run_id, kind=kind, result_file=Path(result_file),
            command=list(command), kwargs=kwargs,
        )
        doc = {
            "status": "ok",
            "exit_code": 0,
            "started_at": "2026-12-29T00:00:00+00:00",
            "finished_at": "2026-12-29T00:01:00+00:00",
            "error": None,
            "run_id": run_id,
            "kind": kind,
        }
        Path(result_file).parent.mkdir(parents=True, exist_ok=True)
        Path(result_file).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        return doc

    monkeypatch.setattr(jobs, "run_worker", fake_run_worker)
    code = worker.run_worker_eval(repo, RUN_ID)
    assert code == 0
    assert captured["kind"] == "eval"
    assert captured["run_id"] == RUN_ID
    result_file = Path(captured["result_file"])
    assert result_file == repo / "artifacts" / "runs" / "experiments" / RUN_ID / "eval.result.json"
    command = captured["command"]
    assert "mita.remote.evaluation.worker" in command and "--execute" in command
    kwargs = captured["kwargs"]
    assert Path(kwargs["cwd"]) == repo
    assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
    saved = json.loads(result_file.read_text(encoding="utf-8"))
    assert saved["status"] == "ok"
    assert saved["overall_status"] == "ok"
    assert saved["steps"][0]["step"] == 200
    assert saved["steps"][0]["run_eval_status"] == "reused"
    assert saved["report"]["report_dir"] == str(plan.report_dir)
    # Failed summary must mark the result failed with an explicit error.
    summary["overall_status"] = "failed"
    summary["failures"] = ["step 200: run_eval failed: boom"]
    report.write_report(plan, summary)

    def fake_failed(repo_root, run_id, kind, result_file, command, **kwargs):
        doc = {
            "status": "failed", "exit_code": 1, "started_at": "t0", "finished_at": "t1",
            "error": "command exited with 1", "run_id": run_id, "kind": kind,
        }
        Path(result_file).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        return doc

    monkeypatch.setattr(jobs, "run_worker", fake_failed)
    assert worker.run_worker_eval(repo, RUN_ID) == 1
    failed = json.loads(result_file.read_text(encoding="utf-8"))
    assert failed["status"] == "failed"
    assert failed["overall_status"] == "failed"
    assert "run_eval failed: boom" in failed["error"]


@pytest.mark.parametrize(
    "case",
    ["seed", "instruct", "adapter", "phrases", "per_phrase_seed", "missing_wav", "wav_hash"],
)
def test_invalid_audio_dir_is_quarantined_and_regenerated(tmp_path: Path, case: str) -> None:
    repo, ids, _ = _setup_repo(tmp_path, steps=200, save_steps=200)
    plan = _plan(repo)
    step_plan = plan.steps_plan[0]
    _write_audio_meta(step_plan.audio_dir, step_plan.variant, ids, plan, step_plan.checkpoint.checkpoint)
    meta_path = step_plan.audio_dir / "generation_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if case == "seed":
        meta["seed"] = 9999
    elif case == "instruct":
        meta["instruct"] = "someone else"
    elif case == "adapter":
        meta["adapter_sha256"] = "0" * 64
    elif case == "phrases":
        meta["phrases_sha256"] = "0" * 64
    elif case == "per_phrase_seed":
        meta["per_phrase"][0]["seed"] = 1
    elif case == "missing_wav":
        (step_plan.audio_dir / f"{ids[0]}.wav").unlink()
    elif case == "wav_hash":
        (step_plan.audio_dir / f"{ids[0]}.wav").write_bytes(b"tampered")
    _write_json(meta_path, meta)
    calls: list[list[str]] = []

    def runner(cmd, cwd, env, log_path):
        calls.append(cmd)
        if "mita.eval.run_eval" in cmd:
            assert "--reuse-audio" not in cmd
            _write_result(plan, step_plan, ids)
            return 0, 0.1
        if "mita.eval.extended" in cmd:
            _write_measure_dir(
                step_plan.measure_dir, step_plan.variant, ids, plan.phrases_sha256,
                result_path=step_plan.result_path, audio_dir=step_plan.audio_dir,
            )
            return 0, 0.2
        raise AssertionError(f"unexpected command: {cmd}")

    summary, code = worker.execute_eval(repo, RUN_ID, runner=runner)
    assert code == 0, summary["failures"]
    audio_quarantine = [entry for entry in summary["quarantine"] if entry["stage"] == "audio_dir"]
    assert len(audio_quarantine) == 1
    assert audio_quarantine[0]["path"] == str(step_plan.audio_dir)
    assert Path(audio_quarantine[0]["quarantined_to"]).is_dir()
    assert calls and "--reuse-audio" not in calls[0]
    assert summary["steps"][0]["stages"]["run_eval"]["status"] == "ok"
    assert validation.validate_existing_result(
        plan, step_plan, _adapter_sha(step_plan.checkpoint.checkpoint)
    ) == []


@pytest.mark.parametrize("recorded_mismatch", [True, False])
def test_audio_reuse_checks_sim_refs_anchor(tmp_path: Path, recorded_mismatch: bool) -> None:
    from mita.eval.speaker_sim import refs_sha256

    repo, ids, _ = _setup_repo(tmp_path, steps=200, save_steps=200)
    plan = _plan(repo)
    step_plan = plan.steps_plan[0]
    _write_audio_meta(step_plan.audio_dir, step_plan.variant, ids, plan, step_plan.checkpoint.checkpoint)
    current_refs_sha = refs_sha256(json.loads(plan.refs.read_text(encoding="utf-8"))["refs"])
    recorded_sha = "0" * 64 if recorded_mismatch else current_refs_sha
    _write_json(
        step_plan.results_dir / "other-variant.json",
        {"variant": "other-variant", "sim": {"refs": {"refs_sha256": recorded_sha}}},
    )
    calls: list[list[str]] = []

    def runner(cmd, cwd, env, log_path):
        calls.append(cmd)
        if "mita.eval.run_eval" in cmd:
            _write_result(plan, step_plan, ids)
            return 0, 0.1
        if "mita.eval.extended" in cmd:
            _write_measure_dir(
                step_plan.measure_dir, step_plan.variant, ids, plan.phrases_sha256,
                result_path=step_plan.result_path, audio_dir=step_plan.audio_dir,
            )
            return 0, 0.2
        raise AssertionError(f"unexpected command: {cmd}")

    summary, code = worker.execute_eval(repo, RUN_ID, runner=runner)
    assert code == 0, summary["failures"]
    audio_quarantine = [entry for entry in summary["quarantine"] if entry["stage"] == "audio_dir"]
    if recorded_mismatch:
        assert len(audio_quarantine) == 1
        assert "--reuse-audio" not in calls[0]
    else:
        assert audio_quarantine == []
        assert "--reuse-audio" in calls[0]
    assert summary["steps"][0]["stages"]["run_eval"]["status"] == "ok"


def test_valid_audio_without_result_is_reused(tmp_path: Path) -> None:
    repo, ids, _ = _setup_repo(tmp_path, steps=200, save_steps=200)
    plan = _plan(repo)
    step_plan = plan.steps_plan[0]
    _write_audio_meta(step_plan.audio_dir, step_plan.variant, ids, plan, step_plan.checkpoint.checkpoint)
    calls: list[list[str]] = []

    def runner(cmd, cwd, env, log_path):
        calls.append(cmd)
        if "mita.eval.run_eval" in cmd:
            assert "--reuse-audio" in cmd
            _write_result(plan, step_plan, ids)
            return 0, 0.1
        if "mita.eval.extended" in cmd:
            _write_measure_dir(
                step_plan.measure_dir, step_plan.variant, ids, plan.phrases_sha256,
                result_path=step_plan.result_path, audio_dir=step_plan.audio_dir,
            )
            return 0, 0.2
        raise AssertionError(f"unexpected command: {cmd}")

    summary, code = worker.execute_eval(repo, RUN_ID, runner=runner)
    assert code == 0, summary["failures"]
    assert len(calls) == 2 and "--reuse-audio" in calls[0]
    assert not any(entry["stage"] == "audio_dir" for entry in summary["quarantine"])
    assert summary["steps"][0]["stages"]["run_eval"]["status"] == "ok"


@pytest.mark.parametrize("case", ["recorded_result_sha", "current_result_changed", "recorded_wav_sha"])
def test_stale_measure_quarantined_and_recomputed(tmp_path: Path, case: str) -> None:
    repo, ids, _ = _setup_repo(tmp_path, steps=200, save_steps=200)
    plan = _plan(repo)
    step_plan = plan.steps_plan[0]
    _write_result(plan, step_plan, ids)
    _write_measure_dir(
        step_plan.measure_dir, step_plan.variant, ids, plan.phrases_sha256,
        result_path=step_plan.result_path, audio_dir=step_plan.audio_dir,
    )
    run_json = step_plan.measure_dir / "run.json"
    doc = json.loads(run_json.read_text(encoding="utf-8"))
    if case == "recorded_result_sha":
        doc["inputs"]["result"]["sha256"] = "0" * 64
        _write_json(run_json, doc)
    elif case == "recorded_wav_sha":
        doc["generation"]["wav_sha256"][ids[0]] = "0" * 64
        _write_json(run_json, doc)
    else:
        result_doc = json.loads(step_plan.result_path.read_text(encoding="utf-8"))
        result_doc["created"] = "2026-12-29T12:00:00+00:00"
        _write_json(step_plan.result_path, result_doc)
    calls: list[list[str]] = []

    def runner(cmd, cwd, env, log_path):
        calls.append(cmd)
        if "mita.eval.extended" in cmd:
            _write_measure_dir(
                step_plan.measure_dir, step_plan.variant, ids, plan.phrases_sha256,
                result_path=step_plan.result_path, audio_dir=step_plan.audio_dir,
            )
            return 0, 0.2
        raise AssertionError(f"unexpected command: {cmd}")

    summary, code = worker.execute_eval(repo, RUN_ID, runner=runner)
    assert code == 0, summary["failures"]
    assert len(calls) == 1
    measure_quarantine = [entry for entry in summary["quarantine"] if entry["stage"] == "measure"]
    assert len(measure_quarantine) == 1
    assert measure_quarantine[0]["path"] == str(step_plan.measure_dir)
    stages = summary["steps"][0]["stages"]
    assert stages["run_eval"]["status"] == "reused"
    assert stages["measure"]["status"] == "ok"
    summary2, code2 = worker.execute_eval(
        repo, RUN_ID, runner=lambda *a: (_ for _ in ()).throw(AssertionError("must reuse valid measure"))
    )
    assert code2 == 0
    assert summary2["quarantine"] == []
    assert summary2["steps"][0]["stages"]["measure"]["status"] == "reused"
