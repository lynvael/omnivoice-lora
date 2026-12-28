"""Offline tests for the audit stress suite, cases and worker protocols (no GPU)."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from mita import paths
from mita.audit import __main__ as audit_main
from mita.audit.cases import stress_v1
from mita.audit.cases.stress_v1 import ACUTE
from mita.audit.suites import stress as stress_suite
from mita.audit.workers import omnivoice_probe, omnivoice_tts

REPO_ROOT = Path(__file__).resolve().parents[1]
VENDOR_PYTHON = REPO_ROOT / "vendor" / "OmniVoice" / ".venv" / "Scripts" / "python.exe"
OFFLINE_ENV_VARS = (
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HF_HUB_DISABLE_TELEMETRY",
    "PYTHONDONTWRITEBYTECODE",
)
NETBLOCK_SITECUSTOMIZE = '''\
import builtins
import json
import os
import pathlib
import socket

_net_marker = os.environ.get("NETBLOCK_MARKER")
_env_marker = os.environ.get("ENV_IMPORT_MARKER")


def _blocked(*args, **kwargs):
    if _net_marker:
        pathlib.Path(_net_marker).write_text("network-attempted", encoding="utf-8")
    raise OSError("network access blocked by test")


socket.socket.connect = _blocked
socket.socket.connect_ex = _blocked
socket.create_connection = _blocked
socket.getaddrinfo = _blocked

if _env_marker:
    _orig_import = builtins.__import__
    _written = set()

    def _watching_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".", 1)[0]
        if root in {"torch", "transformers", "omnivoice"} and not _written:
            _written.add(root)
            values = {
                key: os.environ.get(key)
                for key in (
                    "HF_HUB_OFFLINE",
                    "TRANSFORMERS_OFFLINE",
                    "HF_HUB_DISABLE_TELEMETRY",
                    "PYTHONDONTWRITEBYTECODE",
                )
            }
            pathlib.Path(_env_marker).write_text(json.dumps(values), encoding="utf-8")
        return _orig_import(name, globals, locals, fromlist, level)

    builtins.__import__ = _watching_import
'''


def _strict_json_loads(line: str) -> Any:
    def reject(constant: str) -> Any:
        raise ValueError(f"non-finite JSON constant: {constant}")

    return json.loads(line, parse_constant=reject)


def _run_offline_worker(argv: list[str], stdin: bytes, tmp_path: Path) -> subprocess.CompletedProcess[bytes]:
    site_dir = tmp_path / "netblock_site"
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "sitecustomize.py").write_text(NETBLOCK_SITECUSTOMIZE, encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([str(site_dir), str(REPO_ROOT)])
    env["NETBLOCK_MARKER"] = str(tmp_path / "network_attempted.marker")
    env["ENV_IMPORT_MARKER"] = str(tmp_path / "env_import.json")
    for name in OFFLINE_ENV_VARS:
        env.pop(name, None)
    return subprocess.run(
        argv,
        input=stdin,
        capture_output=True,
        cwd=str(REPO_ROOT),
        env=env,
        timeout=240,
        check=False,
    )

HOMOGRAPH_EXPECTED = {
    "dorogoy": {"дорого́й", "доро́гой"},
    "zamok": {"за́мок", "замо́к"},
    "muka": {"мука́", "му́ка"},
    "stoit": {"стои́т", "сто́ит"},
    "plachu": {"пла́чу", "плачу́"},
    "uzhe": {"уже́", "у́же"},
    "ruki": {"ру́ки", "руки́"},
    "atlas": {"а́тлас", "атла́с"},
    "strelki": {"стре́лки", "стрелки́"},
    "propast": {"про́пасть", "пропа́сть"},
}


def _fake_probe(requests: list[dict[str, Any]], specs: list[dict[str, Any]]) -> dict[str, Any]:
    responses: dict[str, dict[str, Any]] = {}
    for request in requests:
        input_text = request["payload"]["input"]
        models = {}
        for spec in specs:
            models[spec["label"]] = {
                "status": "ok",
                "effective_params": {"input": input_text, "normalize_text": False},
                "effective_text": input_text,
                "text_token_ids": [1, len(input_text)],
                "decoded_text": input_text,
                "conditioning_input_shape": [1, 8, 2],
                "conditioning_input_sha256": "0" * 64,
                "target_len": 1,
                "style_token_count": 0,
            }
        responses[request["id"]] = {"id": request["id"], "status": "ok", "models": models}
    return {"responses": responses, "error": None, "returncode": 0, "stderr_tail": "", "parse_errors": []}


def _fake_ruaccent(requests: list[dict[str, Any]]) -> dict[str, Any]:
    responses = {
        request["id"]: {"id": request["id"], "status": "ok", "annotated_text": request["text"]}
        for request in requests
    }
    return {"responses": responses, "error": None, "returncode": 0, "stderr_tail": "", "parse_errors": []}


def _fake_tts(requests: list[dict[str, Any]], audio_dir: Path, params: dict[str, Any]) -> dict[str, Any]:
    responses: dict[str, dict[str, Any]] = {}
    for request in requests:
        filename = f"{request['id']}.wav"
        data = b"RIFF" + request["text"].encode("utf-8")
        (audio_dir / filename).write_bytes(data)
        responses[request["id"]] = {
            "id": request["id"],
            "status": "ok",
            "wav": filename,
            "wav_sha256": hashlib.sha256(data).hexdigest(),
            "wav_bytes": len(data),
            "wav_subtype": "FLOAT",
            "sample_rate": 24000,
            "samples": 240,
            "duration_s": 0.01,
            "rms": 0.1,
            "peak": 0.2,
            "wall_s": 0.01,
            "parameters": {"input": request["text"], "seed": params["seed"]},
            "runtime": {"torch": "stub"},
            "cuda_peak_allocated_mb": 10.0,
        }
    return {"responses": responses, "error": None, "returncode": 0, "stderr_tail": "", "parse_errors": []}



@pytest.fixture
def fake_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "fake_models"
    model_dir = root / "r16"
    base_dir = root / "base"
    adapter_dir = root / "adapter"
    for directory in (model_dir, base_dir):
        directory.mkdir(parents=True)
        (directory / "model.safetensors").write_bytes(b"fake-model")
        (directory / "tokenizer.json").write_text("{}", encoding="utf-8")
    adapter_dir.mkdir()
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake-adapter")
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    def fake_specs(base_snapshot: Any = None, r32_adapter: Any = None) -> list[dict[str, Any]]:
        specs = [
            {
                "label": "r16-2400",
                "role": "merged_full_r16_2400",
                "path": model_dir,
                "adapter": None,
                "instruct_mode": "mita",
                "patched_instruct_mode": False,
                "instruct_note": "production Mita model",
            },
            {
                "label": "clean-base",
                "role": "clean_base_snapshot",
                "path": base_dir,
                "adapter": None,
                "instruct_mode": "mita",
                "patched_instruct_mode": True,
                "instruct_note": (
                    "clean base snapshot: 'mita' is not a stock base instruct, patched via whitelist only"
                ),
            },
        ]
        if r32_adapter is not None:
            specs.append(
                {
                    "label": "r32-1200",
                    "role": "clean_base_plus_r32_lora_adapter",
                    "path": base_dir,
                    "adapter": adapter_dir,
                    "instruct_mode": "mita",
                    "patched_instruct_mode": True,
                    "instruct_note": "base + r32 adapter: patched 'mita'",
                }
            )
        return specs

    monkeypatch.setattr(stress_suite, "default_model_specs", fake_specs)
    monkeypatch.setattr(stress_suite.paths, "current_full_model_dir", lambda: model_dir)
    return root


def test_default_model_specs_omit_r32_without_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    current_full = tmp_path / "artifacts" / "models" / "build-x" / "models"
    monkeypatch.setattr(paths, "current_full_model_dir", lambda: current_full)
    base = tmp_path / "base_snapshot"
    specs = stress_suite.default_model_specs(base_snapshot=base)
    assert [spec["label"] for spec in specs] == ["r16-2400", "clean-base"]
    assert specs[0]["path"] == current_full
    assert not hasattr(stress_suite, "R32_ADAPTER_DEFAULT")

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    specs = stress_suite.default_model_specs(base_snapshot=base, r32_adapter=adapter)
    assert [spec["label"] for spec in specs] == ["r16-2400", "clean-base", "r32-1200"]
    assert specs[2]["adapter"] == adapter.resolve()

    with pytest.raises(stress_suite.StressError, match="--r32-adapter"):
        stress_suite.default_model_specs(base_snapshot=base, r32_adapter=tmp_path / "missing")


def test_stress_plan_reports_skipped_r32_model_and_requires_existing_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_dir = tmp_path / "runs"
    monkeypatch.setattr(stress_suite.paths, "current_full_model_dir", lambda: tmp_path / "models")
    base = tmp_path / "base_snapshot"
    plan = stress_suite.build_stress_plan(runs_dir_override=runs_dir, base_snapshot=base)
    assert [model["label"] for model in plan["models"]] == ["r16-2400", "clean-base"]
    assert plan["skipped_models"] == ["r32-1200"]
    assert "--r32-adapter DIR" in plan["skipped_models_note"]
    text = stress_suite.format_stress_plan(plan)
    assert "r32-1200 probe model skipped" in text
    assert "--r32-adapter DIR" in text
    assert "r32-1200:" not in text
    assert not runs_dir.exists()

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    plan = stress_suite.build_stress_plan(
        runs_dir_override=runs_dir,
        base_snapshot=base,
        r32_adapter=adapter,
    )
    assert [model["label"] for model in plan["models"]] == ["r16-2400", "clean-base", "r32-1200"]
    assert plan["skipped_models"] == []
    assert plan["skipped_models_note"] is None
    assert "probe model skipped" not in stress_suite.format_stress_plan(plan)

    out_dir = tmp_path / "out"
    with pytest.raises(stress_suite.StressError, match="--r32-adapter"):
        stress_suite.build_stress_plan(
            runs_dir_override=runs_dir,
            out_dir=out_dir,
            base_snapshot=base,
            r32_adapter=tmp_path / "missing_adapter",
        )
    assert not out_dir.exists()
    assert not runs_dir.exists()


# --------------------------------------------------------------------------- #
#  Cases and formats
# --------------------------------------------------------------------------- #

def test_builtin_cases_cover_pairs_dictionary_and_drafts() -> None:
    cases = stress_v1.builtin_cases()
    stress_v1.validate_cases(cases)
    assert len(cases) == 36
    pairs: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        if case["pool"] == "homographs":
            pairs.setdefault(case["pair_id"], []).append(case)
    assert set(pairs) == set(HOMOGRAPH_EXPECTED)
    for pair_id, expected in HOMOGRAPH_EXPECTED.items():
        assert len(pairs[pair_id]) >= 2
        assert {case["expected_stress"] for case in pairs[pair_id]} == expected
    targets = {case["target_word"] for case in cases if case["pool"] == "stress"}
    assert {"красивее", "звонит", "баловать", "договор", "каталог", "облегчить", "торты"} <= targets
    senses = " ".join(case["target_sense"] for case in pairs["dorogoy"])
    assert "обращение" in senses and "стоимость" in senses and "путь" in senses
    for case in cases:
        assert case["manually_verified"] is False
        assert case["annotation_source"] == "manual_draft"
        assert case["expected_stress"].count(ACUTE) == 1


def test_build_formats_a_to_e_for_zamok() -> None:
    case = next(c for c in stress_v1.builtin_cases() if c["case_id"] == "hom_zamok_b")
    formats = {item["format"]: item for item in stress_v1.build_formats(case)}
    assert list(formats) == ["A", "B", "C", "D", "E"]
    assert formats["A"]["api_input"] == "Закрытый замок"
    assert formats["B"]["api_input"] == "Закрытый замо" + ACUTE + "к"
    assert formats["C"]["api_input"] == "Закрытый зам+ок"
    assert formats["D"]["api_input"] == "Закрытый замОк"
    assert formats["E"]["api_input"] == case["text_stressed"] == "Закры́тый замо́к"
    for item in formats.values():
        assert item["annotated_text"] == item["api_input"]
        assert item["description"]

    for case in stress_v1.builtin_cases():
        expanded = stress_v1.build_formats(case)
        by_fmt = {item["format"]: item["api_input"] for item in expanded}
        assert by_fmt["A"] == case["text"]
        assert by_fmt["B"].replace(ACUTE, "") == case["text"]
        assert ACUTE in by_fmt["B"]
        assert by_fmt["C"].replace("+", "") == case["text"]
        assert "+" in by_fmt["C"]
        assert by_fmt["D"].lower() == case["text"].lower()
        assert by_fmt["D"] != case["text"]
        assert by_fmt["E"] == case["text_stressed"]


def test_validate_cases_rejects_bad_rows() -> None:
    base = stress_v1.builtin_cases()[0]
    bad_cases = []
    case = dict(base, case_id="dup")
    bad_cases.append([case, dict(case)])
    bad_cases.append([dict(base, expected_stress="дорогой")])  # no stress mark
    bad_cases.append([dict(base, text_stressed="Мой дорогой друг")])  # missing marks
    bad_cases.append([dict(base, text_stressed="Мой дорого́й враг")])  # word mismatch
    bad_cases.append([dict(base, target_word="замок")])  # target missing from text
    bad_cases.append([dict(base, text="Мой друг", text_stressed="Мой дру́г")])
    bad_cases.append([dict(base, manually_verified="no")])
    for cases in bad_cases:
        with pytest.raises(ValueError):
            stress_v1.validate_cases(cases)


def test_load_cases_file_accepts_phrase_schema(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(
        json.dumps(
            {
                "phrase_id": "custom_001",
                "pool": "homographs",
                "text": "Закрытый замок",
                "text_stressed": "Закры́тый замо́к",
                "target_word": "замок",
                "target_stress": "замо́к",
                "target_sense": "запор",
                "stress_verified": False,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    cases = stress_v1.load_cases_file(path)
    assert len(cases) == 1
    case = cases[0]
    assert case["case_id"] == "custom_001"
    assert case["expected_stress"] == "замо́к"
    assert case["manually_verified"] is False
    assert case["annotation_source"] == "manual_draft"
    assert case["pair_id"] is None
    assert {f["format"]: f["api_input"] for f in stress_v1.build_formats(case)}["C"] == "Закрытый зам+ок"


# --------------------------------------------------------------------------- #
#  RUAccent comparison
# --------------------------------------------------------------------------- #

def test_compare_ruaccent_output_statuses() -> None:
    matched = stress_v1.compare_ruaccent_output(
        "Мой дорог+ой друг", "Мой дорогой друг", "дорогой", "дорого́й"
    )
    assert matched["status"] == "matched"
    assert matched["matched"] is True
    assert matched["observed_stress"] == "дорого́й"

    known_bug = stress_v1.compare_ruaccent_output(
        "Закр+ытый з+амок", "Закрытый замок", "замок", "замо́к"
    )
    assert known_bug["status"] == "mismatch"
    assert known_bug["matched"] is False
    assert known_bug["observed_stress"] == "за́мок"
    assert known_bug["expected"]["stressed_vowel"] == "о"

    good = stress_v1.compare_ruaccent_output(
        "Стар+инный з+амок", "Старинный замок", "замок", "за́мок"
    )
    assert good["status"] == "matched"

    unmarked = stress_v1.compare_ruaccent_output(
        "Мой дорогой друг", "Мой дорогой друг", "дорогой", "дорого́й"
    )
    assert unmarked["status"] == "unmarked"
    assert unmarked["matched"] is None

    missing = stress_v1.compare_ruaccent_output(
        "Совсем другой текст", "Мой дорогой друг", "дорогой", "дорого́й"
    )
    assert missing["status"] == "not_found"

    double = stress_v1.compare_ruaccent_output(
        "Мой д+орог+ой друг", "Мой дорогой друг", "дорогой", "дорого́й"
    )
    assert double["status"] == "invalid"

    consonant = stress_v1.compare_ruaccent_output(
        "Мой до+рогой друг", "Мой дорогой друг", "дорогой", "дорого́й"
    )
    assert consonant["status"] == "invalid"


# --------------------------------------------------------------------------- #
#  Probe result parsing/analysis (stub responses, no GPU)
# --------------------------------------------------------------------------- #

def test_probe_analysis_and_summary_with_stub() -> None:
    case = next(c for c in stress_v1.builtin_cases() if c["case_id"] == "hom_zamok_b")
    formats = stress_v1.build_formats(case)
    expanded = [dict(case, formats=formats)]
    specs = [{"label": "stub-model", "role": "stub", "path": Path("stub"), "adapter": None}]
    responses: dict[str, dict[str, Any]] = {}
    for fmt in formats:
        key = fmt["format"]
        input_text = fmt["api_input"]
        if key == "A":
            tokens, decoded = [10, 11], input_text
        elif key in ("B", "E"):
            tokens, decoded = [10, 99, 11], input_text
        elif key == "C":
            tokens, decoded = [10, 11], input_text.replace("+", "")  # '+'' lost by stub tokenizer
        else:
            tokens, decoded = [10, 98, 11], input_text.replace("О", "о")
        responses[f"{case['case_id']}::{key}"] = {
            "id": f"{case['case_id']}::{key}",
            "status": "ok",
            "models": {
                "stub-model": {
                    "status": "ok",
                    "effective_text": input_text,
                    "text_token_ids": tokens,
                    "decoded_text": decoded,
                }
            },
        }
    worker_result = {"responses": responses, "error": None, "returncode": 0, "stderr_tail": "", "parse_errors": []}
    rows = stress_suite.build_probe_rows(expanded, specs, worker_result)
    by_fmt = {row["format"]: row["models"]["stub-model"] for row in rows}
    assert by_fmt["A"]["analysis"]["effective_text_matches_api_input"] is True
    assert by_fmt["B"]["analysis"]["accent_survives_tokens"] is True
    assert by_fmt["B"]["analysis"]["token_ids_equal_plain"] is False
    assert by_fmt["C"]["analysis"]["plus_survives_tokens"] is False
    assert by_fmt["E"]["analysis"]["accent_survives_tokens"] is True
    assert by_fmt["D"]["analysis"]["token_ids_equal_plain"] is False
    summary = stress_suite.summarize_probe(rows, specs)
    per_format = summary["stub-model"]
    assert per_format["A"]["effective_text_preserved"] == 1
    assert per_format["A"]["token_ids_equal_plain"] == 1
    assert per_format["B"]["accent_survives_tokens"] == {"applicable": 1, "true": 1, "false": 0}
    assert per_format["C"]["plus_survives_tokens"] == {"applicable": 1, "true": 0, "false": 1}
    assert per_format["B"]["status_counts"] == {"ok": 1}


def test_probe_rows_record_missing_responses_and_errors() -> None:
    case = stress_v1.builtin_cases()[0]
    expanded = [dict(case, formats=stress_v1.build_formats(case))]
    specs = [{"label": "m1", "role": "stub", "path": Path("x"), "adapter": None}]
    worker_result = {
        "responses": {
            f"{case['case_id']}::A": {
                "id": f"{case['case_id']}::A",
                "status": "ok",
                "models": {"m1": {"status": "error", "code": "load_failed", "error": "boom"}},
            }
        },
        "error": "worker exited with code 1",
        "returncode": 1,
        "stderr_tail": "",
        "parse_errors": [],
    }
    rows = stress_suite.build_probe_rows(expanded, specs, worker_result)
    by_fmt = {row["format"]: row["models"]["m1"] for row in rows}
    assert by_fmt["A"]["status"] == "error"
    assert by_fmt["A"]["code"] == "load_failed"
    assert by_fmt["B"]["status"] == "error"
    assert by_fmt["B"]["code"] == "missing_response"
    assert by_fmt["B"]["analysis"]["effective_text_matches_api_input"] is None
    summary = stress_suite.summarize_probe(rows, specs)
    assert summary["m1"]["A"]["status_counts"] == {"error": 1}


# --------------------------------------------------------------------------- #
#  CLI dry-run and write mode with stub runners
# --------------------------------------------------------------------------- #

def test_stress_cli_dry_run_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    runs_dir = tmp_path / "runs"
    monkeypatch.setattr(stress_suite.paths, "current_full_model_dir", lambda: tmp_path / "models")
    code = audit_main.main(["stress", "--runs-dir", str(runs_dir)])
    out = capsys.readouterr().out
    assert code == 0
    assert "Stress suite" in out
    assert "[patched_instruct_mode]" in out
    assert "r32-1200 probe model skipped" in out
    assert "--r32-adapter DIR" in out
    assert "r32-1200:" not in out
    assert "DRY RUN: nothing written" in out
    assert not runs_dir.exists()
    code_audio = audit_main.main(["stress", "--runs-dir", str(runs_dir), "--with-audio"])
    out_audio = capsys.readouterr().out
    assert code_audio == 0
    assert "Audio demo:" in out_audio
    assert not runs_dir.exists()
    assert audit_main.main(["stress", "--runs-dir", str(runs_dir), "--yes", "--dry-run"]) == 1


def test_stress_run_yes_writes_new_run_and_artifacts(tmp_path: Path, fake_models: Path) -> None:
    runs_dir = tmp_path / "runs"
    adapter = fake_models / "adapter"
    result = stress_suite.run_stress(
        runs_dir_override=runs_dir,
        r32_adapter=str(adapter),
        probe_runner=_fake_probe,
        ruaccent_runner=_fake_ruaccent,
    )
    assert result["status"] == "complete"
    assert result["run_id"].endswith("-stress")
    suite_dir = result["suite_dir"]
    assert suite_dir == result["run_dir"] / "stress"
    expected_files = (
        "run.json",
        "stress/cases.jsonl",
        "stress/probe.jsonl",
        "stress/ruaccent.jsonl",
        "stress/settings.json",
    )
    for name in expected_files:
        assert (result["run_dir"] / name).is_file(), name
    assert not (suite_dir / "audio").exists()
    meta = json.loads((result["run_dir"] / "run.json").read_text(encoding="utf-8"))
    assert meta["suite"] == "stress"
    assert meta["status"] == "complete"
    assert meta["parameters"]["cases_count"] == 36
    cases = [json.loads(line) for line in (suite_dir / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(cases) == 36
    assert all(len(case["formats"]) == 5 for case in cases)
    probe_rows = [json.loads(line) for line in (suite_dir / "probe.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(probe_rows) == 36 * 5
    for row in probe_rows:
        assert row["models"]["r16-2400"]["patched_instruct_mode"] is False
        assert row["models"]["clean-base"]["patched_instruct_mode"] is True
        assert row["models"]["r32-1200"]["patched_instruct_mode"] is True
        assert row["models"]["clean-base"]["instruct_mode"] == "mita"
        assert "patched" in row["models"]["clean-base"]["instruct_note"]
    settings = json.loads((suite_dir / "settings.json").read_text(encoding="utf-8"))
    assert [model["label"] for model in settings["models"]] == ["r16-2400", "clean-base", "r32-1200"]
    assert [model["patched_instruct_mode"] for model in settings["models"]] == [False, True, True]
    assert meta["summary"]["patched_instruct_mode_models"] == ["clean-base", "r32-1200"]
    policy = settings["probe"]["instruct_policy"]
    assert policy["per_model"]["clean-base"]["patched_instruct_mode"] is True
    assert policy["per_model"]["r16-2400"]["patched_instruct_mode"] is False
    assert "not a stock base instruct" in policy["per_model"]["clean-base"]["instruct_note"]
    assert "must not be read as stock-base behavior" in policy["note"]
    assert "clean-base and r32-1200 probe results" in policy["note"]
    assert settings["skipped_models"] == []
    assert settings["skipped_models_note"] is None
    assert meta["skipped_models"] == []
    assert meta["summary"]["skipped_models"] == []
    assert any("Clean-base and r32-1200 probe rows" in step for step in settings["manual_steps"])
    assert "model_weights" in settings["models"][0]
    assert settings["ruaccent"]["summary"]["total_cases"] == 36
    assert settings["probe"]["summary"]["r16-2400"]["B"]["effective_text_preserved"] == 36
    assert any("owner confirmation" in step or "Confirm" in step for step in settings["manual_steps"])

    second = stress_suite.run_stress(
        runs_dir_override=runs_dir,
        r32_adapter=str(adapter),
        probe_runner=_fake_probe,
        ruaccent_runner=_fake_ruaccent,
    )
    assert second["run_id"] != result["run_id"]
    assert second["suite_dir"].is_dir()
    snapshot = (result["run_dir"] / "run.json").read_bytes()
    with pytest.raises(stress_suite.StressError, match="refusing to overwrite"):
        stress_suite.run_stress(
            out_dir=result["run_dir"],
            probe_runner=_fake_probe,
            ruaccent_runner=_fake_ruaccent,
        )
    assert (result["run_dir"] / "run.json").read_bytes() == snapshot


def test_stress_run_default_omits_r32_and_records_skip_note(tmp_path: Path, fake_models: Path) -> None:
    runs_dir = tmp_path / "runs"
    result = stress_suite.run_stress(
        runs_dir_override=runs_dir,
        probe_runner=_fake_probe,
        ruaccent_runner=_fake_ruaccent,
    )
    assert result["status"] == "complete"
    assert result["skipped_models"] == ["r32-1200"]
    assert "--r32-adapter DIR" in result["skipped_models_note"]
    suite_dir = result["suite_dir"]
    probe_rows = [
        json.loads(line) for line in (suite_dir / "probe.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(set(row["models"]) == {"r16-2400", "clean-base"} for row in probe_rows)
    settings = json.loads((suite_dir / "settings.json").read_text(encoding="utf-8"))
    assert [model["label"] for model in settings["models"]] == ["r16-2400", "clean-base"]
    assert settings["skipped_models"] == ["r32-1200"]
    assert "--r32-adapter DIR" in settings["skipped_models_note"]
    policy = settings["probe"]["instruct_policy"]
    assert policy["note"].startswith("clean-base probe results")
    assert "r32-1200" not in policy["note"]
    assert all("r32-1200" not in step for step in settings["manual_steps"])
    assert any("Clean-base probe rows" in step for step in settings["manual_steps"])
    meta = json.loads((result["run_dir"] / "run.json").read_text(encoding="utf-8"))
    assert meta["skipped_models"] == ["r32-1200"]
    assert "--r32-adapter DIR" in meta["skipped_models_note"]
    assert meta["summary"]["skipped_models"] == ["r32-1200"]
    assert "--r32-adapter DIR" in meta["summary"]["skipped_models_note"]
    assert meta["summary"]["probe_models"] == ["r16-2400", "clean-base"]
    assert meta["summary"]["patched_instruct_mode_models"] == ["clean-base"]


def test_stress_run_rejects_missing_r32_adapter_before_writing(tmp_path: Path, fake_models: Path) -> None:
    runs_dir = tmp_path / "runs"
    out_dir = tmp_path / "out"
    with pytest.raises(stress_suite.StressError, match="--r32-adapter"):
        stress_suite.run_stress(
            runs_dir_override=runs_dir,
            out_dir=out_dir,
            r32_adapter=tmp_path / "missing_adapter",
            probe_runner=_fake_probe,
            ruaccent_runner=_fake_ruaccent,
        )
    assert not out_dir.exists()
    assert not runs_dir.exists()


def test_stress_attach_existing_run_and_no_overwrite(tmp_path: Path, fake_models: Path) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "existing"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text('{"run_id": "existing"}\n', encoding="utf-8")
    before = (run_dir / "run.json").read_bytes()
    result = stress_suite.run_stress(
        runs_dir_override=runs_dir,
        run_id="existing",
        probe_runner=_fake_probe,
        ruaccent_runner=_fake_ruaccent,
    )
    assert result["suite_dir"] == run_dir / "stress"
    assert result["standalone"] is False
    assert (result["suite_dir"] / "probe.jsonl").is_file()
    assert (run_dir / "run.json").read_bytes() == before
    assert not (run_dir / "run.json").read_text(encoding="utf-8").count("stress_")
    with pytest.raises(stress_suite.StressError, match="refusing to overwrite"):
        stress_suite.run_stress(
            runs_dir_override=runs_dir,
            run_id="existing",
            probe_runner=_fake_probe,
            ruaccent_runner=_fake_ruaccent,
        )
    with pytest.raises(stress_suite.StressError):
        stress_suite.run_stress(
            runs_dir_override=runs_dir,
            run_id="missing",
            probe_runner=_fake_probe,
            ruaccent_runner=_fake_ruaccent,
        )


def test_stress_with_audio_demo_fake_runner(tmp_path: Path, fake_models: Path) -> None:
    runs_dir = tmp_path / "runs"
    seen: list[list[dict[str, Any]]] = []

    def fake_tts(requests: list[dict[str, Any]], audio_dir: Path, params: dict[str, Any]) -> dict[str, Any]:
        seen.append(requests)
        return _fake_tts(requests, audio_dir, params)

    result = stress_suite.run_stress(
        runs_dir_override=runs_dir,
        with_audio=True,
        audio_cases=["hom_dorogoy_b"],
        probe_runner=_fake_probe,
        ruaccent_runner=_fake_ruaccent,
        tts_runner=fake_tts,
    )
    assert result["status"] == "complete"
    assert result["audio_generated"] == 5
    assert len(seen) == 1 and len(seen[0]) == 5
    suite_dir = result["suite_dir"]
    wavs = sorted(p.name for p in (suite_dir / "audio").iterdir())
    assert wavs == [f"hom_dorogoy_b__{fmt}.wav" for fmt in "ABCDE"]
    generations = [
        json.loads(line) for line in (suite_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(generations) == 5
    assert all(row["status"] == "ok" and row["seed"] == 1234 for row in generations)
    assert all(row["model_path"].endswith("fake_models/r16") for row in generations)
    assert {row["api_input"] for row in generations} == {
        fmt["api_input"] for fmt in stress_v1.build_formats(next(
            c for c in stress_v1.builtin_cases() if c["case_id"] == "hom_dorogoy_b"
        ))
    }
    listening = [
        json.loads(line) for line in (suite_dir / "listening.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(listening) == 5 and all(row["target_stress_audible"] is None for row in listening)


def test_audio_generation_marks_missing_wav(tmp_path: Path, fake_models: Path) -> None:
    def broken_tts(requests: list[dict[str, Any]], audio_dir: Path, params: dict[str, Any]) -> dict[str, Any]:
        responses = {}
        for request in requests:
            responses[request["id"]] = {
                "id": request["id"],
                "status": "ok",
                "wav": f"{request['id']}.wav",
                "wav_sha256": "a" * 64,
                "wav_bytes": 4,
            }
        return {"responses": responses, "error": None, "returncode": 0, "stderr_tail": "", "parse_errors": []}

    result = stress_suite.run_stress(
        runs_dir_override=tmp_path / "runs",
        with_audio=True,
        audio_cases=["hom_dorogoy_a"],
        probe_runner=_fake_probe,
        ruaccent_runner=_fake_ruaccent,
        tts_runner=broken_tts,
    )
    assert result["status"] == "partial"
    rows = [
        json.loads(line)
        for line in (result["suite_dir"] / "generations.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(row["status"] == "error" and row["code"] == "wav_missing" for row in rows)


# --------------------------------------------------------------------------- #
#  Worker protocol helpers (stdlib only, no GPU/model)
# --------------------------------------------------------------------------- #

def test_probe_worker_protocol_parsing() -> None:
    specs = omnivoice_probe.parse_model_specs(
        ["r16=C:/models/a", "base=C:/models/b"],
        ["base=C:/adapters/base"],
    )
    assert [spec["label"] for spec in specs] == ["r16", "base"]
    assert specs[1]["adapter"] == "C:/adapters/base"
    assert specs[0]["adapter"] is None
    with pytest.raises(omnivoice_probe.WorkerError):
        omnivoice_probe.parse_model_specs([], [])
    with pytest.raises(omnivoice_probe.WorkerError):
        omnivoice_probe.parse_model_specs(["dup=a", "dup=b"], [])
    with pytest.raises(omnivoice_probe.WorkerError):
        omnivoice_probe.parse_model_specs(["a=x"], ["missing=y"])
    with pytest.raises(omnivoice_probe.WorkerError):
        omnivoice_probe.parse_model_specs(["noequals"], [])

    good = omnivoice_probe.parse_request_line(b'{"id": "c1::A", "payload": {"input": "privet"}}')
    assert good["id"] == "c1::A"
    assert good["payload"]["input"] == "privet"
    assert omnivoice_probe.parse_request_line(b"   \n") == {}
    for raw in (b"{bad", b"[]", b'{"id": 1, "payload": {}}', b'{"id": "x", "payload": []}', b"\xff\xfe"):
        parsed = omnivoice_probe.parse_request_line(raw)
        assert "error" in parsed
        assert parsed["error"]["status"] == "error"
        assert parsed["error"]["code"]


def test_tts_worker_protocol_parsing_and_payload() -> None:
    good = omnivoice_tts.parse_request_line(b'{"id": "inf-01", "text": "Privet"}')
    assert good == {"id": "inf-01", "text": "Privet"}
    assert omnivoice_tts.parse_request_line(b"") == {}
    for raw in (
        b"nope",
        b"[]",
        b'{"id": "bad/id", "text": "x"}',
        b'{"id": "../bad", "text": "x"}',
        b'{"id": "ok", "text": "   "}',
        b'{"id": "ok"}',
    ):
        parsed = omnivoice_tts.parse_request_line(raw)
        assert "error" in parsed
        assert parsed["error"]["status"] == "error"

    args = argparse.Namespace(
        language="ru",
        instruct="mita",
        seed=1234,
        num_step=64,
        guidance_scale=2.0,
        t_shift=0.1,
        speed=1.0,
        duration=None,
        layer_penalty_factor=5.0,
        position_temperature=5.0,
        class_temperature=0.0,
        denoise=True,
        preprocess_prompt=True,
        chunk_duration=15.0,
        chunk_threshold=30.0,
    )
    payload = omnivoice_tts.build_payload(args, "Привет")
    assert payload["input"] == "Привет"
    assert payload["seed"] == 1234
    assert payload["instructions"] == "mita"
    assert payload["language"] == "ru"
    assert payload["response_format"] == "wav"
    assert payload["num_step"] == 64 and payload["guidance_scale"] == 2.0 and payload["t_shift"] == 0.1
    assert "duration" not in payload
    args.duration = 2.5
    assert omnivoice_tts.build_payload(args, "Привет")["duration"] == 2.5


def test_probe_worker_write_json_is_strict_for_nonfinite_floats() -> None:
    buffer = io.BytesIO()
    omnivoice_probe._write_json(
        buffer,
        {"id": "x", "status": "ok", "metrics": {"rms": float("nan"), "peak": float("inf"), "ok": 0.5}},
    )
    parsed = _strict_json_loads(buffer.getvalue().decode("utf-8"))
    assert parsed == {"id": "x", "status": "ok", "metrics": {"rms": None, "peak": None, "ok": 0.5}}


def test_probe_worker_enforces_offline_env_before_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in OFFLINE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    omnivoice_probe._enforce_offline_env()
    for name in OFFLINE_ENV_VARS:
        assert os.environ[name] == "1"
    assert sys.dont_write_bytecode is True


@pytest.mark.skipif(not VENDOR_PYTHON.is_file(), reason="vendor OmniVoice venv is not available")
def test_probe_worker_offline_netblock_and_env_at_import(tmp_path: Path) -> None:
    missing_model = tmp_path / "missing_model"
    result = _run_offline_worker(
        [
            str(VENDOR_PYTHON),
            "-B",
            "-m",
            "mita.audit.workers.omnivoice_probe",
            "--model",
            f"stub={missing_model}",
            "--device",
            "cpu",
        ],
        b'{"id":"r1","payload":{"input":"privet"}}\n',
        tmp_path,
    )
    stderr = result.stderr.decode("utf-8", errors="replace")
    assert result.returncode == 0, stderr[-2000:]
    assert not (tmp_path / "network_attempted.marker").exists(), "probe worker attempted network access"
    env_marker = tmp_path / "env_import.json"
    assert env_marker.is_file(), f"third-party import hook did not fire: {stderr[-1000:]}"
    assert json.loads(env_marker.read_text(encoding="utf-8")) == {name: "1" for name in OFFLINE_ENV_VARS}
    lines = [line for line in result.stdout.decode("utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    payload = _strict_json_loads(lines[0])
    assert payload["id"] == "r1"
    assert payload["models"]["stub"]["status"] == "not_run"
    assert payload["models"]["stub"]["code"] == "model_missing"


def test_run_worker_jsonl_parses_stub_and_errors(tmp_path: Path) -> None:
    from mita.audit.suites.common import run_worker_jsonl

    script = (
        "import sys, json\n"
        "for line in sys.stdin.buffer:\n"
        "    obj = json.loads(line)\n"
        "    print(json.dumps({'id': obj['id'], 'status': 'ok'}, ensure_ascii=False))\n"
        "print('garbage line', flush=True)\n"
    )
    result = run_worker_jsonl(
        [sys.executable, "-c", script],
        [{"id": "a", "x": 1}, {"id": "b"}],
        timeout=30,
        cwd=tmp_path,
    )
    assert set(result["responses"]) == {"a", "b"}
    assert result["responses"]["a"]["status"] == "ok"
    assert result["error"] and "unparsable" in result["error"]
    assert result["returncode"] == 0

    missing = run_worker_jsonl([str(tmp_path / "nope.exe")], [], timeout=5)
    assert missing["responses"] == {}
    assert "worker python not found" in missing["error"]
