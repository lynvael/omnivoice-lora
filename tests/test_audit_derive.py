"""Tests for the policy-driven derived corpus builder (mita.audit derive)."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mita import paths
from mita.audit import artifacts, derive, pipeline
from mita.audit.review.decisions import DecisionJournal

SR = 22050
ROOT = Path(__file__).resolve().parents[1]
REAL_RUN = paths.runs_root() / "data_quality" / "20261227T174538Z-core"
REAL_POLICY = ROOT / "configs" / "audit_derive_policy.toml"
CANONICAL_MANIFEST = paths.inputs_root() / "dataset" / "manifest.jsonl"

P = "real_LocationDialogue_"


def _tone(duration_s: float, freq: float) -> np.ndarray:
    n = int(round(duration_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    sig = 0.3 * np.sin(2.0 * math.pi * freq * t)
    fade = max(1, int(0.01 * SR))
    if len(sig) > 2 * fade:
        sig[:fade] *= np.linspace(0.0, 1.0, fade)
        sig[-fade:] *= np.linspace(1.0, 0.0, fade)
    return np.concatenate([np.zeros(int(0.02 * SR)), sig, np.zeros(int(0.02 * SR))])


def _wav_bytes(samples: np.ndarray) -> bytes:
    ints = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        wav.writeframes(ints.tobytes())
    return buffer.getvalue()


def _tree_hashes(directory: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            result[path.relative_to(directory).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _make_source_run(tmp_path: Path) -> tuple[Path, list[str]]:
    dataset_dir = tmp_path / "dataset"
    audio_dir = dataset_dir / "audio"
    audio_dir.mkdir(parents=True)
    specs = [
        ("game_keep", "game", "train", "real", "Обычная фраза,", "keep", ""),
        ("game_keep_text", "game", "train", "real", "Привет, ёжик, — сказал он…(",
         "keep", "Убрать скобочку и поставить восклицательный знак"),
        ("game_fix", "game", "train", "real", "«Зачем?».", "fix_text", "Зачем?"),
        ("game_fix_pending", "game", "train", "real", "Во-первых,", "fix_text", "Заикание"),
        ("game_review", "game", "dev", "real", "Ой, что?", "review", "зловещий"),
        ("game_exclude", "game", "dev", "real", "Прости)", "exclude_candidate", ""),
        ("game_unreviewed", "game", "train", "real", "Без решения.", None, None),
        ("teacher_keep", "teacher", "train", "short", "Учительская фраза,", "keep", ""),
        ("teacher_plain", "teacher", "dev", "short", "Ещё учитель.", None, None),
        ("p002_01", "teacher", "train", "short", "Опять...", "review", "Слово со вздохом в конце"),
    ]
    rows = []
    for index, (clip_id, source, split, pool, text, _verdict, _comment) in enumerate(specs):
        samples = _tone(0.35 + 0.03 * index, 180.0 + 31.0 * index)
        data = _wav_bytes(samples)
        (audio_dir / f"{clip_id}.wav").write_bytes(data)
        rows.append({
            "clip_id": clip_id,
            "phrase_id": f"phrase_{clip_id}",
            "take": 1,
            "split": split,
            "pool": pool,
            "source": source,
            "text": text,
            "audio": f"audio/{clip_id}.wav",
            "duration_s": round(len(samples) / SR, 6),
            "sample_rate": SR,
            "wav_sha256": hashlib.sha256(data).hexdigest(),
        })
    manifest = dataset_dir / "manifest.jsonl"
    manifest.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    runs_dir = tmp_path / "runs"
    result = pipeline.run_scan(
        manifest_override=manifest,
        runs_dir_override=runs_dir,
        overrides={"analysis": {"lufs_enabled": False}, "thresholds": {"outlier_min_group": 999}},
        run_id="src",
    )
    run_dir = result["run_dir"]
    clips = {col["clip_id"]: col for col in artifacts.read_jsonl(run_dir / "clips.jsonl")}
    journal = DecisionJournal(run_dir / "decisions.jsonl", clips)
    for clip_id, _source, _split, _pool, _text, verdict, comment in specs:
        if verdict is None:
            continue
        clip = clips[clip_id]
        journal.append_event({
            "event_id": f"evt-{clip_id}",
            "review_id": f"r:{clip_id}",
            "clip_id": clip_id,
            "wav_sha256": clip["wav_sha256"] or clip["manifest_wav_sha256"],
            "text_sha256": clip["text_sha256"],
            "expected_revision": 0,
            "verdict": verdict,
            "defects": [],
            "comment": comment,
        })
    return run_dir, [spec[0] for spec in specs]


def _write_policy(tmp_path: Path, name: str = "policy.json", **overrides: Any) -> Path:
    policy: dict[str, Any] = {
        "schema_version": 1,
        "audio_root": "data/dataset",
        "teacher_policy": "owner_bulk_keep",
        "preserve_split": True,
        "text_policy": {
            "allow_keep_text_edits": True,
            "require_fix_text_override": True,
            "trailing_replacement_enabled": True,
            "trailing_bracket_replacement": ".",
            "trailing_comma_replacement": "...",
            "trailing_colon_replacement": "keep",
        },
        "notes": {
            "p002_01": "Ручное review-наблюдение: вздох в конце; включён по bulk keep.",
        },
        "text_overrides": {
            "game_keep_text": {
                "original_text": "Привет, ёжик, — сказал он…(",
                "text": "Привет, ёжик, — сказал он…!",
                "status": "applied",
            },
            "game_fix": {"original_text": "«Зачем?».", "text": "Зачем?)", "status": "applied"},
            "game_fix_pending": {
                "original_text": "Во-первых,",
                "status": "pending_confirmation",
                "note": "Заикание; замена не согласована.",
            },
        },
    }
    policy.update(overrides)
    path = tmp_path / name
    path.write_text(json.dumps(policy, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _rows(path: Path) -> list[dict[str, Any]]:
    return artifacts.read_jsonl(path)


def test_derive_end_to_end_invariants_text_and_split(tmp_path: Path) -> None:
    source_dir, source_ids = _make_source_run(tmp_path)
    source_hashes = _tree_hashes(source_dir)
    policy_path = _write_policy(tmp_path)
    plan = derive.build_derivation(source_dir, policy_path)
    assert plan["status"] == "partial"
    counts = plan["counts"]
    assert counts["source_clips"] == len(source_ids)
    assert counts["dispositions"] == len(source_ids)
    assert counts["included"] == 7
    assert counts["excluded"] == 0
    assert counts["pending"] == 3
    assert counts["separate_pool"] == 0
    assert counts["pending_by_reason"] == {
        "pending_owner_decision_exclude_candidate": 1,
        "pending_owner_decision_review": 1,
        "pending_owner_decision_unreviewed": 1,
    }
    assert counts["text_overrides"] == {
        "total": 3,
        "applied": 2,
        "pending_confirmation": 1,
        "superseded": 0,
        "effective_applied": 2,
        "rule_applied": 4,
        "records_total": 7,
        "manifest_changed": 5,
        "manifest_changed_by_source": {"game": 4, "teacher": 1},
    }
    assert counts["text_rules"][derive.TRAILING_RULE] == {
        "enabled": True,
        "rule_version": 2,
        "replacements": {"brackets": ".", "comma": "...", "colon": "keep"},
        "tail_chars": ["(", ")", ",", ":"],
        "changed_clips": 4,
        "changed_by_source": {"game": 3, "teacher": 1},
        "bracket_tails": 1,
        "brackets_to_period": 0,
        "brackets_removed_existing_end": 1,
        "comma_tails": 3,
        "commas_to_ellipsis": 3,
        "commas_deduped_existing_ellipsis": 0,
        "colons_kept": 0,
        "mixed_tails": 0,
        "kind_counts": {"bracket_removed": 1, "comma": 3},
        "records": 4,
    }

    runs_dir = tmp_path / "runs"
    before_entries = {p.name for p in runs_dir.iterdir()}
    result = derive.write_derived_run(plan, runs_dir)
    derived_dir = result["run_dir"]
    assert derived_dir.name.endswith("-derived")
    assert derived_dir.name not in before_entries
    assert {p.name for p in runs_dir.iterdir()} == before_entries | {derived_dir.name}
    assert _tree_hashes(source_dir) == source_hashes

    # Never copies WAVs and never creates a decisions journal.
    assert list(derived_dir.rglob("*.wav")) == []
    assert not (derived_dir / "decisions.jsonl").exists()
    for relative in (
        "run.json", "policy.json", "dispositions.jsonl", "text_overrides.jsonl",
        "manifest.jsonl", "split.json", "report.md",
    ):
        assert (derived_dir / relative).is_file(), relative
    for class_name in ("game_processed_voice", "alternate_delivery", "manual_exceptions"):
        excluded_file = derived_dir / "excluded" / f"{class_name}.jsonl"
        assert excluded_file.is_file()
        assert excluded_file.read_bytes() == b""

    dispositions = _rows(derived_dir / "dispositions.jsonl")
    assert [row["clip_id"] for row in dispositions] == source_ids
    assert len({row["clip_id"] for row in dispositions}) == len(source_ids)
    assert sum(row["inclusion"] == "include" for row in dispositions) == 7
    assert sum(row["inclusion"] == "pending" for row in dispositions) == 3
    by_id = {row["clip_id"]: row for row in dispositions}
    for row in dispositions:
        for key in (
            "wav_sha256", "text_sha256", "verdict", "inclusion", "voice_group", "text_action",
            "decision_source", "reason", "decision_event_id", "note",
        ):
            assert key in row
        assert row["decision_source"] in {"manual", "owner_bulk_policy", "pending"}
    assert by_id["game_keep"]["inclusion"] == "include"
    assert by_id["game_keep"]["decision_source"] == "manual"
    assert by_id["game_keep"]["decision_event_id"] == "evt-game_keep"
    assert by_id["game_keep"]["text_action"] == "trailing_punctuation_replacement"
    assert by_id["game_keep_text"]["text_action"] == "manual_override"
    assert by_id["game_fix"]["text_action"] == (
        "manual_override+trailing_punctuation_replacement"
    )
    assert by_id["game_fix_pending"]["inclusion"] == "include"
    assert by_id["game_fix_pending"]["text_action"] == (
        "manual_pending_confirmation+trailing_punctuation_replacement"
    )
    assert by_id["game_review"]["inclusion"] == "pending"
    assert by_id["game_review"]["decision_event_id"] == "evt-game_review"
    assert by_id["game_exclude"]["inclusion"] == "pending"
    assert by_id["game_exclude"]["text_action"] == "none"
    assert by_id["game_unreviewed"]["inclusion"] == "pending"
    assert by_id["game_unreviewed"]["decision_event_id"] is None
    for teacher_id in ("teacher_keep", "teacher_plain", "p002_01"):
        teacher = by_id[teacher_id]
        assert teacher["inclusion"] == "include"
        assert teacher["decision_source"] == "owner_bulk_policy"
        assert teacher["decision_event_id"] is None
        assert teacher["reason"] == "owner_bulk_keep"
    p002 = by_id["p002_01"]
    assert p002["verdict"] == "review"
    assert "вздох" in p002["note"]
    assert "manual observation" in p002["note"]
    assert "evt-p002_01" in p002["note"]

    overrides = _rows(derived_dir / "text_overrides.jsonl")
    manual_rows = [row for row in overrides if row["source"] == "manual"]
    rule_rows = [row for row in overrides if row["source"] == derive.TRAILING_RULE]
    assert len(overrides) == 7
    assert [row["clip_id"] for row in manual_rows] == ["game_fix", "game_fix_pending", "game_keep_text"]
    manual_by_id = {row["clip_id"]: row for row in manual_rows}
    assert manual_by_id["game_fix"]["overridden_text"] == "Зачем?)"
    assert manual_by_id["game_fix"]["original_text"] == "«Зачем?»."
    assert manual_by_id["game_fix"]["superseded_by_trailing_rule"] is False
    assert manual_by_id["game_fix"]["effective"] is True
    assert manual_by_id["game_fix_pending"]["superseded_by_trailing_rule"] is False
    assert manual_by_id["game_fix_pending"]["effective"] is False
    assert manual_by_id["game_keep_text"]["overridden_text"] == "Привет, ёжик, — сказал он…!"
    assert manual_by_id["game_keep_text"]["original_text"] == "Привет, ёжик, — сказал он…("
    assert "ё" in manual_by_id["game_keep_text"]["overridden_text"]
    assert "—" in manual_by_id["game_keep_text"]["overridden_text"]
    assert "…" in manual_by_id["game_keep_text"]["overridden_text"]
    assert "!" in manual_by_id["game_keep_text"]["overridden_text"]
    pending = manual_by_id["game_fix_pending"]
    assert pending["status"] == "pending_confirmation"
    assert pending["original_text"] == pending["overridden_text"] == "Во-первых,"
    assert pending["needs_confirmation"] is True
    assert pending["comment"] == "Заикание"
    assert pending["decision_event_id"] == "evt-game_fix_pending"
    rule_by_id = {row["clip_id"]: row for row in rule_rows}
    assert set(rule_by_id) == {"game_keep", "game_fix", "game_fix_pending", "teacher_keep"}
    assert rule_by_id["game_keep"]["original_text"] == "Обычная фраза,"
    assert rule_by_id["game_keep"]["overridden_text"] == "Обычная фраза..."
    assert rule_by_id["game_keep"]["original_tail"] == ","
    assert rule_by_id["game_keep"]["replacement"] == "..."
    assert rule_by_id["game_keep"]["removed_chars"] == ","
    assert rule_by_id["game_fix"]["original_text"] == "Зачем?)"
    assert rule_by_id["game_fix"]["overridden_text"] == "Зачем?"
    assert rule_by_id["game_fix"]["original_tail"] == ")"
    assert rule_by_id["game_fix"]["replacement"] == ""
    assert rule_by_id["game_fix"]["kind"] == "bracket_removed"
    assert rule_by_id["game_fix"]["status"] == "applied"
    assert rule_by_id["game_fix"]["rule"] == derive.TRAILING_RULE
    assert rule_by_id["game_fix"]["rule_version"] == 2
    assert rule_by_id["game_fix_pending"]["overridden_text"] == "Во-первых..."
    assert rule_by_id["game_fix_pending"]["replacement"] == "..."
    assert rule_by_id["teacher_keep"]["overridden_text"] == "Учительская фраза..."
    assert not any(row["clip_id"] == "game_exclude" for row in rule_rows)

    manifest = _rows(derived_dir / "manifest.jsonl")
    assert len(manifest) == 7
    manifest_by_id = {row["clip_id"]: row for row in manifest}
    assert set(manifest_by_id) == {
        "game_keep", "game_keep_text", "game_fix", "game_fix_pending",
        "teacher_keep", "teacher_plain", "p002_01",
    }
    canonical_fields = {
        "clip_id", "phrase_id", "take", "split", "pool", "source", "text", "audio",
        "duration_s", "sample_rate", "wav_sha256",
    }
    source_manifest = {row["clip_id"]: row for row in _rows(tmp_path / "dataset" / "manifest.jsonl")}
    for clip_id, row in manifest_by_id.items():
        assert canonical_fields <= set(row)
        assert row["split"] == source_manifest[clip_id]["split"]
        assert row["audio"] == f"audio/{clip_id}.wav"
        assert row["wav_sha256"] == source_manifest[clip_id]["wav_sha256"]
        assert row["sample_rate"] == SR
        assert row["duration_s"] == source_manifest[clip_id]["duration_s"]
        assert row["original_text"] == source_manifest[clip_id]["text"]
    assert manifest_by_id["game_keep_text"]["text"] == "Привет, ёжик, — сказал он…!"
    assert manifest_by_id["game_keep_text"]["text_overridden"] is True
    assert manifest_by_id["game_keep_text"]["text_action"] == "manual_override"
    assert manifest_by_id["game_fix"]["text"] == "Зачем?"
    assert manifest_by_id["game_fix"]["text_action"] == (
        "manual_override+trailing_punctuation_replacement"
    )
    assert manifest_by_id["game_fix_pending"]["text"] == "Во-первых..."
    assert manifest_by_id["game_fix_pending"]["text_action"] == (
        "manual_pending_confirmation+trailing_punctuation_replacement"
    )
    assert manifest_by_id["game_fix_pending"]["text_overridden"] is True
    assert manifest_by_id["game_keep"]["text"] == "Обычная фраза..."
    assert manifest_by_id["game_keep"]["original_text"] == "Обычная фраза,"
    assert manifest_by_id["game_keep"]["text_overridden"] is True
    assert manifest_by_id["game_keep"]["text_action"] == "trailing_punctuation_replacement"
    assert manifest_by_id["teacher_keep"]["text"] == "Учительская фраза..."
    assert manifest_by_id["teacher_keep"]["original_text"] == "Учительская фраза,"
    assert manifest_by_id["teacher_keep"]["text_overridden"] is True
    assert manifest_by_id["teacher_keep"]["text_action"] == "trailing_punctuation_replacement"
    assert manifest_by_id["teacher_plain"]["text_action"] == "none"
    assert manifest_by_id["teacher_plain"]["text_overridden"] is False

    split_data = json.loads((derived_dir / "split.json").read_text(encoding="utf-8"))
    assert split_data["preserve_split"] is True
    assert split_data["source_distribution"] == {"dev": 3, "train": 7}
    assert split_data["included_distribution"] == {"dev": 1, "train": 6}
    assert split_data["excluded_distribution"] == {"dev": 0, "train": 0}
    assert split_data["pending_distribution"] == {"dev": 2, "train": 1}
    assert split_data["excluded_dev"] == []
    assert split_data["pending_game_dev_count"] == 2
    assert split_data["included"]["train"] == [row["clip_id"] for row in manifest if row["split"] == "train"]

    meta = json.loads((derived_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial"
    assert meta["counts"]["included"] == 7
    assert meta["counts"]["excluded"] == 0
    assert meta["counts"]["pending"] == 3
    assert meta["source_manifest_sha256"] == hashlib.sha256(
        (tmp_path / "dataset" / "manifest.jsonl").read_bytes()
    ).hexdigest()
    assert meta["derived_manifest_sha256"] == hashlib.sha256(
        (derived_dir / "manifest.jsonl").read_bytes()
    ).hexdigest()
    assert meta["decisions_sha256"] == hashlib.sha256(
        (source_dir / "decisions.jsonl").read_bytes()
    ).hexdigest()
    assert meta["policy_sha256"] == hashlib.sha256(policy_path.read_bytes()).hexdigest()
    assert meta["split_policy"]["preserve_split"] is True
    assert meta["audio_root"] == "data/dataset"
    policy_json = json.loads((derived_dir / "policy.json").read_text(encoding="utf-8"))
    assert policy_json["teacher_policy"] == "owner_bulk_keep"
    assert policy_json["preserve_split"] is True
    assert set(policy_json["text_overrides"]) == {"game_keep_text", "game_fix", "game_fix_pending"}
    assert "verdict_rules" in policy_json and "exclusion_classes" in policy_json

    report = (derived_dir / "report.md").read_text(encoding="utf-8")
    assert "Производный корпус" in report
    assert "1497" not in report  # synthetic counts only
    assert "7" in report and "3" in report
    assert "game_keep_text" in report and "Привет, ёжик" in report
    assert "p002_01" in report
    assert "pending_owner_decision_review" in report
    assert "owner_bulk_policy" in report
    assert "WAV не копируются" in report
    assert "trailing_punctuation_replacement" in report
    assert "superseded_by_trailing_rule=0" in report
    assert "Game dev в pending: 2" in report
    assert "exclude_candidate=1" in report and "review=1" in report
    assert "10 review + 3 exclude_candidate" not in report
    assert "teacher включено 3/3" in report

    # Source decisions journal was not modified and no fake manual events were added.
    assert _tree_hashes(source_dir) == source_hashes
    assert len(_rows(source_dir / "decisions.jsonl")) == 8

    # The same run id must not be overwritten.
    derived_hashes = _tree_hashes(derived_dir)
    with pytest.raises(artifacts.ArtifactError):
        derive.write_derived_run(plan, runs_dir, run_id=derived_dir.name)
    assert _tree_hashes(derived_dir) == derived_hashes
    with pytest.raises(derive.DeriveError):
        derive.write_derived_run(plan, runs_dir, run_id="../escape")


def test_derive_exclude_policy_and_excluded_dev_diagnostics(tmp_path: Path) -> None:
    source_dir, _ = _make_source_run(tmp_path)
    policy_path = _write_policy(
        tmp_path,
        name="policy_exclude.json",
        verdict_rules={
            "keep": "include",
            "fix_text": "include",
            "review": "pending",
            "exclude_candidate": "exclude",
            "regenerate": "pending",
            "unreviewed": "pending",
        },
    )
    plan = derive.build_derivation(source_dir, policy_path)
    assert plan["counts"]["included"] == 7
    assert plan["counts"]["excluded"] == 1
    assert plan["counts"]["pending"] == 2
    assert plan["status"] == "partial"
    result = derive.write_derived_run(plan, tmp_path / "runs", run_id="derived_exclude")
    derived_dir = result["run_dir"]
    dispositions = {row["clip_id"]: row for row in _rows(derived_dir / "dispositions.jsonl")}
    excluded = dispositions["game_exclude"]
    assert excluded["inclusion"] == "exclude"
    assert excluded["exclusion_class"] == "game_processed_voice"
    excluded_rows = _rows(derived_dir / "excluded" / "game_processed_voice.jsonl")
    assert [row["clip_id"] for row in excluded_rows] == ["game_exclude"]
    assert {row["clip_id"] for row in _rows(derived_dir / "manifest.jsonl")} == {
        "game_keep", "game_keep_text", "game_fix", "game_fix_pending",
        "teacher_keep", "teacher_plain", "p002_01",
    }
    split_data = json.loads((derived_dir / "split.json").read_text(encoding="utf-8"))
    assert split_data["excluded_dev"] == ["game_exclude"]
    assert split_data["excluded_distribution"] == {"dev": 1, "train": 0}
    assert split_data["pending_distribution"] == {"dev": 1, "train": 1}
    assert split_data["included_distribution"] == {"dev": 1, "train": 6}


def test_derive_dry_run_cli_and_help(tmp_path: Path) -> None:
    source_dir, _ = _make_source_run(tmp_path)
    runs_dir = tmp_path / "runs"
    policy_path = _write_policy(tmp_path)
    before = {p.name for p in runs_dir.iterdir()}
    help_result = subprocess.run(
        [sys.executable, "-m", "mita.audit", "derive", "--help"],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    assert help_result.returncode == 0
    assert "--policy" in help_result.stdout and "--from" in help_result.stdout
    dry = subprocess.run(
        [
            sys.executable, "-m", "mita.audit", "derive", "--from", "src",
            "--policy", str(policy_path), "--runs-dir", str(runs_dir), "--dry-run",
        ],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    assert dry.returncode == 0, dry.stderr
    assert "DRY RUN: nothing written" in dry.stdout
    assert "include 7" in dry.stdout and "pending 3" in dry.stdout
    assert {p.name for p in runs_dir.iterdir()} == before
    yes = subprocess.run(
        [
            sys.executable, "-m", "mita.audit", "derive", "--from", "src",
            "--policy", str(policy_path), "--runs-dir", str(runs_dir), "--yes",
        ],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    assert yes.returncode == 0, yes.stderr
    derived_dirs = [p for p in runs_dir.iterdir() if p.name.endswith("-derived")]
    assert len(derived_dirs) == 1
    assert derived_dirs[0].name.endswith("-derived")
    assert "Status: partial" in yes.stdout
    duplicate = subprocess.run(
        [
            sys.executable, "-m", "mita.audit", "derive", "--from", "src",
            "--policy", str(policy_path), "--runs-dir", str(runs_dir),
            "--run-id", derived_dirs[0].name, "--yes",
        ],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    assert duplicate.returncode != 0
    assert "refusing to overwrite" in duplicate.stderr
    conflict = subprocess.run(
        [
            sys.executable, "-m", "mita.audit", "derive", "--from", "src",
            "--policy", str(policy_path), "--runs-dir", str(runs_dir), "--yes", "--dry-run",
        ],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    assert conflict.returncode != 0
    assert "mutually exclusive" in conflict.stderr


@pytest.mark.parametrize(
    "override",
    [
        {"schema_version": 2},
        {"schema_version": True},
        {"preserve_split": False},
        {"teacher_policy": "unknown"},
        {"audio_root": "/abs/path"},
        {"audio_root": "../escape"},
        {"unknown_key": 1},
        {"verdict_rules": {"unknown": "include"}},
        {"verdict_rules": {"keep": "maybe"}},
        {"exclusion_classes": {"unknown": "x"}},
        {"excluded_classes": ["bad/class"]},
        {"voice_groups": {"game": ""}},
        {"text_policy": {"allow_keep_text_edits": "yes"}},
        {"text_policy": {"unknown": True}},
        {"text_policy": {"trailing_strip_enabled": True}},
        {"text_policy": {"trailing_strip_chars": [",", ":"]}},
        {"text_policy": {"trailing_replacement_enabled": "yes"}},
        {"text_policy": {"trailing_bracket_replacement": "?"}},
        {"text_policy": {"trailing_bracket_replacement": ""}},
        {"text_policy": {"trailing_bracket_replacement": "..."}},
        {"text_policy": {"trailing_comma_replacement": "…"}},
        {"text_policy": {"trailing_comma_replacement": ".."}},
        {"text_policy": {"trailing_comma_replacement": "."}},
        {"text_policy": {"trailing_comma_replacement": "\n"}},
        {"text_policy": {"trailing_colon_replacement": "."}},
        {"text_policy": {"trailing_colon_replacement": "..."}},
        {"text_policy": {"trailing_colon_replacement": ""}},
        {"text_overrides": {"clip": {"status": "maybe"}}},
        {"text_overrides": {"clip": {"status": "pending_confirmation", "text": "invented"}}},
        {"text_overrides": {"clip": {"status": "applied"}}},
        {"text_overrides": {"clip": {"status": "applied", "text": ""}}},
        {"text_overrides": {"clip": {"status": "applied", "text": "x", "unknown": 1}}},
        {"clip_overrides": {"clip": "maybe"}},
        {"split_overrides": "train"},
        {"split_overrides": ["train"]},
        {"split_overrides": {"clip": "test"}},
        {"split_overrides": {"clip": "val"}},
        {"split_overrides": {"clip": True}},
        {"split_overrides": {"clip": None}},
        {"notes": {"clip": ""}},
    ],
)
def test_policy_validation_rejects_invalid_values(tmp_path: Path, override: dict[str, Any]) -> None:
    path = _write_policy(tmp_path, name="bad_policy.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(override)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(derive.DeriveError):
        derive.load_policy(path)


def test_old_trailing_strip_policy_keys_are_rejected_clearly(tmp_path: Path) -> None:
    path = _write_policy(tmp_path, name="old_policy.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["text_policy"] = {
        "allow_keep_text_edits": True,
        "trailing_strip_enabled": True,
        "trailing_strip_chars": [",", ":", ")", "("],
    }
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(derive.DeriveError, match="trailing_strip_"):
        derive.load_policy(path)


def test_policy_validation_rejects_bad_json_nan_and_missing_references(tmp_path: Path) -> None:
    nan_path = tmp_path / "nan.json"
    nan_path.write_text('{"schema_version": 1, "verdict_rules": {"keep": NaN}}', encoding="utf-8")
    with pytest.raises(derive.DeriveError):
        derive.load_policy(nan_path)
    toml_path = tmp_path / "policy.toml"
    toml_path.write_text(
        'schema_version = 1\n[verdict_rules]\nkeep = "include"\n', encoding="utf-8"
    )
    policy, sha = derive.load_policy(toml_path)
    assert policy["verdict_rules"]["keep"] == "include"
    assert policy["verdict_rules"]["review"] == "pending"
    assert len(sha) == 64

    source_dir, _ = _make_source_run(tmp_path)
    base = json.loads(_write_policy(tmp_path, name="ref.json").read_text(encoding="utf-8"))
    for mutator in (
        lambda d: d["notes"].update({"missing_clip": "note"}),
        lambda d: d.setdefault("clip_overrides", {}).update({"missing_clip": "include"}),
        lambda d: d["text_overrides"].update({"missing_clip": {"text": "x", "status": "applied"}}),
        lambda d: d["text_overrides"]["game_keep_text"].update({"original_text": "wrong"}),
        lambda d: d["text_overrides"]["game_fix"].update({"text": "«Зачем?»."}),
        lambda d: d["text_policy"].update({"allow_keep_text_edits": False}),
        lambda d: d["text_overrides"].pop("game_fix"),
        lambda d: d["text_overrides"].update({"game_review": {"text": "x", "status": "applied"}}),
    ):
        data = copy.deepcopy(base)
        mutator(data)
        bad = tmp_path / "mutated.json"
        bad.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(derive.DeriveError):
            derive.build_derivation(source_dir, bad)


def test_policy_missing_fix_text_reference_behavior(tmp_path: Path) -> None:
    source_dir, _ = _make_source_run(tmp_path)
    data = json.loads(_write_policy(tmp_path, name="noreq.json").read_text(encoding="utf-8"))
    data["text_policy"]["require_fix_text_override"] = False
    data["text_overrides"].pop("game_fix_pending")
    path = tmp_path / "noreq.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    plan = derive.build_derivation(source_dir, path)
    pending = [
        item for item in plan["text_overrides"]
        if item["clip_id"] == "game_fix_pending" and item["source"] == "manual"
    ]
    assert len(pending) == 1
    assert pending[0]["status"] == "pending_confirmation"
    assert pending[0]["original_text"] == pending[0]["overridden_text"] == "Во-первых,"
    assert pending[0]["note"] == "missing_policy_override"
    rule = [
        item for item in plan["text_overrides"]
        if item["clip_id"] == "game_fix_pending" and item["source"] == derive.TRAILING_RULE
    ]
    assert len(rule) == 1
    assert rule[0]["overridden_text"] == "Во-первых..."


def test_trailing_punctuation_replacement_unit() -> None:
    def apply(text: str) -> tuple[str, dict[str, Any]]:
        return derive.replace_trailing_punctuation(text)

    assert apply("Он будет мешать нам.)")[0] == "Он будет мешать нам."
    assert apply("Привет!)")[0] == "Привет!"
    assert apply("Поможешь мне?)")[0] == "Поможешь мне?"
    assert apply("Кажусь?)")[0] == "Кажусь?"
    assert apply("И теперь ты тут.)")[0] == "И теперь ты тут."
    assert apply("Спасибо)")[0] == "Спасибо."
    assert apply("Жаль, что не могу(")[0] == "Жаль, что не могу."
    assert apply("...сломался(")[0] == "...сломался."
    assert apply("Привет))")[0] == "Привет."
    assert apply("Прости,")[0] == "Прости..."
    assert apply("Чем у меня,")[0] == "Чем у меня..."
    assert apply("Во-первых,")[0] == "Во-первых..."
    assert apply("Прости, ")[0] == "Прости..."
    assert apply("Привет...,")[0] == "Привет..."
    assert apply("Привет…,")[0] == "Привет…"
    assert apply("Это игровое условие:")[0] == "Это игровое условие:"
    assert apply("Морковка:")[0] == "Морковка:"
    assert apply("Он для красоты:")[0] == "Он для красоты:"
    assert apply("Из интернета:")[0] == "Из интернета:"
    assert apply("(внутри, всё: ок)")[0] == "(внутри, всё: ок."
    assert apply("Привет, мир: да.")[0] == "Привет, мир: да."
    assert apply("Что?!")[0] == "Что?!"
    assert apply("Привет…")[0] == "Привет…"
    assert apply("— Привет —")[0] == "— Привет —"
    assert apply("«Зачем?».")[0] == "«Зачем?»."
    assert apply("ёжик")[0] == "ёжик"
    assert apply("доро́гой")[0] == "доро́гой"
    assert apply("Привет, .")[0] == "Привет, ."
    assert apply("Привет")[0] == "Привет"
    assert apply("")[0] == ""
    assert apply("   ")[0] == "   "
    assert apply("Привет   ")[0] == "Привет"
    # Mixed tails are deterministic: comma has priority, bracket after terminal is removed.
    assert apply("Привет,)")[0] == "Привет..."
    assert apply("Привет),")[0] == "Привет..."
    assert apply("))")[0] == "."
    assert apply(")")[0] == "."
    assert apply(",")[0] == "..."
    assert apply("):")[0] == ":"
    assert apply("Привет):")[0] == "Привет:"
    assert apply("Привет:)")[0] == "Привет:"

    text, meta = apply("Спасибо)")
    assert text == "Спасибо."
    assert meta["changed"] is True
    assert meta["kind"] == "bracket"
    assert meta["original_tail"] == ")"
    assert meta["replacement"] == "."
    assert meta["brackets_to_period"] is True

    text, meta = apply("Привет!)")
    assert text == "Привет!"
    assert meta["brackets_removed_existing_end"] is True
    assert meta["replacement"] == ""

    text, meta = apply("Прости,")
    assert text == "Прости..."
    assert meta["commas_to_ellipsis"] is True
    assert meta["original_tail"] == ","
    assert meta["replacement"] == "..."

    text, meta = apply("Привет...,")
    assert text == "Привет..."
    assert meta["commas_deduped_existing_ellipsis"] is True
    assert meta["replacement"] == ""

    text, meta = apply("Морковка:")
    assert text == "Морковка:"
    assert meta["changed"] is False
    assert meta["colon_kept"] is True

    text, meta = apply("Привет,)")
    assert text == "Привет..."
    assert meta["mixed_tail"] is True
    assert meta["comma_tail"] is True and meta["bracket_tail"] is True

    text, meta = apply("Привет):")
    assert text == "Привет:"
    assert meta["colon_kept"] is True and meta["mixed_tail"] is True


def test_manual_pure_trailing_override_is_superseded(tmp_path: Path) -> None:
    source_dir, _ = _make_source_run(tmp_path)
    base = json.loads(_write_policy(tmp_path, name="base.json").read_text(encoding="utf-8"))
    base["text_overrides"]["game_keep"] = {
        "original_text": "Обычная фраза,",
        "text": "Обычная фраза",
        "status": "applied",
        "note": "pure trailing removal",
    }
    base["text_overrides"]["game_keep_text"]["text"] = "Привет, ёжик, — сказал он…!"
    path = tmp_path / "supersede.json"
    path.write_text(json.dumps(base, ensure_ascii=False), encoding="utf-8")
    plan = derive.build_derivation(source_dir, path)
    manual = [item for item in plan["text_overrides"] if item["clip_id"] == "game_keep"]
    assert len(manual) == 2
    manual_row = next(item for item in manual if item["source"] == "manual")
    rule_row = next(item for item in manual if item["source"] == derive.TRAILING_RULE)
    assert manual_row["overridden_text"] == "Обычная фраза"
    assert manual_row["original_text"] == "Обычная фраза,"
    assert manual_row["status"] == "applied"
    assert manual_row["superseded_by_trailing_rule"] is True
    assert manual_row["effective"] is False
    assert manual_row["note"] == "pure trailing removal"
    assert manual_row["decision_event_id"] == "evt-game_keep"
    assert rule_row["original_text"] == "Обычная фраза,"
    assert rule_row["overridden_text"] == "Обычная фраза..."
    manifest = {row["clip_id"]: row for row in plan["manifest"]}
    assert manifest["game_keep"]["text"] == "Обычная фраза..."
    assert manifest["game_keep"]["original_text"] == "Обычная фраза,"
    assert manifest["game_keep"]["text_action"] == "trailing_punctuation_replacement"
    dispositions = {row["clip_id"]: row for row in plan["dispositions"]}
    assert "superseded" in dispositions["game_keep"]["note"]
    assert plan["counts"]["text_overrides"]["superseded"] == 1
    assert plan["counts"]["text_overrides"]["effective_applied"] == 2


def test_derive_separate_pool_policy_and_status(tmp_path: Path) -> None:
    source_dir, _ = _make_source_run(tmp_path)
    policy_path = _write_policy(
        tmp_path,
        name="policy_separate.json",
        verdict_rules={
            "keep": "include",
            "fix_text": "include",
            "review": "separate_pool:review_pool",
            "exclude_candidate": "separate_pool",
            "regenerate": "pending",
            "unreviewed": "include",
        },
    )
    plan = derive.build_derivation(source_dir, policy_path)
    counts = plan["counts"]
    assert counts["included"] == 8
    assert counts["pending"] == 0
    assert counts["excluded"] == 0
    assert counts["separate_pool"] == 2
    assert counts["separate_pool_by_name"] == {"review_pool": 1, "separate_pool": 1}
    assert plan["status"] == "partial"
    assert plan["status_reason"] == "separate_pool_present"
    result = derive.write_derived_run(plan, tmp_path / "runs", run_id="derived_sep")
    derived_dir = result["run_dir"]
    dispositions = {row["clip_id"]: row for row in _rows(derived_dir / "dispositions.jsonl")}
    assert dispositions["game_review"]["inclusion"] == "separate_pool"
    assert dispositions["game_review"]["separate_pool"] == "review_pool"
    assert dispositions["game_review"]["exclusion_class"] is None
    assert dispositions["game_exclude"]["inclusion"] == "separate_pool"
    assert dispositions["game_exclude"]["separate_pool"] == "separate_pool"
    assert dispositions["game_unreviewed"]["inclusion"] == "include"
    sep_review = _rows(derived_dir / "separate_pool" / "review_pool.jsonl")
    sep_default = _rows(derived_dir / "separate_pool" / "separate_pool.jsonl")
    assert [row["clip_id"] for row in sep_review] == ["game_review"]
    assert [row["clip_id"] for row in sep_default] == ["game_exclude"]
    assert not _rows(derived_dir / "excluded" / "game_processed_voice.jsonl")
    manifest_ids = {row["clip_id"] for row in _rows(derived_dir / "manifest.jsonl")}
    assert "game_review" not in manifest_ids and "game_exclude" not in manifest_ids
    split_data = json.loads((derived_dir / "split.json").read_text(encoding="utf-8"))
    assert split_data["separate_pool_distribution"] == {"review_pool": 1, "separate_pool": 1}
    assert split_data["separate_pool"]["review_pool"]["clip_ids"] == ["game_review"]
    assert split_data["separate_pool"]["separate_pool"]["by_source"] == {"game": 1}
    meta = json.loads((derived_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial"
    assert meta["status_reason"] == "separate_pool_present"
    assert meta["separate_pool"]["total"] == 2
    assert meta["separate_pool"]["by_name"] == {"review_pool": 1, "separate_pool": 1}
    report = (derived_dir / "report.md").read_text(encoding="utf-8")
    assert "status_reason=separate_pool_present" in report
    assert "separate_pool/review_pool.jsonl" in report
    assert "review_pool" in report and "game_review" in report
    assert "Separate_pool-клипов нет" not in report


def test_split_override_moves_included_clip_and_records_provenance(tmp_path: Path) -> None:
    source_dir, _ = _make_source_run(tmp_path)
    source_manifest = {row["clip_id"]: row for row in _rows(tmp_path / "dataset" / "manifest.jsonl")}
    policy_path = _write_policy(
        tmp_path, name="policy_split.json", split_overrides={"teacher_plain": "train"}
    )
    plan = derive.build_derivation(source_dir, policy_path)
    counts = plan["counts"]
    assert counts["included"] == 7
    assert counts["source_by_split"] == {"dev": 3, "train": 7}
    assert counts["included_by_split"] == {"dev": 0, "train": 7}
    assert counts["inclusion_by_split"].get("dev:include", 0) == 0
    assert counts["inclusion_by_split"]["train:include"] == 7
    assert counts["inclusion_by_split"]["dev:pending"] == 2
    assert counts["inclusion_by_split"]["train:pending"] == 1

    manifest_by_id = {row["clip_id"]: row for row in plan["manifest"]}
    assert manifest_by_id["teacher_plain"]["split"] == "train"
    dispositions_by_id = {row["clip_id"]: row for row in plan["dispositions"]}
    assert dispositions_by_id["teacher_plain"]["split"] == "train"
    assert dispositions_by_id["game_review"]["split"] == "dev"
    assert dispositions_by_id["game_unreviewed"]["split"] == "train"
    for clip_id, row in manifest_by_id.items():
        if clip_id != "teacher_plain":
            assert row["split"] == source_manifest[clip_id]["split"]

    split = plan["split"]
    assert split["source_distribution"] == {"dev": 3, "train": 7}
    assert split["included_distribution"] == {"dev": 0, "train": 7}
    assert split["excluded_distribution"] == {"dev": 0, "train": 0}
    assert split["pending_distribution"] == {"dev": 2, "train": 1}
    assert split["included"]["dev"] == []
    assert split["included"]["train"] == [
        row["clip_id"] for row in plan["manifest"] if row["split"] == "train"
    ]
    assert "teacher_plain" in split["included"]["train"]
    assert split["split_overrides"] == {"teacher_plain": {"from": "dev", "to": "train"}}

    included_ids = {row["clip_id"] for row in plan["manifest"]}
    expected_included_train_s = round(
        sum(source_manifest[clip_id]["duration_s"] for clip_id in included_ids), 6
    )
    assert plan["durations"]["included_by_split_s"] == {
        "dev": 0.0,
        "train": pytest.approx(expected_included_train_s, abs=1e-5),
    }
    assert plan["durations"]["source_total_s"] == pytest.approx(
        sum(row["duration_s"] for row in source_manifest.values()), abs=1e-5
    )

    result = derive.write_derived_run(plan, tmp_path / "runs", run_id="derived_split")
    derived_dir = result["run_dir"]
    manifest = {row["clip_id"]: row for row in _rows(derived_dir / "manifest.jsonl")}
    assert manifest["teacher_plain"]["split"] == "train"
    dispositions = {row["clip_id"]: row for row in _rows(derived_dir / "dispositions.jsonl")}
    assert dispositions["teacher_plain"]["split"] == "train"
    assert dispositions["game_review"]["split"] == "dev"
    split_json = json.loads((derived_dir / "split.json").read_text(encoding="utf-8"))
    assert split_json["split_overrides"] == {"teacher_plain": {"from": "dev", "to": "train"}}
    assert split_json["included_distribution"] == {"dev": 0, "train": 7}
    assert split_json["included"]["dev"] == []
    assert "teacher_plain" in split_json["included"]["train"]
    meta = json.loads((derived_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["counts"]["included_by_split"] == {"dev": 0, "train": 7}
    assert meta["counts"]["inclusion_by_split"]["train:include"] == 7
    assert meta["durations_s"]["included_by_split_s"]["dev"] == 0.0
    assert meta["durations_s"]["included_by_split_s"]["train"] == pytest.approx(
        expected_included_train_s, abs=1e-5
    )
    policy_json = json.loads((derived_dir / "policy.json").read_text(encoding="utf-8"))
    assert policy_json["split_overrides"] == {"teacher_plain": "train"}
    report = (derived_dir / "report.md").read_text(encoding="utf-8")
    assert "policy.split_overrides" in report
    assert "teacher_plain" in report and "dev→train" in report
    assert "Train/dev для всех включённых клипов совпадают с исходными" not in report

    reverse_policy = _write_policy(
        tmp_path, name="policy_split_reverse.json", split_overrides={"game_keep": "dev"}
    )
    reverse_plan = derive.build_derivation(source_dir, reverse_policy)
    assert reverse_plan["counts"]["included_by_split"] == {"dev": 2, "train": 5}
    assert reverse_plan["split"]["split_overrides"] == {
        "game_keep": {"from": "train", "to": "dev"}
    }
    reverse_manifest = {row["clip_id"]: row for row in reverse_plan["manifest"]}
    assert reverse_manifest["game_keep"]["split"] == "dev"
    assert "game_keep" in reverse_plan["split"]["included"]["dev"]


def test_split_override_validation_errors(tmp_path: Path) -> None:
    source_dir, _ = _make_source_run(tmp_path)
    base = json.loads(_write_policy(tmp_path, name="split_base.json").read_text(encoding="utf-8"))
    bad_ref = tmp_path / "split_bad_ref.json"
    for split_overrides, expected in (
        ({"missing_clip": "train"}, "unknown clip_id"),
        ({"game_review": "train"}, "requires an included clip"),
    ):
        data = copy.deepcopy(base)
        data["split_overrides"] = split_overrides
        bad_ref.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(derive.DeriveError, match=expected):
            derive.build_derivation(source_dir, bad_ref)

    excluded_data = copy.deepcopy(base)
    excluded_data["verdict_rules"] = {
        "keep": "include",
        "fix_text": "include",
        "review": "pending",
        "exclude_candidate": "exclude",
        "regenerate": "pending",
        "unreviewed": "pending",
    }
    excluded_data["split_overrides"] = {"game_exclude": "train"}
    bad_ref.write_text(json.dumps(excluded_data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(derive.DeriveError, match="requires an included clip"):
        derive.build_derivation(source_dir, bad_ref)

    separate_data = copy.deepcopy(base)
    separate_data["verdict_rules"] = {
        "keep": "include",
        "fix_text": "include",
        "review": "separate_pool:review_pool",
        "exclude_candidate": "pending",
        "regenerate": "pending",
        "unreviewed": "pending",
    }
    separate_data["split_overrides"] = {"game_review": "train"}
    bad_ref.write_text(json.dumps(separate_data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(derive.DeriveError, match="requires an included clip"):
        derive.build_derivation(source_dir, bad_ref)

    bad_type = tmp_path / "split_bad_type.json"
    type_data = copy.deepcopy(base)
    type_data["split_overrides"] = ["teacher_plain"]
    bad_type.write_text(json.dumps(type_data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(derive.DeriveError, match="policy.split_overrides must be a table/object"):
        derive.load_policy(bad_type)

    bad_target = tmp_path / "split_bad_target.json"
    target_data = copy.deepcopy(base)
    target_data["split_overrides"] = {"teacher_plain": "val"}
    bad_target.write_text(json.dumps(target_data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(derive.DeriveError, match="must be 'train' or 'dev'"):
        derive.load_policy(bad_target)


def test_split_overrides_absent_and_empty_preserve_source_split(tmp_path: Path) -> None:
    source_dir, _ = _make_source_run(tmp_path)
    source_manifest = {row["clip_id"]: row for row in _rows(tmp_path / "dataset" / "manifest.jsonl")}
    absent_path = _write_policy(tmp_path, name="split_absent.json")
    empty_path = _write_policy(tmp_path, name="split_empty.json", split_overrides={})
    absent_plan = derive.build_derivation(source_dir, absent_path)
    empty_plan = derive.build_derivation(source_dir, empty_path)
    for plan in (absent_plan, empty_plan):
        assert plan["policy"]["split_overrides"] == {}
        assert plan["split"]["source_distribution"] == {"dev": 3, "train": 7}
        assert plan["split"]["included_distribution"] == {"dev": 1, "train": 6}
        assert "split_overrides" not in plan["split"]
        assert plan["counts"]["included_by_split"] == {"dev": 1, "train": 6}
        for row in plan["manifest"]:
            assert row["split"] == source_manifest[row["clip_id"]]["split"]
        for row in plan["dispositions"]:
            assert row["split"] == source_manifest[row["clip_id"]]["split"]
    for key in ("manifest", "dispositions", "split", "counts", "durations"):
        assert absent_plan[key] == empty_plan[key]

    result = derive.write_derived_run(empty_plan, tmp_path / "runs", run_id="derived_no_override")
    derived_dir = result["run_dir"]
    split_data = json.loads((derived_dir / "split.json").read_text(encoding="utf-8"))
    assert "split_overrides" not in split_data
    policy_json = json.loads((derived_dir / "policy.json").read_text(encoding="utf-8"))
    assert policy_json["split_overrides"] == {}
    report = (derived_dir / "report.md").read_text(encoding="utf-8")
    assert "policy.split_overrides" not in report
    assert "Явные split overrides" not in report
    assert "Train/dev для всех включённых клипов совпадают с исходными" in report

    toml_path = tmp_path / "split_policy.toml"
    toml_path.write_text(
        'schema_version = 1\n[split_overrides]\n"clip_one" = "train"\n', encoding="utf-8"
    )
    policy, _ = derive.load_policy(toml_path)
    assert policy["split_overrides"] == {"clip_one": "train"}
    toml_path.write_text(
        'schema_version = 1\n[split_overrides]\n"clip_one" = "test"\n', encoding="utf-8"
    )
    with pytest.raises(derive.DeriveError, match="must be 'train' or 'dev'"):
        derive.load_policy(toml_path)


def test_derive_rejects_unknown_decision_clip_and_bad_manifest_metadata(tmp_path: Path) -> None:
    source_dir, _ = _make_source_run(tmp_path)
    policy_path = _write_policy(tmp_path)
    decisions_path = source_dir / "decisions.jsonl"
    ghost = {
        "event_id": "evt-ghost",
        "review_id": "r:ghost",
        "clip_id": "ghost_clip",
        "wav_sha256": "0" * 64,
        "text_sha256": "0" * 64,
        "revision": 1,
        "supersedes": None,
        "verdict": "fix_text",
        "defects": [],
        "comment": "ghost",
        "created_at": "2026-12-27T00:00:00Z",
        "reviewer": "local",
    }
    with open(decisions_path, "ab") as handle:
        handle.write((json.dumps(ghost, ensure_ascii=False) + "\n").encode("utf-8"))
    with pytest.raises(derive.DeriveError, match="unknown clip_id|missing from source manifest"):
        derive.build_derivation(source_dir, policy_path)

    # Fresh source copy for metadata failure tests.
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    source_dir2, _ = _make_source_run(tmp2)
    meta_path = source_dir2 / "run.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    del meta["inputs"]["manifest_sha256"]
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(derive.DeriveError, match="manifest_sha256"):
        derive.build_derivation(source_dir2, policy_path)

    tmp3 = tmp_path / "third"
    tmp3.mkdir()
    source_dir3, _ = _make_source_run(tmp3)
    manifest_path = tmp3 / "dataset" / "manifest.jsonl"
    rows = _rows(manifest_path)
    rows[0]["wav_sha256"] = "not-a-sha256"
    manifest_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    meta3_path = source_dir3 / "run.json"
    meta3 = json.loads(meta3_path.read_text(encoding="utf-8"))
    meta3["inputs"]["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    meta3_path.write_text(json.dumps(meta3, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(derive.DeriveError, match="wav_sha256"):
        derive.build_derivation(source_dir3, policy_path)


@pytest.mark.skipif(not (REAL_RUN.is_dir() and REAL_POLICY.is_file()), reason="real audit run is unavailable")
def test_real_run_read_only_counts_and_overrides() -> None:
    assert CANONICAL_MANIFEST.is_file()
    canonical_before = hashlib.sha256(CANONICAL_MANIFEST.read_bytes()).hexdigest()
    source_before = _tree_hashes(REAL_RUN)
    runs_before = {p.name for p in REAL_RUN.parent.iterdir()}
    plan = derive.build_derivation(REAL_RUN, REAL_POLICY)
    assert _tree_hashes(REAL_RUN) == source_before
    assert {p.name for p in REAL_RUN.parent.iterdir()} == runs_before
    assert hashlib.sha256(CANONICAL_MANIFEST.read_bytes()).hexdigest() == canonical_before

    counts = plan["counts"]
    assert plan["source_info"]["decision_events"] == 414
    assert plan["source_info"]["decision_clips"] == 414
    assert counts["source_clips"] == 1597
    assert counts["dispositions"] == 1597
    assert counts["included"] == 1505
    assert counts["excluded"] == 0
    assert counts["pending"] == 92
    assert counts["separate_pool"] == 0
    assert counts["by_source"] == {"game": 397, "teacher": 1200}
    assert counts["included_by_source"] == {"game": 305, "teacher": 1200}
    assert counts["source_by_split"] == {"dev": 159, "train": 1438}
    assert counts["included_by_split"] == {"dev": 146, "train": 1359}
    assert counts["pending_by_reason"] == {
        "pending_owner_decision_exclude_candidate": 17,
        "pending_owner_decision_review": 75,
    }
    assert counts["pending_by_source_split"] == {"game:dev": 13, "game:train": 79}
    assert counts["text_overrides"] == {
        "total": 37,
        "applied": 35,
        "pending_confirmation": 2,
        "superseded": 22,
        "effective_applied": 13,
        "rule_applied": 85,
        "records_total": 122,
        "manifest_changed": 98,
        "manifest_changed_by_source": {"game": 75, "teacher": 23},
    }
    assert counts["text_rules"][derive.TRAILING_RULE] == {
        "enabled": True,
        "rule_version": 2,
        "replacements": {"brackets": ".", "comma": "...", "colon": "keep"},
        "tail_chars": ["(", ")", ",", ":"],
        "changed_clips": 85,
        "changed_by_source": {"game": 62, "teacher": 23},
        "bracket_tails": 49,
        "brackets_to_period": 34,
        "brackets_removed_existing_end": 15,
        "comma_tails": 36,
        "commas_to_ellipsis": 36,
        "commas_deduped_existing_ellipsis": 0,
        "colons_kept": 4,
        "mixed_tails": 0,
        "kind_counts": {"bracket": 34, "bracket_removed": 15, "colon": 4, "comma": 36},
        "records": 85,
    }
    assert counts["excluded_by_class"] == {}
    assert plan["status"] == "partial"
    assert plan["status_reason"] == "pending_clips_present"

    dispositions = {row["clip_id"]: row for row in plan["dispositions"]}
    assert len(dispositions) == 1597
    teacher_rows = [row for row in dispositions.values() if row["source"] == "teacher"]
    assert len(teacher_rows) == 1200
    assert all(row["inclusion"] == "include" for row in teacher_rows)
    assert all(row["decision_source"] == "owner_bulk_policy" for row in teacher_rows)
    assert all(row["decision_event_id"] is None for row in teacher_rows)
    assert all(row["reason"] == "owner_bulk_keep" for row in teacher_rows)
    p002 = dispositions["p002_01"]
    assert p002["inclusion"] == "include"
    assert p002["verdict"] == "review"
    assert "вздох" in p002["note"]
    assert "047e8360-ff95-4328-8cf0-0d6079bfde7f" in p002["note"]
    assert plan["split"]["excluded_dev"] == []
    assert plan["split"]["pending_game_dev_count"] == 13
    new_keeps = {
        P + "Location1_22_01", P + "Location20_20_01", P + "Location3_134_01",
        P + "Location3_260_01", P + "Location3_262_01", P + "Location3_29_01",
        P + "Location4_286_01", P + "Location4_328_01",
    }
    for clip_id in new_keeps:
        assert dispositions[clip_id]["verdict"] == "keep"
        assert dispositions[clip_id]["inclusion"] == "include"
    new_reviews = {
        P + "Location14_18_01", P + "Location20_11_01", P + "Location20_25_01",
        P + "Location20_5_01", P + "Location20_63_01", P + "Location20_65_01",
    }
    for clip_id in new_reviews:
        assert dispositions[clip_id]["verdict"] == "review"
        assert dispositions[clip_id]["inclusion"] == "pending"
        assert dispositions[clip_id]["split"] == "train"

    manual_rows = [row for row in plan["text_overrides"] if row["source"] == "manual"]
    rule_rows = [row for row in plan["text_overrides"] if row["source"] == derive.TRAILING_RULE]
    assert len(manual_rows) == 37
    assert len(rule_rows) == 85
    assert len(plan["text_overrides"]) == 122
    override_by_id = {row["clip_id"]: row for row in manual_rows}
    assert len(override_by_id) == 37
    pending_overrides = {
        row["clip_id"] for row in manual_rows if row["status"] == "pending_confirmation"
    }
    assert pending_overrides == {
        P + "Location3_225_01", P + "Location4_123_01",
    }
    for clip_id in pending_overrides:
        row = override_by_id[clip_id]
        assert row["original_text"] == row["overridden_text"]
        assert row["needs_confirmation"] is True
        assert row["superseded_by_trailing_rule"] is False
    superseded_ids = {
        row["clip_id"] for row in manual_rows if row["superseded_by_trailing_rule"]
    }
    assert len(superseded_ids) == 22
    assert {
        P + "Location11_4_01", P + "Location11_8_01", P + "Location3_105_01",
        P + "Location4_222_01", P + "Location3_379_01", P + "Location1_36_01",
        P + "Location1_49_01", P + "Location3_151_01", P + "Location3_232_01",
    } <= superseded_ids
    keep_text_ids = {
        P + "Location15_100_01", P + "Location1_36_01", P + "Location1_42_01",
        P + "Location1_49_01", P + "Location3_15_01", P + "Location3_344_01", P + "Location3_9_01",
    }
    assert keep_text_ids <= set(override_by_id)
    for clip_id in keep_text_ids:
        assert dispositions[clip_id]["verdict"] == "keep"
        assert dispositions[clip_id]["inclusion"] == "include"
        assert override_by_id[clip_id]["source"] == "manual"
        assert override_by_id[clip_id]["status"] == "applied"
    assert override_by_id[P + "Location1_42_01"]["superseded_by_trailing_rule"] is False
    assert override_by_id[P + "Location1_42_01"]["effective"] is True
    assert override_by_id[P + "Location1_36_01"]["superseded_by_trailing_rule"] is True
    assert override_by_id[P + "Location1_36_01"]["effective"] is False
    non_text_keep = {
        P + "Location14_203_01", P + "Location14_28_01", P + "Location3_148_01",
        P + "Location3_354_01", P + "Location4_92_01",
    }
    assert not (non_text_keep & set(override_by_id))
    assert override_by_id[P + "Location1_42_01"]["overridden_text"] == (
        "Я бы хотела, чтобы ты посещал меня чаще!"
    )
    assert override_by_id[P + "Location1_36_01"]["original_text"].endswith("(")
    assert override_by_id[P + "Location1_36_01"]["overridden_text"] == (
        "А ещё… Тот телевизор — он был крут, но он так быстро сломался"
    )
    assert override_by_id[P + "Location3_228_01"]["overridden_text"] == "Зачем?"
    assert override_by_id[P + "Location4_359_01"]["overridden_text"] == "Ой... Что?"
    assert override_by_id[P + "Location4_359_01"]["needs_confirmation"] is True
    assert override_by_id[P + "Location4_225_01"]["needs_confirmation"] is True
    assert all(
        dispositions[clip_id]["inclusion"] == "include"
        for clip_id in override_by_id
    )
    assert P + "Location3_105_01" in superseded_ids
    assert override_by_id[P + "Location3_105_01"]["overridden_text"] == "Морковка"
    assert override_by_id[P + "Location4_222_01"]["overridden_text"] == "Из интернета"
    assert override_by_id[P + "Location11_4_01"]["overridden_text"] == "Прости"
    assert override_by_id[P + "Location11_8_01"]["overridden_text"] == "Я тут ни при чём"
    rule_by_id = {row["clip_id"]: row for row in rule_rows}
    assert len(rule_by_id) == 85
    assert rule_by_id[P + "Location3_225_01"]["original_text"] == "Во-первых,"
    assert rule_by_id[P + "Location3_225_01"]["overridden_text"] == "Во-первых..."
    assert rule_by_id[P + "Location3_225_01"]["original_tail"] == ","
    assert rule_by_id[P + "Location3_225_01"]["replacement"] == "..."
    assert P + "Location4_123_01" not in rule_by_id
    assert rule_by_id[P + "Location3_134_01"]["original_text"] == "Теперь есть отражение)"
    assert rule_by_id[P + "Location3_134_01"]["overridden_text"] == "Теперь есть отражение."
    assert rule_by_id[P + "Location3_134_01"]["replacement"] == "."
    assert rule_by_id[P + "Location4_286_01"]["original_text"] == "Этот портал нам теперь не нужен,"
    assert rule_by_id[P + "Location4_286_01"]["overridden_text"] == "Этот портал нам теперь не нужен..."
    assert rule_by_id[P + "Location4_286_01"]["replacement"] == "..."
    assert rule_by_id["p009_01"]["overridden_text"] == "Он будет мешать нам."
    assert rule_by_id["p009_01"]["original_tail"] == ")"
    assert rule_by_id["p009_01"]["replacement"] == ""
    assert rule_by_id["p014_01"]["overridden_text"] == "Чем у меня..."
    assert rule_by_id["p026_01"]["overridden_text"] == "Ты поймёшь, в чём дело..."
    assert "p060_01" not in rule_by_id
    assert rule_by_id[P + "Location1_15_01"]["overridden_text"] == "Поможешь мне?"
    assert rule_by_id[P + "Location11_2_01"]["overridden_text"] == "Привет!"
    assert rule_by_id[P + "Location11_4_01"]["overridden_text"] == "Прости..."
    assert rule_by_id[P + "Location11_8_01"]["overridden_text"] == "Я тут ни при чём."
    assert rule_by_id[P + "Location3_379_01"]["overridden_text"] == "Кажусь?"
    assert rule_by_id[P + "Location3_379_01"]["replacement"] == ""
    assert rule_by_id[P + "Location1_36_01"]["overridden_text"] == (
        "А ещё… Тот телевизор — он был крут, но он так быстро сломался."
    )
    assert rule_by_id[P + "Location1_49_01"]["overridden_text"] == "Жаль, что не могу."
    assert rule_by_id[P + "Location3_232_01"]["overridden_text"] == "Твоего мира."
    assert sum(1 for row in rule_rows if row["rule_version"] == 2) == 85
    assert all(row["status"] == "applied" for row in rule_rows)
    assert all(row["source"] == derive.TRAILING_RULE for row in rule_rows)
    assert all(row["effective"] is True for row in rule_rows)
    assert all(row["superseded_by_trailing_rule"] is False for row in rule_rows)

    manifest_by_id = {row["clip_id"]: row for row in plan["manifest"]}
    assert len(manifest_by_id) == 1505
    assert P + "Location3_225_01" in manifest_by_id
    assert manifest_by_id[P + "Location3_225_01"]["text"] == "Во-первых..."
    assert manifest_by_id[P + "Location3_225_01"]["text_action"] == (
        "manual_pending_confirmation+trailing_punctuation_replacement"
    )
    assert manifest_by_id[P + "Location4_123_01"]["text"] == "Просто..."
    assert manifest_by_id[P + "Location4_123_01"]["text_action"] == "manual_pending_confirmation"
    assert manifest_by_id[P + "Location1_42_01"]["text"] == (
        "Я бы хотела, чтобы ты посещал меня чаще!"
    )
    assert manifest_by_id[P + "Location1_42_01"]["text_action"] == "manual_override"
    assert manifest_by_id[P + "Location3_228_01"]["text"] == "Зачем?"
    assert manifest_by_id[P + "Location3_228_01"]["text_action"] == "manual_override"
    assert manifest_by_id[P + "Location3_134_01"]["text"] == "Теперь есть отражение."
    assert manifest_by_id[P + "Location3_134_01"]["text_action"] == (
        "trailing_punctuation_replacement"
    )
    assert manifest_by_id[P + "Location11_4_01"]["text"] == "Прости..."
    assert manifest_by_id[P + "Location11_8_01"]["text"] == "Я тут ни при чём."
    assert manifest_by_id[P + "Location3_105_01"]["text"] == "Морковка:"
    assert manifest_by_id[P + "Location3_105_01"]["text_action"] == "none"
    assert manifest_by_id[P + "Location4_222_01"]["text"] == "Из интернета:"
    assert manifest_by_id[P + "Location4_222_01"]["text_action"] == "none"
    assert manifest_by_id[P + "Location3_379_01"]["text"] == "Кажусь?"
    assert manifest_by_id[P + "Location3_379_01"]["text_action"] == (
        "trailing_punctuation_replacement"
    )
    assert manifest_by_id[P + "Location1_36_01"]["text"].endswith("сломался.")
    assert manifest_by_id[P + "Location1_49_01"]["text"] == "Жаль, что не могу."
    assert manifest_by_id[P + "Location3_151_01"]["text"] == "И теперь ты тут."
    assert manifest_by_id[P + "Location3_232_01"]["text"] == "Твоего мира."
    assert manifest_by_id[P + "Location3_260_01"]["text"] == "А ещё он рабочий!"
    assert manifest_by_id[P + "Location3_260_01"]["text_action"] == "none"
    colon_kept_ids = {
        row["clip_id"] for row in plan["manifest"] if row["text"].rstrip().endswith(":")
    }
    assert colon_kept_ids == {
        "p060_01", P + "Location3_258_01", P + "Location3_105_01", P + "Location4_222_01",
    }
    assert manifest_by_id["p060_01"]["text"] == "Это игровое условие:"
    assert manifest_by_id["p060_01"]["text_action"] == "none"
    assert manifest_by_id[P + "Location3_258_01"]["text"] == "Он для красоты:"
    for row in manual_rows:
        if row["effective"]:
            assert manifest_by_id[row["clip_id"]]["text"] == row["overridden_text"]
    assert sum(row["text_overridden"] for row in plan["manifest"]) == 98
    assert sum(row["text_action"] == "manual_pending_confirmation" for row in plan["manifest"]) == 1
    assert sum(
        "manual_pending_confirmation" in row["text_action"] for row in plan["manifest"]
    ) == 2
    assert sum(row["text_action"] == "manual_override" for row in plan["manifest"]) == 13
    assert sum(
        row["text_action"] == "trailing_punctuation_replacement" for row in plan["manifest"]
    ) == 84
    assert sum(
        row["text_action"] == "manual_override+trailing_punctuation_replacement"
        for row in plan["manifest"]
    ) == 0
    for row in plan["manifest"]:
        assert row["audio"] == f"audio/{row['clip_id']}.wav"
        assert row["split"] == dispositions[row["clip_id"]]["split"]
        assert row["text"] == row["text"].rstrip()
        assert not any(row["text"].endswith(ch) for ch in [",", ")", "("])
    assert plan["durations"]["source_total_s"] == pytest.approx(5009.796157, abs=0.01)
    assert plan["durations"]["included_total_s"] == pytest.approx(4830.924544, abs=0.01)
    assert plan["durations"]["included_by_source_s"]["game"] == pytest.approx(469.28531, abs=0.01)
    assert plan["durations"]["game_share_of_included_s"] == pytest.approx(0.097142, abs=0.001)
