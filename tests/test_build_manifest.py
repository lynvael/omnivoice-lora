"""Offline tests for build.json manifests, finalize/validate, legacy provenance, and guards."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from mita import paths
from mita.gguf import convert_mita_gguf as cg
from mita.model import build_compact_model as bc
from mita.model import build_manifest as bm
from mita.model import prune_text_vocab as pv
from mita.train import merge_lora as ml

BUILD_ID = "20261226T000208Z-test"
COMMIT = "3fc979d1cd72492cd679c5ac2611e0d7ac047ba1"
ADAPTER_SHA = "a" * 64


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_entry(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    return {"sha256": _sha(data), "bytes": len(data)}


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _write_version(pkg: Path, backend: str, *, commit: str = "bb78480212d88ba88463d3445109caacb5be68ea") -> None:
    lines = [
        "omnivoice.cpp fork (lynvael/omnivoice.cpp, branch mita)",
        "fork:       https://github.com/lynvael/omnivoice.cpp",
        f"commit:     {commit}",
        "upstream:   ServeurpersoCom/omnivoice.cpp @ c86095415d1b5d7983f8892799e0992a9dbce5e9",
        "ggml:       9b044a1dabb929ba14444fab3fdff5ddebe067ee",
        f"backend:    {backend} (GGML_{backend.upper()}=ON)",
        "compiler:   test compiler",
        "cmake:      cmake version 4.4.2",
        "built:      2026-12-17",
        "platform:   windows-x64",
    ]
    _write(pkg / "VERSION.txt", ("\n".join(lines) + "\n").encode("utf-8"))


def _write_package(pkg: Path, backend: str, *, commit: str = "bb78480212d88ba88463d3445109caacb5be68ea") -> None:
    pkg.mkdir(parents=True, exist_ok=True)
    _write(pkg / "omnivoice-tts.exe", f"exe-{backend}".encode())
    _write(pkg / "quantize.exe", f"quantize-{backend}".encode())
    _write(pkg / "ggml.dll", b"ggml")
    _write_version(pkg, backend, commit=commit)
    lines = []
    for p in sorted(pkg.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            lines.append(f"{_sha(p.read_bytes())}  {p.name}")
    _write(pkg / "SHA256SUMS.txt", ("\n".join(lines) + "\n").encode("utf-8"))


def _make_build(tmp_path: Path, build_id: str = BUILD_ID, *, vulkan: bool = True) -> Path:
    build_dir = tmp_path / build_id
    base_files = {
        "config.json": b'{"model": "models"}',
        "model.safetensors": b"MODELS-WEIGHTS",
        "tokenizer.json": b'{"vocab": []}',
        "tokenizer_config.json": b'{"tok": "cfg"}',
        "chat_template.jinja": b"template",
        "audio_tokenizer/config.json": b'{"audio": 1}',
        "audio_tokenizer/model.safetensors": b"AUDIO-WEIGHTS",
    }
    for rel, data in base_files.items():
        _write(build_dir / "models" / rel, data)
    for rel, data in base_files.items():
        if rel == "model.safetensors":
            data = b"PRUNED-WEIGHTS"
        _write(build_dir / "models_compact_pruned" / rel, data)
    _write(build_dir / "models_compact_pruned" / "prune_meta.json", b'{"format_version": 1}')
    for name in bm.GGUF_FILES:
        _write(build_dir / "models_gguf" / name, b"GGUF" + name.encode())
    _write(build_dir / "README.md", b"# card\n")
    _write(build_dir / "build" / "README.md", b"# build\n")
    if vulkan:
        _write_package(build_dir / "build" / "windows-x64" / "vulkan", "Vulkan")
    return build_dir


def _provenance(status: str = "verified") -> dict[str, Any]:
    return {
        "status": status,
        "origin": "rebuild_models",
        "source": {
            "kind": "checkpoint",
            "id": "checkpoint-2800",
            "available": True,
            "sha256": ADAPTER_SHA,
            "bytes": 10,
        },
        "base": {"spec": "k2-fsa/OmniVoice"},
        "transformations": {"pipeline": []},
        "tool_revisions": {},
        "limitations": [],
    }


def _incomplete_files(build_dir: Path) -> dict[str, dict[str, Any]]:
    return {
        rel: entry
        for rel, entry in bm.inventory_public_files(build_dir).items()
        if not rel.startswith(f"{bm.BUILD}/")
    }


def _write_incomplete(build_dir: Path, *, files: dict[str, Any] | None = None) -> None:
    bm.write_incomplete_manifest(
        build_dir,
        provenance=_provenance(),
        files=_incomplete_files(build_dir) if files is None else files,
    )


def _finalize_yes(build_dir: Path) -> dict[str, Any]:
    rc = bm.main(["finalize", "--build-dir", str(build_dir), "--yes"])
    assert rc == 0
    return bm.load_manifest(build_dir)


def _make_legacy_build(tmp_path: Path, build_id: str = BUILD_ID) -> Path:
    build_dir = _make_build(tmp_path, build_id)
    models = build_dir / "models"
    pruned = build_dir / "models_compact_pruned"
    ckpt_path = str(tmp_path / "legacy" / "runs" / "mita_clean_run1" / "checkpoint-2400")
    base_path = f"/home/example/.cache/huggingface/hub/models--k2-fsa--OmniVoice/snapshots/{COMMIT}"
    merge_meta = {
        "created": "2026-12-26T00:02:08+00:00",
        "checkpoint": {
            "path": ckpt_path,
            "adapter_sha256": ADAPTER_SHA,
            "adapter_bytes": 107596368,
            "r": 16,
            "lora_alpha": 32,
            "target_modules": ["q_proj", "v_proj"],
            "modules_to_save": ["audio_embeddings"],
            "base_model_name_or_path": base_path,
        },
        "base": {"spec": base_path, "resolved_path": base_path, "model_safetensors_bytes": 2450344112},
        "output": {
            "path": str(tmp_path / "legacy" / "models"),
            "model_safetensors_sha256": _file_entry(models / "model.safetensors")["sha256"],
            "model_safetensors_bytes": _file_entry(models / "model.safetensors")["bytes"],
            "files": [{"name": "config.json", "bytes": (models / "config.json").stat().st_size}],
        },
        "upstream": {
            "omnivoice_version": "0.2.1",
            "peft_version": "0.21.3",
            "torch_version": "2.8.0+cu128",
            "python": "3.12.14",
        },
    }
    merge_bytes = (json.dumps(merge_meta, indent=2) + "\n").encode("utf-8")
    _write(models / "merge_meta.json", merge_bytes)
    _write(pruned / "merge_meta.json", merge_bytes)

    compact_out_model = {"sha256": "e" * 64, "bytes": 1234}
    compact_meta = {
        "format_version": 1,
        "created": "2026-12-26T00:02:36+00:00",
        "tool": "mita.model.build_compact_model",
        "built_from": {
            "model.safetensors": _file_entry(models / "model.safetensors"),
            "audio_tokenizer/model.safetensors": _file_entry(models / "audio_tokenizer/model.safetensors"),
        },
        "policy": {"llm_dtype": "float16"},
        "output": {
            "model.safetensors": compact_out_model,
            "audio_tokenizer/model.safetensors": _file_entry(pruned / "audio_tokenizer" / "model.safetensors"),
        },
    }
    _write(pruned / "compact_meta.json", (json.dumps(compact_meta, indent=2) + "\n").encode("utf-8"))

    unchanged = ["tokenizer_config.json", "merge_meta.json", "compact_meta.json", "audio_tokenizer/config.json"]
    copied = {
        rel: _file_entry(pruned / rel)
        for rel in ("tokenizer_config.json", "merge_meta.json", "compact_meta.json")
    }
    audio_entries = {
        "config.json": _file_entry(pruned / "audio_tokenizer" / "config.json"),
        "model.safetensors": _file_entry(pruned / "audio_tokenizer" / "model.safetensors"),
    }
    source_files = {
        "model.safetensors": compact_out_model,
        "config.json": {"sha256": "c" * 64, "bytes": 10},
        "tokenizer.json": {"sha256": "d" * 64, "bytes": 10},
        **{rel: _file_entry(pruned / rel) for rel in unchanged},
        "audio_tokenizer/model.safetensors": audio_entries["model.safetensors"],
    }
    prune_meta = {
        "format_version": 1,
        "created": "2026-12-26T00:03:06+00:00",
        "tool": "mita.model.prune_text_vocab",
        "source": {"dir": str(tmp_path / "legacy" / "models_compact"), "files": source_files},
        "vocab": {"base_kept": 100, "total_rows_new": 133},
        "gates": {
            "copied_files": copied,
            "audio_tokenizer_files": audio_entries,
        },
    }
    _write(pruned / "prune_meta.json", (json.dumps(prune_meta, indent=2) + "\n").encode("utf-8"))
    return build_dir


# ---------------------------------------------------------------- inventory / schema
def test_inventory_public_files_hashes_and_excludes_manifest(tmp_path: Path) -> None:
    build_dir = _make_build(tmp_path)
    _write(build_dir / "build.json", b'{"schema_version": 1}')
    inv = bm.inventory_public_files(build_dir)
    assert "build.json" not in inv
    assert "README.md" in inv
    assert "models/config.json" in inv
    assert "models_GGUF" not in inv
    assert "models_gguf/" + bm.GGUF_FILES[0] in inv
    assert "build/windows-x64/vulkan/SHA256SUMS.txt" in inv
    assert list(inv) == sorted(inv)
    actual = (build_dir / "models" / "config.json").read_bytes()
    assert inv["models/config.json"] == {"sha256": _sha(actual), "bytes": len(actual)}


def test_validate_rejects_manifest_escaping_paths_and_bad_entries(tmp_path: Path) -> None:
    build_dir = _make_build(tmp_path)
    _write_incomplete(build_dir)
    doc = _finalize_yes(build_dir)
    doc["files"]["../escape"] = {"sha256": "0" * 64, "bytes": 1}
    bm.write_manifest_atomic(build_dir, doc)
    problems = bm.validate_build(build_dir)
    assert any("unsafe" in p or "dot segments" in p for p in problems), problems

    doc["files"].pop("../escape")
    doc["files"]["models\\config.json"] = {"sha256": "0" * 64, "bytes": 1}
    bm.write_manifest_atomic(build_dir, doc)
    problems = bm.validate_build(build_dir)
    assert any("unsafe or non-POSIX" in p for p in problems), problems


# ---------------------------------------------------------------- finalize normal
def test_finalize_dry_run_then_yes_and_validate(tmp_path: Path) -> None:
    build_dir = _make_build(tmp_path)
    _write_incomplete(build_dir)
    before = bm.load_manifest(build_dir)
    inv = bm.inventory_public_files(build_dir)

    rc = bm.main(["finalize", "--build-dir", str(build_dir)])
    assert rc == 0
    assert bm.load_manifest(build_dir) == before  # dry-run wrote nothing

    rc = bm.main(["finalize", "--build-dir", str(build_dir), "--yes"])
    assert rc == 0
    doc = bm.load_manifest(build_dir)
    assert doc["schema_version"] == 1
    assert doc["build_id"] == build_dir.name
    assert doc["status"] == "complete"
    assert doc["created_at"] == before["created_at"]
    assert isinstance(doc["inventoried_at"], str) and doc["inventoried_at"]
    assert doc["provenance"] == before["provenance"]
    assert doc["files"] == inv
    assert "build.json" not in doc["files"]
    assert bm.validate_build(build_dir) == []
    assert bm.main(["validate", "--build-dir", str(build_dir)]) == 0
    assert bm.main(["validate", "--build-dir", str(build_dir), "--quick"]) == 0


def test_finalize_requires_existing_manifest(tmp_path: Path) -> None:
    build_dir = _make_build(tmp_path)
    rc = bm.main(["finalize", "--build-dir", str(build_dir), "--yes"])
    assert rc == 1
    assert not (build_dir / "build.json").exists()


def test_finalize_rejects_missing_variant_or_bad_package(tmp_path: Path) -> None:
    build_dir = _make_build(tmp_path)
    _write_incomplete(build_dir)
    (build_dir / "models_compact_pruned" / "prune_meta.json").unlink()
    result = bm.finalize_build(build_dir, write=False)
    assert any("prune_meta.json" in p for p in result["problems"]), result["problems"]

    build_dir2 = _make_build(tmp_path, "20261226T000208Z-test2")
    _write_incomplete(build_dir2)
    _write(build_dir2 / "build" / "windows-x64" / "vulkan" / "omnivoice-tts.exe", b"tampered")
    result = bm.finalize_build(build_dir2, write=False)
    assert any("checksum mismatch" in p for p in result["problems"]), result["problems"]
    assert not (build_dir2 / "build.json").read_text(encoding="utf-8").count('"complete"')


def test_validate_allows_partial_and_unknown_provenance(tmp_path: Path) -> None:
    build_dir = _make_build(tmp_path)
    _write_incomplete(build_dir)
    doc = _finalize_yes(build_dir)
    for status in ("partial", "unknown"):
        doc["provenance"]["status"] = status
        bm.write_manifest_atomic(build_dir, doc)
        assert bm.validate_build(build_dir) == [], status
    doc["provenance"]["status"] = "bogus"
    bm.write_manifest_atomic(build_dir, doc)
    assert any("provenance.status" in p for p in bm.validate_build(build_dir))


# ---------------------------------------------------------------- validate rejections
def test_validate_rejects_missing_build_json(tmp_path: Path) -> None:
    build_dir = _make_build(tmp_path)
    problems = bm.validate_build(build_dir)
    assert any("missing private manifest" in p for p in problems), problems


def test_validate_rejects_missing_variant(tmp_path: Path) -> None:
    build_dir = _make_build(tmp_path)
    _write_incomplete(build_dir)
    doc = _finalize_yes(build_dir)
    _write(build_dir / "build.json", (json.dumps(doc) + "\n").encode("utf-8"))
    import shutil

    shutil.rmtree(build_dir / "models_compact_pruned")
    problems = bm.validate_build(build_dir)
    assert any("models_compact_pruned" in p for p in problems), problems


def test_validate_rejects_extra_public_file_and_top_level_entry(tmp_path: Path) -> None:
    build_dir = _make_build(tmp_path)
    _write_incomplete(build_dir)
    _finalize_yes(build_dir)
    _write(build_dir / "models" / "extra.bin", b"extra")
    problems = bm.validate_build(build_dir)
    assert any("unexpected public file not in manifest: models/extra.bin" in p for p in problems), problems

    build_dir2 = _make_build(tmp_path, "20261226T000208Z-test2")
    _write_incomplete(build_dir2)
    _finalize_yes(build_dir2)
    _write(build_dir2 / "notes.txt", b"nope")
    problems = bm.validate_build(build_dir2)
    assert any("unexpected top-level entry: notes.txt" in p for p in problems), problems


def test_validate_rejects_changed_hash_and_changed_size(tmp_path: Path) -> None:
    build_dir = _make_build(tmp_path)
    _write_incomplete(build_dir)
    _finalize_yes(build_dir)
    target = build_dir / "models" / "config.json"
    original = target.read_bytes()
    target.write_bytes(original.upper())  # same length, different hash
    problems = bm.validate_build(build_dir)
    assert any("file hash changed: models/config.json" in p for p in problems), problems

    target.write_bytes(original + b" ")
    problems = bm.validate_build(build_dir)
    assert any("file size changed: models/config.json" in p for p in problems), problems


def test_validate_rejects_bad_package_checksum_and_missing_file(tmp_path: Path) -> None:
    build_dir = _make_build(tmp_path)
    _write_incomplete(build_dir)
    _finalize_yes(build_dir)
    pkg = build_dir / "build" / "windows-x64" / "vulkan"
    (pkg / "quantize.exe").write_bytes(b"tampered-quantize")
    problems = bm.validate_build(build_dir)
    assert any("checksum mismatch for quantize.exe" in p for p in problems), problems

    build_dir2 = _make_build(tmp_path, "20261226T000208Z-test2")
    _write_incomplete(build_dir2)
    _finalize_yes(build_dir2)
    pkg2 = build_dir2 / "build" / "windows-x64" / "vulkan"
    (pkg2 / "ggml.dll").unlink()
    problems = bm.validate_build(build_dir2)
    assert any("lists missing file: ggml.dll" in p for p in problems), problems


def test_validate_rejects_wrong_schema_build_id_and_incomplete_status(tmp_path: Path) -> None:
    build_dir = _make_build(tmp_path)
    _write_incomplete(build_dir)
    doc = _finalize_yes(build_dir)

    bad = dict(doc, schema_version=2)
    bm.write_manifest_atomic(build_dir, bad)
    assert any("schema_version" in p for p in bm.validate_build(build_dir))

    bad = dict(doc, build_id="some-other-build")
    bm.write_manifest_atomic(build_dir, bad)
    assert any("build_id" in p for p in bm.validate_build(build_dir))

    bad = dict(doc, status="incomplete")
    bm.write_manifest_atomic(build_dir, bad)
    problems = bm.validate_build(build_dir)
    assert any("finalize it first" in p for p in problems), problems


def test_validate_rejects_unexpected_package_file_and_package_disagreement(tmp_path: Path) -> None:
    build_dir = _make_build(tmp_path)
    _write_incomplete(build_dir)
    _finalize_yes(build_dir)
    pkg = build_dir / "build" / "windows-x64" / "vulkan"
    (pkg / "extra.dll").write_bytes(b"not-listed")
    problems = bm.validate_build(build_dir)
    assert any("file not listed in SHA256SUMS.txt: extra.dll" in p for p in problems), problems

    build_dir2 = _make_build(tmp_path, "20261226T000208Z-test2")
    _write_incomplete(build_dir2)
    _finalize_yes(build_dir2)
    _write_package(
        build_dir2 / "build" / "windows-x64" / "cuda",
        "CUDA",
        commit="deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
    )
    problems = bm.validate_build(build_dir2)
    assert any("disagree on VERSION.txt" in p for p in problems), problems


# ---------------------------------------------------------------- legacy finalize
def test_legacy_finalize_dry_run_then_yes_preserves_payload(tmp_path: Path) -> None:
    build_dir = _make_legacy_build(tmp_path)
    before_inventory = bm.inventory_public_files(build_dir)
    protected = [
        "README.md",
        "models/merge_meta.json",
        "models_compact_pruned/merge_meta.json",
        "models_compact_pruned/compact_meta.json",
        "models_compact_pruned/prune_meta.json",
    ]
    before_bytes = {rel: (build_dir / rel).read_bytes() for rel in protected}

    rc = bm.main(["finalize", "--build-dir", str(build_dir), "--legacy"])
    assert rc == 0
    assert not (build_dir / "build.json").exists()

    rc = bm.main(["finalize", "--build-dir", str(build_dir), "--legacy", "--yes"])
    assert rc == 0
    doc = bm.load_manifest(build_dir)
    assert doc["schema_version"] == 1
    assert doc["build_id"] == build_dir.name
    assert doc["status"] == "complete"
    assert doc["created_at"] and doc["inventoried_at"]
    prov = doc["provenance"]
    assert prov["status"] == "partial"
    assert prov["origin"] == "legacy_migration"
    source = prov["source"]
    assert source["kind"] == "checkpoint"
    assert source["id"] == "mita_clean_run1/checkpoint-2400"
    assert source["available"] is False
    assert source["sha256"] is None and source["bytes"] is None
    assert source["recorded"]["adapter_sha256"] == ADAPTER_SHA
    assert source["recorded"]["adapter_bytes"] == 107596368
    assert source["adapter_config"]["r"] == 16
    assert source["verified"] == {}
    base = prov["base"]
    assert base["repo"] == "k2-fsa/OmniVoice"
    assert base["commit"] == COMMIT
    assert base["model_safetensors_sha256"] is None
    assert base["recorded"]["model_safetensors_bytes"] == 2450344112
    assert prov["recorded"]["merge"]["model_safetensors_sha256"] == _file_entry(
        build_dir / "models" / "model.safetensors"
    )["sha256"]
    assert prov["verified"]["cross_checks"]["merge_output_model_sha256"] is True
    assert prov["verified"]["cross_checks"]["packages_verified"] is True
    assert "windows-x64/vulkan" in prov["tool_revisions"]["binaries"]
    assert prov["limitations"]
    assert doc["files"] == before_inventory
    assert "build.json" not in doc["files"]
    for rel in protected:
        assert (build_dir / rel).read_bytes() == before_bytes[rel]
    assert bm.inventory_public_files(build_dir) == before_inventory
    assert bm.validate_build(build_dir) == []
    assert bm.main(["validate", "--build-dir", str(build_dir)]) == 0


def test_legacy_finalize_refuses_existing_manifest(tmp_path: Path) -> None:
    build_dir = _make_legacy_build(tmp_path)
    assert bm.main(["finalize", "--build-dir", str(build_dir), "--legacy", "--yes"]) == 0
    original = (build_dir / "build.json").read_bytes()
    assert bm.main(["finalize", "--build-dir", str(build_dir), "--legacy", "--yes"]) == 1
    assert (build_dir / "build.json").read_bytes() == original


def test_legacy_finalize_rejects_inconsistent_meta(tmp_path: Path) -> None:
    build_dir = _make_legacy_build(tmp_path)
    compact_path = build_dir / "models_compact_pruned" / "compact_meta.json"
    compact = json.loads(compact_path.read_text(encoding="utf-8"))
    compact["built_from"]["model.safetensors"]["sha256"] = "0" * 64
    compact_path.write_text(json.dumps(compact, indent=2) + "\n", encoding="utf-8")
    result = bm.finalize_build(build_dir, legacy=True, write=True)
    assert any("built_from.model.safetensors" in p for p in result["problems"]), result["problems"]
    assert not (build_dir / "build.json").exists()


def test_legacy_finalize_rejects_missing_meta(tmp_path: Path) -> None:
    build_dir = _make_legacy_build(tmp_path)
    (build_dir / "models_compact_pruned" / "prune_meta.json").unlink()
    result = bm.finalize_build(build_dir, legacy=True, write=False)
    assert any("prune_meta.json" in p for p in result["problems"]), result["problems"]


# ---------------------------------------------------------------- promoted-build protection
def _repo_with_promoted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, build_id: str = "promo-1") -> Path:
    repo = tmp_path / "repo"
    card = repo / "docs" / "hf" / "README.md"
    card.parent.mkdir(parents=True, exist_ok=True)
    card.write_text("# card\n", encoding="utf-8")
    releases = repo / "artifacts" / "releases"
    releases.mkdir(parents=True, exist_ok=True)
    (releases / "current.json").write_text(
        json.dumps({"schema_version": 1, "release_id": "r1", "build_id": build_id}),
        encoding="utf-8",
    )
    (releases / "r1.json").write_text(
        json.dumps({"schema_version": 1, "release_id": "r1", "build_id": build_id}),
        encoding="utf-8",
    )
    (repo / "artifacts" / "models" / build_id).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    return repo


def test_promoted_build_ids_reads_release_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    releases = repo / "artifacts" / "releases"
    releases.mkdir(parents=True)
    (releases / "current.json").write_text(json.dumps({"build_id": "b-current"}), encoding="utf-8")
    (releases / "r1.json").write_text(json.dumps({"build_id": "b-one"}), encoding="utf-8")
    (releases / "bad.json").write_text("{not json", encoding="utf-8")
    (releases / "unsafe.json").write_text(json.dumps({"build_id": "../escape"}), encoding="utf-8")
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    assert paths.promoted_build_ids() == {"b-current", "b-one"}


def test_promoted_build_conflict_detects_overlaps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo_with_promoted(tmp_path, monkeypatch)
    promoted = repo / "artifacts" / "models" / "promo-1"
    assert bm.promoted_build_conflict(promoted) is not None
    assert bm.promoted_build_conflict(promoted / "models_compact") is not None
    assert bm.promoted_build_conflict(repo / "artifacts" / "models") is not None
    assert bm.promoted_build_conflict(repo / "artifacts" / "models" / "new-build") is None
    assert bm.promoted_build_conflict(tmp_path / "elsewhere") is None


def test_standalone_tools_refuse_promoted_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    repo = _repo_with_promoted(tmp_path, monkeypatch)
    promoted = repo / "artifacts" / "models" / "promo-1"

    monkeypatch.setattr(sys, "argv", ["build_compact_model", "--dst", str(promoted / "models_compact")])
    with pytest.raises(SystemExit):
        bc.main()
    err = capsys.readouterr().err
    assert "promoted build 'promo-1'" in err and "use a new build ID instead" in err

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prune_text_vocab",
            "--src",
            str(repo / "artifacts" / "models" / "other" / "models_compact"),
            "--dst",
            str(promoted / "models_compact_pruned"),
        ],
    )
    with pytest.raises(SystemExit):
        pv.main()
    err = capsys.readouterr().err
    assert "promoted build 'promo-1'" in err

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_mita_gguf",
            "--model-dir",
            str(repo / "artifacts" / "models" / "other" / "models_compact_pruned"),
            "--out-dir",
            str(promoted / "models_gguf"),
        ],
    )
    with pytest.raises(SystemExit):
        cg.main()
    err = capsys.readouterr().err
    assert "promoted build 'promo-1'" in err

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "merge_lora",
            "--checkpoint",
            str(ckpt),
            "--out-dir",
            str(promoted / "models"),
            "--base-model",
            "k2-fsa/OmniVoice",
        ],
    )
    with pytest.raises(SystemExit):
        ml.main()
    err = capsys.readouterr().err
    assert "promoted build 'promo-1'" in err


def test_standalone_tools_allow_unpromoted_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    repo = _repo_with_promoted(tmp_path, monkeypatch)
    other = repo / "artifacts" / "models" / "new-build"
    (other / "models").mkdir(parents=True)
    monkeypatch.setattr(sys, "argv", ["build_compact_model", "--dst", str(other / "models_compact")])
    with pytest.raises(SystemExit):
        bc.main()  # proceeds past the guard and fails later in preflight (torch/src)
    captured = capsys.readouterr()
    assert "dst is not a protected write target" in captured.out
    assert "promoted" not in captured.err

    monkeypatch.setattr(
        sys,
        "argv",
        ["convert_mita_gguf", "--model-dir", str(other / "models"), "--out-dir", str(other / "models_gguf")],
    )
    with pytest.raises(SystemExit):
        cg.main()  # reaches the gguf import check in the project venv
    captured = capsys.readouterr()
    assert "promoted" not in captured.err


# ---------------------------------------------------------------- protected write targets
def test_standalone_tools_refuse_protected_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    repo = _repo_with_promoted(tmp_path, monkeypatch)
    existing = repo / "eval" / "out"
    _write(existing / "keep.txt", b"keep")
    inputs_target = repo / "artifacts" / "inputs" / "dataset"

    monkeypatch.setattr(
        sys, "argv", ["build_compact_model", "--dst", str(existing), "--force"]
    )
    with pytest.raises(SystemExit):
        bc.main()
    err = capsys.readouterr().err
    assert "protected project area" in err
    assert (existing / "keep.txt").read_bytes() == b"keep"
    assert not (repo / "eval" / "out.old").exists()
    assert not (repo / "eval" / "out.partial").exists()

    monkeypatch.setattr(
        sys, "argv", ["build_compact_model", "--dst", str(inputs_target), "--force"]
    )
    with pytest.raises(SystemExit):
        bc.main()
    assert "read-only artifact tree" in capsys.readouterr().err
    assert not inputs_target.exists()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prune_text_vocab",
            "--src",
            str(repo / "artifacts" / "models" / "other" / "models_compact"),
            "--dst",
            str(existing),
            "--force",
        ],
    )
    with pytest.raises(SystemExit):
        pv.main()
    assert "protected project area" in capsys.readouterr().err
    assert (existing / "keep.txt").read_bytes() == b"keep"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prune_text_vocab",
            "--src",
            str(repo / "artifacts" / "models" / "other" / "models_compact"),
            "--dst",
            str(inputs_target),
            "--force",
        ],
    )
    with pytest.raises(SystemExit):
        pv.main()
    assert "read-only artifact tree" in capsys.readouterr().err
    assert not inputs_target.exists()

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        ["merge_lora", "--checkpoint", str(ckpt), "--out-dir", str(existing)],
    )
    with pytest.raises(SystemExit):
        ml.main()
    assert "protected project area" in capsys.readouterr().err
    assert (existing / "keep.txt").read_bytes() == b"keep"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_mita_gguf",
            "--model-dir",
            str(repo / "artifacts" / "models" / "other" / "models_compact_pruned"),
            "--out-dir",
            str(inputs_target),
        ],
    )
    with pytest.raises(SystemExit):
        cg.main()
    assert "read-only artifact tree" in capsys.readouterr().err
    assert not inputs_target.exists()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_mita_gguf",
            "--model-dir",
            str(repo / "artifacts" / "models" / "other" / "models_compact_pruned"),
            "--out-dir",
            str(repo / "README.md"),
        ],
    )
    with pytest.raises(SystemExit):
        cg.main()
    assert "protected root file" in capsys.readouterr().err


# ---------------------------------------------------------------- finalize integrity / immutability
def test_finalize_refuses_promoted_build_even_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    repo = _repo_with_promoted(tmp_path, monkeypatch, build_id="promo-final")
    build_dir = _make_build(repo / "artifacts" / "models", "promo-final")
    _write_incomplete(build_dir)
    before = bm.manifest_path(build_dir).read_bytes()

    assert bm.main(["finalize", "--build-dir", str(build_dir)]) == 1
    err = capsys.readouterr().err
    assert "promoted build 'promo-final'" in err
    assert bm.manifest_path(build_dir).read_bytes() == before

    assert bm.main(["finalize", "--build-dir", str(build_dir), "--yes"]) == 1
    assert "promoted build 'promo-final'" in capsys.readouterr().err
    assert bm.manifest_path(build_dir).read_bytes() == before


def test_finalize_refuses_already_complete_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    build_dir = _make_build(tmp_path)
    _write_incomplete(build_dir)
    _finalize_yes(build_dir)
    before = bm.manifest_path(build_dir).read_bytes()

    assert bm.main(["finalize", "--build-dir", str(build_dir)]) == 1
    assert "already complete" in capsys.readouterr().err
    assert bm.main(["finalize", "--build-dir", str(build_dir), "--yes"]) == 1
    assert "already complete" in capsys.readouterr().err
    assert bm.manifest_path(build_dir).read_bytes() == before


def test_finalize_rejects_tampered_payload_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    build_dir = _make_build(tmp_path)
    _write_incomplete(build_dir)
    model = build_dir / "models" / "model.safetensors"
    data = model.read_bytes()
    model.write_bytes(data[:-1] + b"Z")
    _write(build_dir / "README.md", b"# changed card\n")
    _write(build_dir / "models" / "extra.bin", b"extra")
    (build_dir / "models_gguf" / bm.GGUF_FILES[0]).unlink()
    before = bm.manifest_path(build_dir).read_bytes()

    assert bm.main(["finalize", "--build-dir", str(build_dir)]) == 1
    err = capsys.readouterr().err
    assert "file hash changed since rebuild: models/model.safetensors" in err
    assert "file size changed since rebuild: README.md" in err
    assert "unexpected file outside build/ not recorded in incomplete manifest: models/extra.bin" in err
    assert f"incomplete manifest records missing file: models_gguf/{bm.GGUF_FILES[0]}" in err
    assert bm.manifest_path(build_dir).read_bytes() == before

    assert bm.main(["finalize", "--build-dir", str(build_dir), "--yes"]) == 1
    assert bm.manifest_path(build_dir).read_bytes() == before


def test_finalize_accepts_added_build_package_with_matching_payload(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    build_dir = _make_build(tmp_path, vulkan=False)
    _write_incomplete(build_dir)
    expected_incomplete = bm.load_manifest(build_dir)["files"]
    _write_package(build_dir / "build" / "windows-x64" / "vulkan", "Vulkan")

    rc = bm.main(["finalize", "--build-dir", str(build_dir)])
    assert rc == 0
    assert not (build_dir / "build.json").read_text(encoding="utf-8").count('"complete"')
    rc = bm.main(["finalize", "--build-dir", str(build_dir), "--yes"])
    assert rc == 0
    doc = bm.load_manifest(build_dir)
    assert doc["status"] == "complete"
    assert doc["provenance"] == _provenance()
    for rel, entry in expected_incomplete.items():
        assert doc["files"][rel] == entry
    assert "build/windows-x64/vulkan/SHA256SUMS.txt" in doc["files"]


def test_topology_requires_build_readme(tmp_path: Path) -> None:
    build_dir = _make_build(tmp_path)
    _write_incomplete(build_dir)
    (build_dir / "build" / "README.md").unlink()
    problems = bm.finalize_build(build_dir, write=False)["problems"]
    assert any("build/README.md" in p for p in problems), problems
    assert any("build/README.md" in p for p in bm.validate_build(build_dir)), "validate must fail too"
