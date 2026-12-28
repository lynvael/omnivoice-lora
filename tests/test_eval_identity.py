"""Offline tests for evaluation identity linkage (stdlib-only, synthetic tmp_path fixtures)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from mita.eval import identity as eid
from mita.model import build_manifest as bm

BUILD_ID = "20261226T000208Z-test"
OTHER_BUILD_ID = "20261227T000000Z-other"
SHA_A = "a" * 64
SHA_B = "b" * 64


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _provenance() -> dict[str, Any]:
    return {
        "status": "verified",
        "origin": bm.ORIGIN_REBUILD,
        "source": {"kind": "checkpoint", "id": "checkpoint-2800", "available": True, "sha256": SHA_A},
        "base": {"spec": "k2-fsa/OmniVoice"},
        "transformations": {"pipeline": []},
        "tool_revisions": {},
        "limitations": [],
    }


def _manifest_doc(
    build_dir: Path, files: dict[str, dict[str, Any]], *, status: str = bm.STATUS_COMPLETE, build_id: str | None = None
) -> dict[str, Any]:
    return {
        "schema_version": bm.SCHEMA_VERSION,
        "build_id": build_id if build_id is not None else build_dir.name,
        "status": status,
        "created_at": "2026-12-26T00:00:00+00:00",
        "inventoried_at": "2026-12-26T00:00:00+00:00" if status == bm.STATUS_COMPLETE else None,
        "provenance": _provenance(),
        "files": files,
    }


def _make_build(
    root: Path,
    build_id: str = BUILD_ID,
    *,
    status: str = bm.STATUS_COMPLETE,
    with_pruned: bool = True,
    with_gguf: bool = True,
) -> tuple[Path, dict[str, dict[str, Any]]]:
    build_dir = root / build_id
    files: dict[str, dict[str, Any]] = {}

    def add(rel: str, data: bytes) -> None:
        path = build_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        files[rel] = {"sha256": _sha(data), "bytes": len(data)}

    add("models/model.safetensors", b"FULL-MODEL-WEIGHTS:" + build_id.encode())
    if with_pruned:
        add("models_compact_pruned/model.safetensors", b"PRUNED-WEIGHTS:" + build_id.encode())
    if with_gguf:
        add(f"{bm.GGUF}/{bm.GGUF_BASE_F16}", b"GGUF-F16:" + build_id.encode())
        add(f"{bm.GGUF}/{bm.GGUF_BASE_Q8}", b"GGUF-Q8:" + build_id.encode())
        add(f"{bm.GGUF}/{bm.GGUF_TOKENIZER}", b"GGUF-TOK:" + build_id.encode())
    if status == bm.STATUS_INCOMPLETE:
        bm.write_incomplete_manifest(build_dir, provenance=_provenance(), files=files)
    else:
        doc = _manifest_doc(build_dir, files, status=status)
        assert bm.validate_manifest_doc(doc, build_dir, require_complete=False) == []
        bm.write_manifest_atomic(build_dir, doc)
    return build_dir, files


def _rewrite_manifest(build_dir: Path, doc: dict[str, Any]) -> None:
    assert bm.validate_manifest_doc(doc, build_dir, require_complete=False) == []
    bm.write_manifest_atomic(build_dir, doc)


def _read_manifest(build_dir: Path) -> dict[str, Any]:
    return json.loads((build_dir / bm.MANIFEST_FILENAME).read_text(encoding="utf-8"))


def _manifest_sha(build_dir: Path) -> str:
    return _sha((build_dir / bm.MANIFEST_FILENAME).read_bytes())


def _model_generation(build_dir: Path, layout: str = bm.MODELS) -> dict[str, Any]:
    weights = build_dir / layout / "model.safetensors"
    data = weights.read_bytes()
    return {
        "model": str((build_dir / layout).resolve()),
        "model_sha256": _sha(data),
        "model_bytes": len(data),
        "lora_adapter": None,
    }


def _gguf_generation(build_dir: Path, *, codec_build_dir: Path | None = None) -> dict[str, Any]:
    base = build_dir / bm.GGUF / bm.GGUF_BASE_Q8
    codec = (codec_build_dir or build_dir) / bm.GGUF / bm.GGUF_TOKENIZER
    base_data, codec_data = base.read_bytes(), codec.read_bytes()
    return {
        "model": {
            "base_gguf": str(base.resolve()),
            "base_sha256": _sha(base_data),
            "base_bytes": len(base_data),
            "codec_gguf": str(codec.resolve()),
            "codec_sha256": _sha(codec_data),
            "codec_bytes": len(codec_data),
        }
    }


def _external_model_generation(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    model_dir = tmp_path / "external_models" / "merged"
    model_dir.mkdir(parents=True)
    data = b"EXTERNAL-MERGED-WEIGHTS"
    (model_dir / "model.safetensors").write_bytes(data)
    gen = {
        "model": str(model_dir.resolve()),
        "model_sha256": _sha(data),
        "model_bytes": len(data),
        "lora_adapter": None,
    }
    return model_dir, gen


# ---- build resolution ----


@pytest.mark.parametrize("status", [bm.STATUS_COMPLETE, bm.STATUS_INCOMPLETE])
def test_resolve_build_identity_model_status_recorded(tmp_path: Path, status: str) -> None:
    root = tmp_path / "builds"
    build_dir, _ = _make_build(root, status=status)
    gen = _model_generation(build_dir)
    block = eid.resolve_evaluation_identity(gen, builds_root=root)
    assert block == {
        "schema_version": eid.SCHEMA_VERSION,
        "kind": eid.KIND_BUILD,
        "build_id": BUILD_ID,
        "build_manifest_sha256": _manifest_sha(build_dir),
        "build_status": status,
        "payload": {"model": f"{bm.MODELS}/model.safetensors"},
    }
    assert eid.validate_identity_against_generation(block, gen, builds_root=root) == []


def test_resolve_build_identity_pruned_layout(tmp_path: Path) -> None:
    root = tmp_path / "builds"
    build_dir, _ = _make_build(root)
    gen = _model_generation(build_dir, bm.PRUNED)
    block = eid.resolve_evaluation_identity(gen, builds_root=root)
    assert block is not None
    assert block["kind"] == eid.KIND_BUILD
    assert block["payload"] == {"model": f"{bm.PRUNED}/model.safetensors"}
    assert eid.validate_identity_against_generation(block, gen, builds_root=root) == []


def test_resolve_build_identity_gguf_same_build(tmp_path: Path) -> None:
    root = tmp_path / "builds"
    build_dir, _ = _make_build(root)
    gen = _gguf_generation(build_dir)
    block = eid.resolve_evaluation_identity(gen, builds_root=root)
    assert block is not None
    assert block["kind"] == eid.KIND_BUILD
    assert block["payload"] == {
        "base_gguf": f"{bm.GGUF}/{bm.GGUF_BASE_Q8}",
        "codec_gguf": f"{bm.GGUF}/{bm.GGUF_TOKENIZER}",
    }
    assert eid.validate_identity_against_generation(block, gen, builds_root=root) == []


def test_resolve_build_identity_gguf_mixed_build_rejected(tmp_path: Path) -> None:
    root = tmp_path / "builds"
    build_a, _ = _make_build(root, BUILD_ID)
    build_b, _ = _make_build(root, OTHER_BUILD_ID)
    gen = _gguf_generation(build_a, codec_build_dir=build_b)
    with pytest.raises(eid.IdentityError, match="different builds"):
        eid.resolve_evaluation_identity(gen, builds_root=root)


def test_resolve_build_identity_gguf_external_mix_rejected(tmp_path: Path) -> None:
    root = tmp_path / "builds"
    build_a, _ = _make_build(root)
    external = tmp_path / "external" / "tokenizer.gguf"
    external.parent.mkdir(parents=True)
    external.write_bytes(b"EXTERNAL-GGUF")
    gen = _gguf_generation(build_a)
    gen["model"]["codec_gguf"] = str(external.resolve())
    gen["model"]["codec_sha256"] = _sha(b"EXTERNAL-GGUF")
    gen["model"]["codec_bytes"] = len(b"EXTERNAL-GGUF")
    with pytest.raises(eid.IdentityError, match="mixes"):
        eid.resolve_evaluation_identity(gen, builds_root=root)


def test_resolve_build_identity_wrong_build_id_dir_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "builds"
    build_dir, files = _make_build(root)
    doc = _manifest_doc(build_dir, files, build_id=OTHER_BUILD_ID)
    bm.write_manifest_atomic(build_dir, doc)
    gen = _model_generation(build_dir)
    with pytest.raises(eid.IdentityError, match="invalid build manifest"):
        eid.resolve_evaluation_identity(gen, builds_root=root)


def test_resolve_build_identity_missing_and_malformed_manifest(tmp_path: Path) -> None:
    root = tmp_path / "builds"
    build_dir, _ = _make_build(root)
    gen = _model_generation(build_dir)
    manifest = build_dir / bm.MANIFEST_FILENAME

    manifest.unlink()
    with pytest.raises(eid.IdentityError, match="manifest missing"):
        eid.resolve_evaluation_identity(gen, builds_root=root)

    manifest.write_text("{not json", encoding="utf-8")
    with pytest.raises(eid.IdentityError, match="not valid JSON"):
        eid.resolve_evaluation_identity(gen, builds_root=root)

    bad = _manifest_doc(build_dir, {})
    bad["status"] = "bogus"
    manifest.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(eid.IdentityError, match="invalid build manifest"):
        eid.resolve_evaluation_identity(gen, builds_root=root)


def test_resolve_build_identity_missing_inventory_entry(tmp_path: Path) -> None:
    root = tmp_path / "builds"
    build_dir, files = _make_build(root)
    files.pop(f"{bm.MODELS}/model.safetensors")
    _rewrite_manifest(build_dir, _manifest_doc(build_dir, files))
    gen = _model_generation(build_dir)
    with pytest.raises(eid.IdentityError, match="not listed"):
        eid.resolve_evaluation_identity(gen, builds_root=root)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("model_sha256", SHA_B, "sha256 differs"),
        ("model_bytes", 999999, "bytes differ"),
    ],
)
def test_resolve_build_identity_hash_or_size_mismatch(tmp_path: Path, field: str, value: Any, match: str) -> None:
    root = tmp_path / "builds"
    build_dir, _ = _make_build(root)
    gen = _model_generation(build_dir)
    gen[field] = value
    with pytest.raises(eid.IdentityError, match=match):
        eid.resolve_evaluation_identity(gen, builds_root=root)


def test_resolve_build_identity_build_path_without_fingerprint_rejected(tmp_path: Path) -> None:
    root = tmp_path / "builds"
    build_dir, _ = _make_build(root)
    gen = _model_generation(build_dir)
    gen.pop("model_sha256")
    with pytest.raises(eid.IdentityError, match="model_sha256/model_bytes are missing"):
        eid.resolve_evaluation_identity(gen, builds_root=root)


def test_resolve_build_identity_rejects_path_escape(tmp_path: Path) -> None:
    root = tmp_path / "builds"
    build_dir, _ = _make_build(root)
    gen = _model_generation(build_dir)
    gen["model"] = str(build_dir / bm.MODELS / ".." / ".." / "outside")
    with pytest.raises(eid.IdentityError, match="escapes"):
        eid.resolve_evaluation_identity(gen, builds_root=root)

    weights = build_dir / bm.MODELS / "model.safetensors"
    data = weights.read_bytes()
    escaped_path = str(weights.parent / ".." / ".." / "outside.safetensors")
    fact = {"model": {"path": escaped_path, "sha256": _sha(data), "bytes": len(data)}}
    with pytest.raises(eid.IdentityError, match="escapes"):
        eid.resolve_build_identity(fact, builds_root=root)


def test_resolve_build_identity_manifest_inventory_case_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "builds"
    build_dir, files = _make_build(root)
    entry = files.pop(f"{bm.MODELS}/model.safetensors")
    files[f"{bm.MODELS}/Model.safetensors"] = entry
    _rewrite_manifest(build_dir, _manifest_doc(build_dir, files))
    gen = _model_generation(build_dir)
    with pytest.raises(eid.IdentityError, match="not listed"):
        eid.resolve_evaluation_identity(gen, builds_root=root)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows case-insensitive path trap")
def test_resolve_build_identity_rejects_windows_casing_trap(tmp_path: Path) -> None:
    root = tmp_path / "builds"
    build_dir, _ = _make_build(root)
    models = build_dir / bm.MODELS
    (models / "model.safetensors").rename(models / "Model.safetensors")
    gen = _model_generation(build_dir)
    with pytest.raises(eid.IdentityError, match="build model payload"):
        eid.resolve_evaluation_identity(gen, builds_root=root)


def test_resolve_build_identity_manifest_sha_uses_raw_bytes(tmp_path: Path) -> None:
    root = tmp_path / "builds"
    build_dir, _ = _make_build(root)
    manifest = build_dir / bm.MANIFEST_FILENAME
    doc = _read_manifest(build_dir)
    raw = json.dumps(doc, separators=(",", ":"), sort_keys=True).encode("utf-8")
    manifest.write_bytes(raw)
    assert bm.validate_manifest_doc(doc, build_dir, require_complete=False) == []
    gen = _model_generation(build_dir)
    block = eid.resolve_evaluation_identity(gen, builds_root=root)
    assert block is not None
    assert block["build_manifest_sha256"] == _sha(raw)


# ---- checkpoint / standalone / implicit upstream ----


def test_resolve_checkpoint_identity_from_generation(tmp_path: Path) -> None:
    adapter = tmp_path / "checkpoint-2800"
    adapter.mkdir()
    base = tmp_path / "base_model"
    base.mkdir()
    gen = {
        "model": str(base.resolve()),
        "lora_adapter": str(adapter),
        "adapter_sha256": SHA_A,
        "adapter_bytes": 1234,
        "adapter_path_resolved": str(adapter.resolve()),
        "base_model": str(base.resolve()),
        "base_model_sha256": SHA_B,
        "base_model_bytes": 5678,
    }
    block = eid.resolve_evaluation_identity(gen, builds_root=tmp_path / "builds")
    assert block == {
        "schema_version": eid.SCHEMA_VERSION,
        "kind": eid.KIND_CHECKPOINT,
        "adapter": {"path_resolved": str(adapter.resolve()), "sha256": SHA_A, "bytes": 1234},
        "base_model": {"model": str(base.resolve()), "sha256": SHA_B, "bytes": 5678},
    }
    assert "build_id" not in block
    assert eid.validate_identity_block(block) == []
    assert eid.validate_identity_against_generation(block, gen) == []


def test_resolve_checkpoint_identity_implicit_base_and_missing_hash(tmp_path: Path) -> None:
    gen = {
        "model": "k2-fsa/OmniVoice",
        "lora_adapter": "some-adapter",
        "adapter_sha256": SHA_A,
        "adapter_bytes": 10,
        "adapter_path_resolved": str((tmp_path / "some-adapter").resolve()),
    }
    block = eid.resolve_evaluation_identity(gen, builds_root=tmp_path / "builds")
    assert block is not None
    assert block["kind"] == eid.KIND_CHECKPOINT
    assert "base_model" not in block
    assert "build_id" not in block
    assert eid.validate_identity_against_generation(block, gen) == []

    legacy = {**gen}
    legacy.pop("adapter_sha256")
    assert eid.resolve_evaluation_identity(legacy, builds_root=tmp_path / "builds") is None


def test_resolve_checkpoint_identity_base_without_hash(tmp_path: Path) -> None:
    base = tmp_path / "base"
    base.mkdir()
    gen = {
        "model": str(base.resolve()),
        "lora_adapter": "adapter",
        "adapter_sha256": SHA_A,
        "adapter_bytes": 10,
        "adapter_path_resolved": str((tmp_path / "adapter").resolve()),
        "base_model": str(base.resolve()),
    }
    block = eid.resolve_evaluation_identity(gen, builds_root=tmp_path / "builds")
    assert block is not None
    assert block["base_model"] == {"model": str(base.resolve())}
    assert eid.validate_identity_against_generation(block, gen) == []


def test_resolve_external_model_standalone_and_none(tmp_path: Path) -> None:
    root = tmp_path / "builds"
    model_dir, gen = _external_model_generation(tmp_path)
    block = eid.resolve_evaluation_identity(gen, builds_root=root)
    assert block == {
        "schema_version": eid.SCHEMA_VERSION,
        "kind": eid.KIND_STANDALONE,
        "payload": {
            "model": {
                "path": str(model_dir.resolve()),
                "sha256": gen["model_sha256"],
                "bytes": gen["model_bytes"],
            }
        },
    }
    assert "build_id" not in block
    assert eid.validate_identity_block(block) == []
    assert eid.validate_identity_against_generation(block, gen) == []

    weights = model_dir / "model.safetensors"
    assert (
        eid.resolve_build_identity(
            {"model": {"path": str(weights), "sha256": gen["model_sha256"], "bytes": gen["model_bytes"]}},
            builds_root=root,
        )
        is None
    )

    no_hash = {**gen}
    no_hash.pop("model_sha256")
    assert eid.resolve_evaluation_identity(no_hash, builds_root=root) is None


def test_resolve_implicit_upstream_and_adopted_return_none(tmp_path: Path) -> None:
    root = tmp_path / "builds"
    assert (
        eid.resolve_evaluation_identity({"model": "k2-fsa/OmniVoice", "lora_adapter": None}, builds_root=root)
        is None
    )
    assert (
        eid.resolve_evaluation_identity({"renderer": {"kind": "adopted"}, "per_phrase": []}, builds_root=root)
        is None
    )
    adopted_gguf = {
        "renderer": {
            "kind": "PyTorch reference audio, adopted",
            "source_model": str(root / BUILD_ID / bm.MODELS),
            "source_model_sha256": SHA_A,
        },
        "per_phrase": [],
    }
    assert eid.resolve_evaluation_identity(adopted_gguf, builds_root=root) is None


def test_resolve_external_gguf_standalone_and_missing_hash(tmp_path: Path) -> None:
    root = tmp_path / "builds"
    base = tmp_path / "gguf" / "base.gguf"
    codec = tmp_path / "gguf" / "tokenizer.gguf"
    base.parent.mkdir(parents=True)
    base.write_bytes(b"BASE-GGUF")
    codec.write_bytes(b"CODEC-GGUF")
    gen = {
        "model": {
            "base_gguf": str(base.resolve()),
            "base_sha256": _sha(b"BASE-GGUF"),
            "base_bytes": len(b"BASE-GGUF"),
            "codec_gguf": str(codec.resolve()),
            "codec_sha256": _sha(b"CODEC-GGUF"),
            "codec_bytes": len(b"CODEC-GGUF"),
        }
    }
    block = eid.resolve_evaluation_identity(gen, builds_root=root)
    assert block is not None
    assert block["kind"] == eid.KIND_STANDALONE
    assert block["payload"] == {
        "base_gguf": {"path": str(base.resolve()), "sha256": _sha(b"BASE-GGUF"), "bytes": len(b"BASE-GGUF")},
        "codec_gguf": {"path": str(codec.resolve()), "sha256": _sha(b"CODEC-GGUF"), "bytes": len(b"CODEC-GGUF")},
    }
    assert eid.validate_identity_against_generation(block, gen) == []

    no_hash = {"model": {**gen["model"]}}
    no_hash["model"].pop("codec_sha256")
    assert eid.resolve_evaluation_identity(no_hash, builds_root=root) is None


# ---- validation ----


def test_validate_identity_block_schema_problems() -> None:
    assert eid.validate_identity_block("not a dict")
    checkpoint_with_build_id = {
        "schema_version": 1,
        "kind": "checkpoint",
        "build_id": BUILD_ID,
        "adapter": {"sha256": SHA_A},
    }
    problems = eid.validate_identity_block(checkpoint_with_build_id)
    assert any("build_id" in p for p in problems)
    bad_build = {
        "schema_version": 1,
        "kind": "build",
        "build_id": BUILD_ID,
        "build_manifest_sha256": "short",
        "build_status": "complete",
        "payload": {"model": "../escape.safetensors"},
    }
    problems = eid.validate_identity_block(bad_build)
    assert any("build_manifest_sha256" in p for p in problems)
    assert any("payload.model" in p for p in problems)
    bad_standalone = {
        "schema_version": 1,
        "kind": "standalone",
        "payload": {"model": {"path": "/x", "bytes": 1}},
    }
    assert any("sha256" in p for p in eid.validate_identity_block(bad_standalone))


def test_validate_identity_against_generation_contradictions(tmp_path: Path) -> None:
    root = tmp_path / "builds"
    build_dir, _ = _make_build(root)
    gen = _model_generation(build_dir)
    block = eid.resolve_evaluation_identity(gen, builds_root=root)
    assert block is not None
    assert eid.validate_identity_against_generation(None, gen, builds_root=root) == []

    wrong_payload = {**block, "payload": {"model": f"{bm.PRUNED}/model.safetensors"}}
    problems = eid.validate_identity_against_generation(wrong_payload, gen, builds_root=root)
    assert any("payload.model" in p for p in problems)

    wrong_build_id = {**block, "build_id": OTHER_BUILD_ID}
    problems = eid.validate_identity_against_generation(wrong_build_id, gen, builds_root=root)
    assert any("build_id" in p for p in problems)

    no_gen_hash = {**gen}
    no_gen_hash.pop("model_sha256")
    assert any(
        "model_sha256" in p for p in eid.validate_identity_against_generation(block, no_gen_hash, builds_root=root)
    )

    external_gen = _model_generation(build_dir) | {"model": str(tmp_path / "outside" / bm.MODELS)}
    assert any(
        "not under builds root" in p
        for p in eid.validate_identity_against_generation(block, external_gen, builds_root=root)
    )

    checkpoint_gen = {
        "model": "k2-fsa/OmniVoice",
        "lora_adapter": "adapter",
        "adapter_sha256": SHA_A,
        "adapter_bytes": 10,
        "adapter_path_resolved": str((tmp_path / "adapter").resolve()),
    }
    checkpoint = eid.resolve_checkpoint_identity(checkpoint_gen)
    assert checkpoint is not None
    bad_cp = json.loads(json.dumps(checkpoint))
    bad_cp["adapter"]["sha256"] = SHA_B
    problems = eid.validate_identity_against_generation(bad_cp, checkpoint_gen)
    assert any("adapter.sha256" in p for p in problems)

    standalone_gen = {
        "model": str((tmp_path / "ext").resolve()),
        "model_sha256": SHA_A,
        "model_bytes": 5,
        "lora_adapter": None,
    }
    standalone = eid.resolve_evaluation_identity(standalone_gen, builds_root=root)
    assert standalone is not None
    bad_sa = json.loads(json.dumps(standalone))
    bad_sa["payload"]["model"]["sha256"] = SHA_B
    problems = eid.validate_identity_against_generation(bad_sa, standalone_gen)
    assert any("payload.model.sha256" in p for p in problems)


# ---- compare consistency helper ----


def _build_identity_fixture(tmp_path: Path) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    root = tmp_path / "builds"
    build_dir, _ = _make_build(root)
    gen = _model_generation(build_dir)
    block = eid.resolve_evaluation_identity(gen, builds_root=root)
    assert block is not None
    return root, gen, block


def test_check_identity_consistency_same_identity_ok(tmp_path: Path) -> None:
    root, gen, block = _build_identity_fixture(tmp_path)
    result = eid.check_identity_consistency(
        [
            {"identity": block, "generation": gen, "variant": "v", "seed": 1, "dir": "a"},
            {"identity": json.loads(json.dumps(block)), "generation": gen, "variant": "v", "seed": 2, "dir": "b"},
        ],
        builds_root=root,
    )
    assert result["status"] == "ok"
    assert result["available"] is True
    assert result["complete"] is True
    assert result["consistent"] is True
    assert result["weights_consistent"] is True
    assert result["conflicts"] == []
    assert result["linkage_drift"] == []
    assert result["missing"] == []
    assert result["n_runs"] == 2


def test_check_identity_consistency_manifest_only_drift(tmp_path: Path) -> None:
    root, gen, block = _build_identity_fixture(tmp_path)
    other_manifest = {**block, "build_manifest_sha256": SHA_B, "build_status": bm.STATUS_INCOMPLETE}
    result = eid.check_identity_consistency(
        [
            {"identity": block, "generation": gen},
            {"identity": other_manifest, "generation": gen},
        ],
        builds_root=root,
    )
    assert result["status"] == "drift"
    assert result["conflicts"] == []
    assert result["weights_consistent"] is True
    assert result["consistent"] is False
    assert len(result["linkage_drift"]) == 1
    assert result["linkage_drift"][0]["code"] == "build_manifest_changed"
    assert "build_status differs" in result["linkage_drift"][0]["detail"]


def test_check_identity_consistency_conflicts(tmp_path: Path) -> None:
    root, gen, block = _build_identity_fixture(tmp_path)
    other_build = {**block, "build_id": OTHER_BUILD_ID}
    result = eid.check_identity_consistency([{"identity": block}, {"identity": other_build}])
    assert result["status"] == "conflict"
    assert result["weights_consistent"] is False
    assert any(item["code"] == "build_id_conflict" for item in result["conflicts"])

    other_weight_gen = {**gen, "model_sha256": SHA_B}
    result = eid.check_identity_consistency(
        [{"identity": block, "generation": gen}, {"identity": block, "generation": other_weight_gen}],
        builds_root=root,
    )
    assert result["status"] == "conflict"
    assert any(item["code"] == "payload_weight_conflict" for item in result["conflicts"])

    other_payload = {**block, "payload": {"model": f"{bm.PRUNED}/model.safetensors"}}
    result = eid.check_identity_consistency([{"identity": block}, {"identity": other_payload}])
    assert result["status"] == "conflict"
    assert any(item["code"] == "payload_path_conflict" for item in result["conflicts"])

    checkpoint_a = {
        "schema_version": 1,
        "kind": "checkpoint",
        "adapter": {"sha256": SHA_A, "bytes": 1},
        "base_model": {"model": "k2-fsa/OmniVoice"},
    }
    checkpoint_b = {
        "schema_version": 1,
        "kind": "checkpoint",
        "adapter": {"sha256": SHA_B, "bytes": 1},
        "base_model": {"model": "k2-fsa/OmniVoice"},
    }
    result = eid.check_identity_consistency([{"identity": checkpoint_a}, {"identity": checkpoint_b}])
    assert result["status"] == "conflict"
    assert any(item["code"] == "adapter_sha256_conflict" for item in result["conflicts"])

    standalone_a = {
        "schema_version": 1,
        "kind": "standalone",
        "payload": {"model": {"path": "/ext/model", "sha256": SHA_A, "bytes": 1}},
    }
    standalone_b = {
        "schema_version": 1,
        "kind": "standalone",
        "payload": {"model": {"path": "/ext/model", "sha256": SHA_B, "bytes": 1}},
    }
    result = eid.check_identity_consistency([{"identity": standalone_a}, {"identity": standalone_b}])
    assert result["status"] == "conflict"
    assert any(item["code"] == "payload_weight_conflict" for item in result["conflicts"])

    result = eid.check_identity_consistency([{"identity": block}, {"identity": standalone_a}])
    assert result["status"] == "conflict"
    assert any(item["code"] == "identity_kind_conflict" for item in result["conflicts"])


def test_check_identity_consistency_generation_contradiction(tmp_path: Path) -> None:
    gen = {
        "model": "k2-fsa/OmniVoice",
        "lora_adapter": "adapter",
        "adapter_sha256": SHA_A,
        "adapter_bytes": 10,
        "adapter_path_resolved": str((tmp_path / "adapter").resolve()),
    }
    block = eid.resolve_checkpoint_identity(gen)
    assert block is not None
    bad_gen = {**gen, "adapter_sha256": SHA_B}
    result = eid.check_identity_consistency([{"identity": block, "generation": bad_gen}])
    assert result["status"] == "conflict"
    assert result["conflicts"][0]["code"] == "identity_generation_contradiction"


def test_check_identity_consistency_missing_is_unavailable_or_partial(tmp_path: Path) -> None:
    root, gen, block = _build_identity_fixture(tmp_path)
    result = eid.check_identity_consistency(
        [
            {"identity": None, "variant": "v", "seed": 1, "dir": "a"},
            {"identity": None, "variant": "v", "seed": 2, "dir": "b"},
        ]
    )
    assert result["status"] == "unavailable"
    assert result["available"] is False
    assert result["complete"] is False
    assert result["consistent"] is True
    assert result["conflicts"] == []
    assert len(result["missing"]) == 2
    assert result["missing"][0] == {"index": 0, "variant": "v", "seed": 1, "dir": "a"}

    result = eid.check_identity_consistency(
        [
            {"identity": block, "generation": gen, "seed": 1},
            {"identity": None, "seed": 2},
        ],
        builds_root=root,
    )
    assert result["status"] == "partial"
    assert result["available"] is True
    assert result["complete"] is False
    assert result["consistent"] is True
    assert result["conflicts"] == []
    assert result["linkage_drift"] == []
    assert result["missing"] == [{"index": 1, "seed": 2}]


def test_resolve_identity_allow_missing_fingerprints_omits_only_unverifiable(tmp_path: Path) -> None:
    root = tmp_path / "builds"
    build_dir, _ = _make_build(root)
    gen = _model_generation(build_dir)
    gen.pop("model_sha256")
    with pytest.raises(eid.IdentityError):
        eid.resolve_evaluation_identity(gen, builds_root=root)
    assert eid.resolve_evaluation_identity(gen, builds_root=root, allow_missing_fingerprints=True) is None

    gguf = _gguf_generation(build_dir)
    gguf["model"].pop("codec_sha256")
    with pytest.raises(eid.IdentityError):
        eid.resolve_evaluation_identity(gguf, builds_root=root)
    assert eid.resolve_evaluation_identity(gguf, builds_root=root, allow_missing_fingerprints=True) is None

    complete_gguf = _gguf_generation(build_dir)
    bad_manifest = build_dir / bm.MANIFEST_FILENAME
    bad_manifest.unlink()
    with pytest.raises(eid.IdentityError, match="manifest missing"):
        eid.resolve_evaluation_identity(
            complete_gguf, builds_root=root, allow_missing_fingerprints=True
        )
