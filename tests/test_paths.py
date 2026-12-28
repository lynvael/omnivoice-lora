"""Tests for mita.paths: artifacts layout, release resolver, stdlib-only, no import side effects."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mita import paths

REPO_ROOT = Path(__file__).resolve().parents[1]
PATHS_SOURCE = REPO_ROOT / "mita" / "paths.py"

LAYOUT_ROOTS = {
    "repo_root": Path("."),
    "artifacts_root": Path("artifacts"),
    "inputs_root": Path("artifacts") / "inputs",
    "derived_root": Path("artifacts") / "derived",
    "runs_root": Path("artifacts") / "runs",
    "builds_root": Path("artifacts") / "models",
    "releases_root": Path("artifacts") / "releases",
    "cache_root": Path("artifacts") / "cache",
    "scratch_root": Path("artifacts") / "scratch",
    "logs_root": Path("artifacts") / "logs",
    "eval_root": Path("eval"),
    "eval_outputs_root": Path("artifacts") / "runs" / "eval",
    "vendor_root": Path("vendor"),
    "configs_root": Path("configs"),
    "venv_root": Path(".venv"),
}
LEGACY_ROOTS = (
    "data_root",
    "models_root",
    "compact_models_root",
    "pruned_models_root",
    "gguf_models_root",
    "build_root",
    "tmp_root",
)
BUILD_ID = "20261226T000208Z-r16-s2400"
RELEASE_DOC = {"schema_version": 1, "release_id": "r16-2400", "build_id": BUILD_ID}


def _write_release(repo: Path, doc: object) -> Path:
    pointer = repo / "artifacts" / "releases" / "current.json"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    text = doc if isinstance(doc, str) else json.dumps(doc)
    pointer.write_text(text, encoding="utf-8")
    return pointer


def test_repo_root_is_repository_root() -> None:
    assert paths.REPO_ROOT == REPO_ROOT
    assert paths.repo_root() == REPO_ROOT
    assert paths.repo_root() == paths.REPO_ROOT
    assert (paths.repo_root() / "mita" / "paths.py") == PATHS_SOURCE


def test_accessors_match_artifacts_layout() -> None:
    for name, relative in LAYOUT_ROOTS.items():
        accessor = getattr(paths, name)
        result = accessor()
        assert result == REPO_ROOT / relative, name
        assert isinstance(result, Path), name
        assert accessor() == result, name


def test_legacy_accessor_names_are_gone() -> None:
    for name in LEGACY_ROOTS:
        assert not hasattr(paths, name), name


def test_module_imports_are_stdlib_only() -> None:
    tree = ast.parse(PATHS_SOURCE.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert node.module is not None
            imported.add(node.module.split(".", 1)[0])
    assert imported <= set(sys.stdlib_module_names)
    assert imported == {"__future__", "json", "pathlib", "re"}


def test_import_and_accessors_have_no_filesystem_side_effects(tmp_path: Path) -> None:
    root_entries_before = sorted(entry.name for entry in REPO_ROOT.iterdir())
    script = (
        "from pathlib import Path\n"
        "from mita import paths\n"
        "assert paths.repo_root() == paths.REPO_ROOT\n"
        "for name in (\n"
        "    'artifacts_root', 'inputs_root', 'derived_root', 'runs_root', 'builds_root',\n"
        "    'releases_root', 'cache_root', 'scratch_root', 'logs_root', 'eval_root',\n"
        "    'eval_outputs_root', 'vendor_root', 'configs_root', 'venv_root',\n"
        "):\n"
        "    assert isinstance(getattr(paths, name)(), Path)\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert list(tmp_path.iterdir()) == []
    assert sorted(entry.name for entry in REPO_ROOT.iterdir()) == root_entries_before


def test_validate_build_id_accepts_safe_slug() -> None:
    assert paths.validate_build_id(BUILD_ID) == BUILD_ID
    assert paths.validate_build_id("a.b_c-1") == "a.b_c-1"


@pytest.mark.parametrize(
    "bad",
    ["", ".", "..", "../escape", "a/b", "a\\b", "C:/evil", "/abs", "-dash", "bad id", "trail.", "con"],
)
def test_validate_build_id_rejects_unsafe_values(bad: object) -> None:
    with pytest.raises(ValueError):
        paths.validate_build_id(bad)
    with pytest.raises(ValueError):
        paths.validate_build_id(None)


def test_current_release_resolves_build_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    pointer = _write_release(tmp_path, RELEASE_DOC)
    build_root = tmp_path / "artifacts" / "models" / BUILD_ID
    assert paths.current_release_path() == pointer
    assert paths.current_build_id() == BUILD_ID
    assert paths.current_build_root() == build_root
    assert paths.current_full_model_dir() == build_root / "models"
    assert paths.current_pruned_model_dir() == build_root / "models_compact_pruned"
    assert paths.current_gguf_dir() == build_root / "models_gguf"
    assert paths.current_package_dir() == build_root / "build"


def test_current_release_missing_pointer_names_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    pointer = tmp_path / "artifacts" / "releases" / "current.json"
    with pytest.raises(paths.ReleasePointerError) as exc:
        paths.current_build_id()
    message = str(exc.value)
    assert "missing" in message and str(pointer) in message


def test_current_release_invalid_json_names_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    pointer = _write_release(tmp_path, "{not json")
    with pytest.raises(paths.ReleasePointerError) as exc:
        paths.current_build_root()
    message = str(exc.value)
    assert "invalid" in message and str(pointer) in message


@pytest.mark.parametrize(
    "doc",
    [
        [],
        {"schema_version": 2, "release_id": "r", "build_id": BUILD_ID},
        {"schema_version": 1, "release_id": "r"},
        {"schema_version": 1, "release_id": "r", "build_id": "../escape"},
        {"schema_version": 1, "release_id": "r", "build_id": "a/b"},
        {"schema_version": 1, "release_id": "r", "build_id": 123},
    ],
)
def test_current_release_rejects_invalid_pointer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, doc: object) -> None:
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    pointer = _write_release(tmp_path, doc)
    with pytest.raises(paths.ReleasePointerError) as exc:
        paths.current_build_id()
    message = str(exc.value)
    assert "invalid" in message and str(pointer) in message


LEGACY_MAPPINGS = (
    ("raw/finetune/audio/x.ogg", "inputs/raw/finetune/audio/x.ogg"),
    ("dataset/audio/x.wav", "inputs/dataset/audio/x.wav"),
    ("expressive/refs/x.wav", "inputs/expressive/refs/x.wav"),
    ("distil/audio/x.wav", "inputs/distil/audio/x.wav"),
    ("eval/x.ogg", "inputs/eval/x.ogg"),
    ("omni/audio/x.wav", "derived/omni/audio/x.wav"),
    ("omni_v2/audio/x.wav", "derived/omni_v2/audio/x.wav"),
    ("piper/audio/x.wav", "derived/piper/audio/x.wav"),
)


@pytest.mark.parametrize(("legacy_rel", "target_rel"), LEGACY_MAPPINGS)
def test_legacy_artifact_path_maps_data_subtrees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy_rel: str, target_rel: str
) -> None:
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    expected = tmp_path / "artifacts" / target_rel
    assert paths.legacy_artifact_path(f"data/{legacy_rel}") == expected
    assert paths.legacy_artifact_path(f"data\\{legacy_rel.replace('/', '\\')}") == expected
    assert paths.legacy_artifact_path(tmp_path / "data" / legacy_rel) == expected
    assert paths.legacy_artifact_path((tmp_path / "data" / legacy_rel).as_posix()) == expected


def test_legacy_artifact_path_relative_independent_of_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    elsewhere = tmp_path / "elsewhere"
    repo.mkdir()
    elsewhere.mkdir()
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    monkeypatch.chdir(elsewhere)
    expected = repo / "artifacts" / "inputs" / "raw" / "a.ogg"
    assert paths.legacy_artifact_path("data/raw/a.ogg") == expected
    assert paths.legacy_artifact_path("data\\raw\\a.ogg") == expected


@pytest.mark.parametrize(
    "value",
    [
        "data/unknown/a.ogg",
        "artifacts/inputs/raw/a.ogg",
        "eval/sim_refs.json",
        "configs/audit_derive_policy.toml",
        "/tmp/a.ogg",
    ],
)
def test_legacy_artifact_path_ignores_non_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    assert paths.legacy_artifact_path(value) is None


@pytest.mark.parametrize(
    "value",
    [
        "data/raw/../../../outside.ogg",
        "data/raw/../raw/../../../outside.ogg",
        "../data/raw/a.ogg",
    ],
)
def test_legacy_artifact_path_rejects_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    assert paths.legacy_artifact_path(value) is None
    assert paths.legacy_artifact_path(tmp_path / "data" / "raw" / "outside.ogg") is None


def test_resolve_artifact_file_returns_existing_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path / "repo")
    original = tmp_path / "ref.wav"
    original.write_bytes(b"audio")
    assert paths.resolve_artifact_file(original) == original
    assert paths.resolve_artifact_file(str(original)) == original


def test_resolve_artifact_file_maps_legacy_file_to_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    mapped = repo / "artifacts" / "inputs" / "raw" / "a.ogg"
    mapped.parent.mkdir(parents=True)
    mapped.write_bytes(b"audio")
    legacy_abs = (repo / "data" / "raw" / "a.ogg").as_posix()
    assert paths.resolve_artifact_file(legacy_abs) == mapped
    monkeypatch.chdir(tmp_path)
    assert paths.resolve_artifact_file("data/raw/a.ogg") == mapped
    assert paths.resolve_artifact_file("data\\raw\\a.ogg") == mapped


@pytest.mark.parametrize(
    "rel",
    [
        ".env",
        ".env.local",
        ".envrc",
        ".ENV",
        "credentials.json",
        "My_Credentials.txt",
        "id_rsa",
        "id_rsa.pub",
        "id_ed25519",
        "foo.pem",
        "FOO.PEM",
        "deploy/server.key",
        "key.p12",
        "bundle.pfx",
        "token.secret",
        "artifacts/runs/eval/.env",
        "artifacts/scratch/.env/nested",
        "nested/credentials/out.json",
    ],
)
def test_protected_write_reason_refuses_secret_paths_inside_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rel: str
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    reason = paths.protected_write_reason(repo / rel)
    assert reason is not None
    assert "secret-protected" in reason


def test_protected_write_reason_allows_normal_and_external_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    for rel in (
        "artifacts/runs/eval/results/out.json",
        "artifacts/scratch/tmp/out.bin",
        "artifacts/logs/run.log",
        "artifacts/models/unpromoted-build/models",
    ):
        assert paths.protected_write_reason(repo / rel) is None, rel
    external = tmp_path / "external"
    for rel in ("out.json", ".env", "foo.pem", "credentials.json"):
        assert paths.protected_write_reason(external / rel) is None, rel


def test_resolve_artifact_file_missing_returns_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    missing_legacy = repo / "data" / "raw" / "missing.ogg"
    assert paths.resolve_artifact_file(missing_legacy) == missing_legacy
    assert paths.resolve_artifact_file("data/raw/missing.ogg") == Path("data/raw/missing.ogg")
