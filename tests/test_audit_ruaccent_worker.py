"""Tests for the offline RUAccent audit worker.

Most tests use a tiny fake ``ruaccent`` package (stdlib only) so they run in
the project venv. Two integration tests use the isolated
``vendor/ruaccent/.venv`` and real resources when they are present.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from mita.audit.workers import ruaccent as worker

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_REVISION = "b78ae5ea1e62beaf138bed1865cd8c3b0b5ca855"
VENDOR_PYTHON = REPO_ROOT / "vendor" / "ruaccent" / ".venv" / "Scripts" / "python.exe"
REAL_RESOURCES = REPO_ROOT / "vendor" / "ruaccent" / "resources" / EXPECTED_REVISION
HAS_VENDOR_ENV = VENDOR_PYTHON.is_file() and (REAL_RESOURCES / "manifest.json").is_file()

EXPECTED_SMOKE = {
    "smoke-01": "Стар+инный з+амок",
    "smoke-02": "Закр+ытый з+амок",
    "smoke-03": "Я пл+ачу от сч+астья",
    "smoke-04": "Я плач+у за пок+упки",
    "smoke-05": "Прив+ет, дорог+ой",
    "smoke-06": "Звон+ит телеф+он",
}

STUB_RUACCENT_SOURCE = '''\
"""Stub ruaccent package used by worker tests."""
import os
from pathlib import Path

for _name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "PYTHONDONTWRITEBYTECODE"):
    if os.environ.get(_name) != "1":
        raise AssertionError(f"worker did not set {_name}=1 before importing ruaccent")

_marker = os.environ.get("FAKE_STUB_IMPORT_MARKER")
if _marker:
    Path(_marker).write_text("imported", encoding="utf-8")


class _UnpatchedHfFileSystem:
    def __init__(self, *args, **kwargs):
        raise AssertionError("ruaccent.ruaccent.HfFileSystem was not patched")


def _unpatched_hf_hub_download(*args, **kwargs):
    raise AssertionError("ruaccent.ruaccent.hf_hub_download was not patched")


HfFileSystem = _UnpatchedHfFileSystem
hf_hub_download = _unpatched_hf_hub_download


class RUAccent:
    def __init__(self):
        self.fs = HfFileSystem()
        self.loaded = False

    def load(self, **kwargs):
        expected = {
            "omograph_model_size": os.environ.get("FAKE_EXPECT_MODEL", "turbo3.1"),
            "use_dictionary": True,
            "device": os.environ.get("FAKE_EXPECT_DEVICE", "CPU"),
            "workdir": os.environ.get("FAKE_EXPECT_WORKDIR"),
            "tiny_mode": False,
        }
        if kwargs != expected:
            raise AssertionError(f"unexpected load kwargs: {kwargs!r} != {expected!r}")
        try:
            self.fs.ls("ruaccent/accentuator")
        except Exception as exc:
            if type(exc).__name__ != "OfflineResourceError":
                raise AssertionError(f"unexpected fs error: {type(exc).__name__}") from exc
        else:
            raise AssertionError("HfFileSystem.ls did not fail closed")
        try:
            hf_hub_download(repo_id="ruaccent/accentuator", filename="x")
        except Exception as exc:
            if type(exc).__name__ != "OfflineResourceError":
                raise AssertionError(f"unexpected download error: {type(exc).__name__}") from exc
        else:
            raise AssertionError("hf_hub_download did not fail closed")
        if os.environ.get("FAKE_LOAD_OFFLINE_FAIL") == "1":
            import sys

            error_cls = getattr(sys.modules.get("__main__"), "OfflineResourceError", RuntimeError)
            raise error_cls("simulated offline resource failure")
        self.loaded = True

    def process_all(self, text):
        if text == "BOOM":
            raise RuntimeError("simulated processing failure")
        return "stub:" + text
'''

NETBLOCK_SITE_SOURCE = """\
import os
import pathlib
import socket

_marker = os.environ.get("NETBLOCK_MARKER")


def _blocked(*args, **kwargs):
    if _marker:
        pathlib.Path(_marker).write_text("network-attempted", encoding="utf-8")
    raise OSError("network access blocked by test")


socket.socket.connect = _blocked
socket.socket.connect_ex = _blocked
socket.create_connection = _blocked
socket.getaddrinfo = _blocked
"""


@dataclass
class StubEnv:
    base: Path
    resources: Path
    site_dir: Path
    model_size: str = "turbo3.1"


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _write_fake_sqlite(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path))
    try:
        connection.execute("CREATE TABLE word_tagsets(word TEXT NOT NULL PRIMARY KEY, id_tagsets INT NOT NULL)")
        connection.execute("INSERT INTO word_tagsets VALUES ('замок', 1)")
        connection.commit()
    finally:
        connection.close()


def _make_manifest(resources: Path, model_size: str) -> None:
    entries: list[dict[str, Any]] = []
    for path in sorted(resources.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        raw = path.read_bytes()
        entries.append(
            {
                "path": path.relative_to(resources).as_posix(),
                "size": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    manifest = {
        "schema_version": 1,
        "revision": EXPECTED_REVISION,
        "model_size": model_size,
        "files": entries,
    }
    (resources / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _make_stub_env(base: Path, model_size: str = "turbo3.1") -> StubEnv:
    resources = base / "resources" / EXPECTED_REVISION
    for rel in worker._required_resource_files(model_size):
        target = resources / rel
        if rel.endswith(".db"):
            _write_fake_sqlite(target)
        elif rel.endswith(".json.gz"):
            _write_bytes(target, gzip.compress(b"{}"))
        elif rel.endswith(".json"):
            _write_bytes(target, b"{}")
        else:
            _write_bytes(target, f"fixture:{rel}".encode())
    _make_manifest(resources, model_size)

    site_dir = base / "stub_site"
    package_dir = site_dir / "ruaccent"
    package_dir.mkdir(parents=True)
    shutil.copytree(resources / "koziev", package_dir / "koziev")
    _write_bytes(package_dir / "__init__.py", b"from .ruaccent import RUAccent\n")
    _write_bytes(package_dir / "ruaccent.py", STUB_RUACCENT_SOURCE.encode("utf-8"))
    return StubEnv(base=base, resources=resources, site_dir=site_dir, model_size=model_size)


def _update_manifest_entry(resources: Path, rel: str) -> None:
    manifest_path = resources / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw = (resources / rel).read_bytes()
    found = False
    for entry in manifest["files"]:
        if entry["path"] == rel:
            entry["size"] = len(raw)
            entry["sha256"] = hashlib.sha256(raw).hexdigest()
            found = True
    assert found, rel
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _make_netblock_site(base: Path) -> tuple[Path, Path]:
    site_dir = base / "netblock_site"
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "sitecustomize.py").write_text(NETBLOCK_SITE_SOURCE, encoding="utf-8")
    return site_dir, base / "network_attempted.marker"


def _run_worker(
    args: list[str],
    *,
    stdin: bytes = b"",
    env_extra: dict[str, str] | None = None,
    python: str | Path | None = None,
    pythonpath: list[Path] | None = None,
) -> subprocess.CompletedProcess[bytes]:
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    if pythonpath:
        entries = [str(path) for path in pythonpath] + [str(REPO_ROOT)]
        env["PYTHONPATH"] = os.pathsep.join(entries)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [str(python or sys.executable), "-B", "-m", "mita.audit.workers.ruaccent", *args],
        input=stdin,
        capture_output=True,
        cwd=str(REPO_ROOT),
        env=env,
        timeout=180,
        check=False,
    )


def _stub_args(env: StubEnv, *mode_args: str, resources: Path | None = None) -> list[str]:
    return [
        "--resources",
        str(resources or env.resources),
        "--model-size",
        env.model_size,
        "--device",
        "CPU",
        *mode_args,
    ]


def _stub_env_extra(env: StubEnv, **extra: str) -> dict[str, str]:
    values = {
        "FAKE_EXPECT_MODEL": env.model_size,
        "FAKE_EXPECT_DEVICE": "CPU",
        "FAKE_EXPECT_WORKDIR": str(env.resources.resolve()),
    }
    values.update(extra)
    return values


def _run_stub(
    env: StubEnv,
    *mode_args: str,
    stdin: bytes = b"",
    env_extra: dict[str, str] | None = None,
    netblock: tuple[Path, Path] | None = None,
    resources: Path | None = None,
) -> subprocess.CompletedProcess[bytes]:
    pythonpath = [env.site_dir]
    extra = _stub_env_extra(env)
    if netblock is not None:
        site_dir, marker = netblock
        pythonpath.append(site_dir)
        extra["NETBLOCK_MARKER"] = str(marker)
    if env_extra:
        extra.update(env_extra)
    args = _stub_args(env, *mode_args, resources=resources)
    return _run_worker(args, stdin=stdin, env_extra=extra, pythonpath=pythonpath)


def _json_lines(data: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


@pytest.fixture
def stub_env(tmp_path: Path) -> StubEnv:
    return _make_stub_env(tmp_path)


def test_required_files_cover_full_pipeline() -> None:
    required = set(worker._required_resource_files("turbo3.1"))
    for path in (
        "dictionary/accents.json.gz",
        "dictionary/rule_engine/accents.json",
        "dictionary/rule_engine/forms.json",
        "nn/nn_accent/model.onnx",
        "nn/nn_stress_usage_predictor/model.onnx",
        "nn/nn_yo_homograph_resolver/model.onnx",
        "nn/nn_omograph/turbo3.1/model.onnx",
        "nn/nn_omograph/turbo3.1/tokenizer.json",
        "koziev/rulemma/rulemma.dat",
        "koziev/rupostagger/rupostagger.model",
        "koziev/rupostagger/database/ruword2tags.db",
        "koziev/rupostagger/ruword2tags.py",
    ):
        assert path in required
    assert "nn/nn_omograph/turbo2/model.onnx" in set(worker._required_resource_files("turbo2"))


def test_check_ok_with_complete_fixture_and_stub(stub_env: StubEnv, tmp_path: Path) -> None:
    marker = tmp_path / "stub_imported.marker"
    result = _run_stub(stub_env, "--check", env_extra={"FAKE_STUB_IMPORT_MARKER": str(marker)})
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    payload = json.loads(result.stdout.decode("utf-8"))
    manifest = json.loads((stub_env.resources / "manifest.json").read_text(encoding="utf-8"))
    assert payload["status"] == "ok"
    assert payload["revision"] == EXPECTED_REVISION
    assert payload["files_verified"] == len(manifest["files"])
    assert payload["total_bytes"] == sum(entry["size"] for entry in manifest["files"])
    assert payload["koziev_files_verified"] == 10
    assert Path(payload["koziev_dir"]) == (stub_env.site_dir / "ruaccent" / "koziev").resolve()
    assert not marker.exists(), "--check must not import ruaccent"


def test_check_missing_resource_dir_returns_not_run(stub_env: StubEnv) -> None:
    missing = stub_env.base / "does_not_exist"
    result = _run_stub(stub_env, "--check", resources=missing)
    assert result.returncode == 1
    payload = json.loads(result.stdout.decode("utf-8"))
    assert payload["status"] == "not_run"
    assert payload["code"] == "resources_missing"


def test_check_missing_manifest_returns_not_run(tmp_path: Path) -> None:
    resources = tmp_path / "empty_resources"
    resources.mkdir()
    env = StubEnv(base=tmp_path, resources=resources, site_dir=tmp_path / "empty_site")
    result = _run_stub(env, "--check")
    assert result.returncode == 1
    payload = json.loads(result.stdout.decode("utf-8"))
    assert payload["status"] == "not_run"
    assert payload["code"] == "manifest_missing"


def test_check_rejects_unsafe_manifest_path(stub_env: StubEnv) -> None:
    manifest_path = stub_env.resources / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][0]["path"] = "../escape.txt"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = _run_stub(stub_env, "--check")
    assert result.returncode == 1
    payload = json.loads(result.stdout.decode("utf-8"))
    assert payload["status"] == "not_run"
    assert payload["code"] == "manifest_invalid"


def test_check_detects_missing_required_manifest_entry(stub_env: StubEnv) -> None:
    manifest_path = stub_env.resources / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target = "nn/nn_omograph/turbo3.1/model.onnx"
    manifest["files"] = [entry for entry in manifest["files"] if entry["path"] != target]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = _run_stub(stub_env, "--check")
    assert result.returncode == 1
    payload = json.loads(result.stdout.decode("utf-8"))
    assert payload["status"] == "not_run"
    assert payload["code"] == "resource_missing"
    assert target in payload["message"]


def test_check_missing_file_does_not_import_ruaccent(stub_env: StubEnv, tmp_path: Path) -> None:
    (stub_env.resources / "nn/nn_omograph/turbo3.1/model.onnx").unlink()
    marker = tmp_path / "stub_imported.marker"
    result = _run_stub(stub_env, "--check", env_extra={"FAKE_STUB_IMPORT_MARKER": str(marker)})
    assert result.returncode == 1
    payload = json.loads(result.stdout.decode("utf-8"))
    assert payload["status"] == "not_run"
    assert payload["code"] == "resource_missing"
    assert not marker.exists()


def test_smoke_missing_file_returns_not_run_without_import(stub_env: StubEnv, tmp_path: Path) -> None:
    (stub_env.resources / "nn/nn_omograph/turbo3.1/model.onnx").unlink()
    marker = tmp_path / "stub_imported.marker"
    result = _run_stub(stub_env, "--smoke", env_extra={"FAKE_STUB_IMPORT_MARKER": str(marker)})
    assert result.returncode == 1
    payload = json.loads(result.stdout.decode("utf-8"))
    assert payload["status"] == "not_run"
    assert payload["code"] == "resource_missing"
    assert payload["results"] == []
    assert not marker.exists()


def test_check_detects_hash_mismatch(stub_env: StubEnv) -> None:
    _write_bytes(stub_env.resources / "nn/nn_accent/model.onnx", b"changed")
    result = _run_stub(stub_env, "--check")
    assert result.returncode == 1
    payload = json.loads(result.stdout.decode("utf-8"))
    assert payload["status"] == "not_run"
    assert payload["code"] == "resource_hash_mismatch"
    assert "nn/nn_accent/model.onnx" in payload["message"]


def test_check_detects_unexpected_extra_file(stub_env: StubEnv) -> None:
    _write_bytes(stub_env.resources / "dictionary/extra.txt", b"extra")
    result = _run_stub(stub_env, "--check")
    assert result.returncode == 1
    payload = json.loads(result.stdout.decode("utf-8"))
    assert payload["status"] == "not_run"
    assert payload["code"] == "resource_unexpected"
    assert "dictionary/extra.txt" in payload["message"]


def test_check_detects_corrupt_json(stub_env: StubEnv) -> None:
    rel = "dictionary/rule_engine/forms.json"
    _write_bytes(stub_env.resources / rel, b"not-json")
    _update_manifest_entry(stub_env.resources, rel)
    result = _run_stub(stub_env, "--check")
    assert result.returncode == 1
    payload = json.loads(result.stdout.decode("utf-8"))
    assert payload["status"] == "not_run"
    assert payload["code"] == "resource_corrupt"
    assert rel in payload["message"]


def test_check_detects_corrupt_gzip(stub_env: StubEnv) -> None:
    rel = "dictionary/yo_words.json.gz"
    _write_bytes(stub_env.resources / rel, b"not-gzip")
    _update_manifest_entry(stub_env.resources, rel)
    result = _run_stub(stub_env, "--check")
    assert result.returncode == 1
    payload = json.loads(result.stdout.decode("utf-8"))
    assert payload["status"] == "not_run"
    assert payload["code"] == "resource_corrupt"
    assert rel in payload["message"]


def test_check_detects_koziev_mismatch(stub_env: StubEnv) -> None:
    koziev_file = stub_env.site_dir / "ruaccent" / "koziev" / "rulemma" / "rulemma.py"
    koziev_file.write_text(koziev_file.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    result = _run_stub(stub_env, "--check")
    assert result.returncode == 1
    payload = json.loads(result.stdout.decode("utf-8"))
    assert payload["status"] == "not_run"
    assert payload["code"] == "koziev_mismatch"


def test_check_detects_missing_installed_koziev(stub_env: StubEnv) -> None:
    shutil.rmtree(stub_env.site_dir / "ruaccent" / "koziev")
    result = _run_stub(stub_env, "--check")
    assert result.returncode == 1
    payload = json.loads(result.stdout.decode("utf-8"))
    assert payload["status"] == "not_run"
    assert payload["code"] == "koziev_missing"


def test_jsonl_batch_handles_valid_and_invalid_lines(stub_env: StubEnv, tmp_path: Path) -> None:
    netblock = _make_netblock_site(tmp_path)
    lines = [
        '{"id":"1","text":"Привет"}',
        "",
        "not-json",
        "[1, 2]",
        '{"text":"no id"}',
        '{"id":"2","text":123}',
        '{"id":"3","text":"   "}',
        '{"id":"4","text":"BOOM"}',
        '{"id":"5","text":"Звонит телефон"}',
    ]
    stdin = ("\n".join(lines) + "\n").encode("utf-8")
    result = _run_stub(stub_env, stdin=stdin, netblock=netblock)
    assert result.returncode == 0
    payloads = _json_lines(result.stdout)
    assert [item["id"] for item in payloads] == ["1", None, None, None, "2", "3", "4", "5"]
    assert [item["status"] for item in payloads] == [
        "ok",
        "error",
        "error",
        "error",
        "error",
        "error",
        "error",
        "ok",
    ]
    assert payloads[0]["annotated_text"] == "stub:Привет"
    assert payloads[-1]["annotated_text"] == "stub:Звонит телефон"
    codes = [item.get("code") for item in payloads]
    assert codes == [
        None,
        "invalid_json",
        "invalid_request",
        "invalid_request",
        "invalid_text",
        "empty_text",
        "process_error",
        None,
    ]
    assert "simulated processing failure" in result.stderr.decode("utf-8", errors="replace")
    assert not netblock[1].exists(), "worker attempted network access"


def test_jsonl_invalid_utf8_returns_structured_error(stub_env: StubEnv) -> None:
    stdin = b'\xff\xfe\n{"id":"ok","text":"x"}\n'
    result = _run_stub(stub_env, stdin=stdin)
    assert result.returncode == 0
    payloads = _json_lines(result.stdout)
    assert len(payloads) == 2
    assert payloads[0]["status"] == "error"
    assert payloads[0]["code"] == "invalid_utf8"
    assert payloads[0]["id"] is None
    assert payloads[1] == {"id": "ok", "status": "ok", "annotated_text": "stub:x"}


def test_jsonl_missing_resources_returns_not_run_per_request(stub_env: StubEnv) -> None:
    missing = stub_env.base / "missing_resources"
    stdin = b'{"id":"a","text":"one"}\nnot-json\n{"id":"b","text":"two"}\n'
    result = _run_worker(_stub_args(stub_env, resources=missing), stdin=stdin, env_extra=_stub_env_extra(stub_env))
    assert result.returncode == 0
    payloads = _json_lines(result.stdout)
    assert len(payloads) == 3
    assert payloads[0]["status"] == "not_run"
    assert payloads[0]["code"] == "resources_missing"
    assert payloads[0]["id"] == "a"
    assert payloads[1]["status"] == "error"
    assert payloads[1]["code"] == "invalid_json"
    assert payloads[2]["status"] == "not_run"
    assert payloads[2]["id"] == "b"


def test_jsonl_offline_resource_error_maps_to_not_run(stub_env: StubEnv) -> None:
    stdin = b'{"id":"a","text":"one"}\n'
    result = _run_stub(stub_env, stdin=stdin, env_extra={"FAKE_LOAD_OFFLINE_FAIL": "1"})
    assert result.returncode == 0
    payloads = _json_lines(result.stdout)
    assert payloads == [
        {
            "id": "a",
            "status": "not_run",
            "code": "offline_resource_required",
            "message": "simulated offline resource failure",
        }
    ]


def test_jsonl_stub_applies_expected_parameters(stub_env: StubEnv) -> None:
    stdin = b'{"id":"a","text":"ok"}\n'
    result = _run_stub(stub_env, stdin=stdin)
    assert result.returncode == 0
    payloads = _json_lines(result.stdout)
    assert payloads == [{"id": "a", "status": "ok", "annotated_text": "stub:ok"}]


@pytest.mark.skipif(not HAS_VENDOR_ENV, reason="isolated vendor/ruaccent venv or resources are not available")
def test_vendor_real_resources_check() -> None:
    result = _run_worker(
        [
            "--resources",
            str(REAL_RESOURCES),
            "--model-size",
            "turbo3.1",
            "--device",
            "CPU",
            "--check",
        ],
        python=VENDOR_PYTHON,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    payload = json.loads(result.stdout.decode("utf-8"))
    manifest = json.loads((REAL_RESOURCES / "manifest.json").read_text(encoding="utf-8"))
    assert payload["status"] == "ok"
    assert payload["revision"] == EXPECTED_REVISION
    assert payload["model_size"] == "turbo3.1"
    assert payload["files_verified"] == len(manifest["files"])
    assert payload["total_bytes"] == sum(entry["size"] for entry in manifest["files"])
    assert payload["koziev_files_verified"] == 10


@pytest.mark.skipif(not HAS_VENDOR_ENV, reason="isolated vendor/ruaccent venv or resources are not available")
def test_vendor_offline_smoke_with_network_blocked(tmp_path: Path) -> None:
    netblock_site, marker = _make_netblock_site(tmp_path)
    result = _run_worker(
        [
            "--resources",
            str(REAL_RESOURCES),
            "--model-size",
            "turbo3.1",
            "--device",
            "CPU",
            "--smoke",
        ],
        python=VENDOR_PYTHON,
        pythonpath=[netblock_site],
        env_extra={"NETBLOCK_MARKER": str(marker)},
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    assert not marker.exists(), "RUAccent smoke attempted network access"
    payload = json.loads(result.stdout.decode("utf-8"))
    assert payload["status"] == "ok"
    assert payload["model_size"] == "turbo3.1"
    assert payload["device"] == "CPU"
    results = payload["results"]
    assert [item["id"] for item in results] == list(EXPECTED_SMOKE)
    assert all(item["status"] == "ok" for item in results)
    assert {item["id"]: item["annotated_text"] for item in results} == EXPECTED_SMOKE
