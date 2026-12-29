"""Frozen evaluation protocol inputs, preflight, base-model resolution and plan building."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mita.remote import common
from mita.remote.common import RemoteError

SCHEMA_VERSION = 1
SUITE_KIND = "remote_eval"
MODEL_NAME = "k2-fsa/OmniVoice"

PROTOCOL = {
    "instruct": "mita",
    "language": "ru",
    "language_note": "language='ru' is fixed inside mita/runtime/generate.py; run_eval has no --language flag",
    "num_step": 64,
    "guidance_scale": 2.0,
    "t_shift": 0.1,
    "seed": 1234,
    "n_phrases": 20,
    "device": "cuda:0",
}

# Required asset paths (must match mita/eval/speaker_sim.py, extended_speaker.py, extended_mos.py).
VENDOR_EVAL_MODELS_REL = ("vendor", "eval_models")
VENDOR_SPEAKER_SV_REL = ("speaker_similarity", "wavlm_large_finetune.pth")
VENDOR_SPEAKER_SSL_REL = ("speaker_similarity", "wavlm_large", "wavlm_large.pt")
VENDOR_SPEAKER_HUBCONF_RELS = (
    ("speaker_similarity", "wavlm_large", "hubconf.py"),
    ("speaker_similarity", "hubconf.py"),
)
EVAL_V2_SPEAKER_LAYOUTS = (
    (("speaker_similarity", "wavlm_large_finetune.pth"), ("speaker_similarity", "wavlm_large", "wavlm_large.pt")),
    (("wavlm_large_finetune.pth",), ("wavlm_large", "wavlm_large.pt")),
)
EVAL_V2_NISQA_LAYOUTS = (
    (("src", "nisqa", "NISQA_lib.py"), ("src", "weights", "nisqa.tar")),
    (("nisqa", "NISQA_lib.py"), ("weights", "nisqa.tar")),
)
MANIFEST_REL = ("artifacts", "runs", "data_quality", "20261227T182906Z-derived", "manifest.jsonl")
DATA_AUDIO_REL = ("artifacts", "inputs", "dataset")
SPEAKER_DIR_REL = ("artifacts", "cache", "eval_v2", "models", "tts_eval_models")
NISQA_DIR_REL = ("artifacts", "cache", "eval_v2", "models", "nisqa")
REQUIRED_CHECKPOINT_FILES = ("adapter_config.json", "adapter_model.safetensors")


def variant_for(run_id: str, step: int) -> str:
    return f"{run_id}-s{step}"


def vendor_python(repo_root: Path) -> Path:
    return repo_root / "vendor" / "OmniVoice" / ".venv" / "bin" / "python"


def eval_v2_python(repo_root: Path) -> Path:
    return repo_root / "artifacts" / "cache" / "eval_v2" / ".venv" / "bin" / "python"


def project_python(repo_root: Path) -> Path:
    return repo_root / ".venv" / "bin" / "python"


def resolve_hf_snapshot(repo_root: Path, repo_id: str = MODEL_NAME) -> tuple[str, str]:
    """Resolve the offline HF snapshot for ``repo_id`` under the project cache."""
    hf_home = repo_root / "artifacts" / "cache" / "hf"
    repo_dir_name = f"models--{repo_id.replace('/', '--')}"
    cache_dirs = [hf_home / "hub" / repo_dir_name, hf_home / repo_dir_name]
    for cache_dir in cache_dirs:
        snapshots = cache_dir / "snapshots"
        if not snapshots.is_dir():
            continue
        ref_file = cache_dir / "refs" / "main"
        candidates: list[Path] = []
        if ref_file.is_file():
            ref = ref_file.read_text(encoding="utf-8").strip()
            if ref and (snapshots / ref).is_dir():
                candidates.append(snapshots / ref)
        if not candidates:
            candidates = sorted(p for p in snapshots.iterdir() if p.is_dir())
        existing = [
            p
            for p in candidates
            if p.is_dir() and ((p / "model.safetensors").is_file() or (p / "config.json").is_file())
        ]
        if len(existing) == 1:
            return existing[0].resolve().as_posix(), f"hf_cache:{cache_dir.as_posix()}"
        if len(existing) > 1:
            raise RemoteError(
                f"ambiguous HF snapshots for {repo_id} in {snapshots}: "
                f"{[p.name for p in existing]}; pin refs/main"
            )
    return MODEL_NAME, "hf_repo_id_offline_fallback"


def load_frozen_phrases(repo_root: Path) -> tuple[tuple[str, ...], str]:
    phrases = repo_root / "eval" / "phrases.jsonl"
    frozen = repo_root / "eval" / "frozen.json"
    if not phrases.is_file():
        raise RemoteError(f"frozen phrases file not found: {phrases}")
    if not frozen.is_file():
        raise RemoteError(f"frozen metadata not found: {frozen}")
    try:
        frozen_doc = json.loads(frozen.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RemoteError(f"cannot parse {frozen}: {exc}") from exc
    sha = common.sha256_file(phrases)
    want = frozen_doc.get("phrases_sha256") if isinstance(frozen_doc, dict) else None
    if sha != want:
        raise RemoteError(
            f"frozen phrases drifted: sha256 {sha} != eval/frozen.json {want!r} (frozen eval/ is read-only)"
        )
    ids: list[str] = []
    for lineno, line in enumerate(phrases.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RemoteError(f"{phrases}:{lineno}: invalid JSON: {exc}") from exc
        pid = row.get("id") if isinstance(row, dict) else None
        if not isinstance(pid, str) or not pid:
            raise RemoteError(f"{phrases}:{lineno}: missing id")
        ids.append(pid)
    if len(ids) != PROTOCOL["n_phrases"]:
        raise RemoteError(f"frozen phrase count {len(ids)} != {PROTOCOL['n_phrases']}")
    if frozen_doc.get("count") is not None and frozen_doc.get("count") != len(ids):
        raise RemoteError(
            f"eval/frozen.json count {frozen_doc.get('count')} != phrases count {len(ids)}"
        )
    return tuple(ids), sha


def _speaker_layout_present(root: Path, layouts: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]) -> bool:
    return any(root.joinpath(*sv).is_file() and root.joinpath(*ssl).is_file() for sv, ssl in layouts)


def check_eval_preflight(
    repo_root: Path,
    *,
    refs: Path,
    phrases: Path,
    frozen: Path,
    manifest: Path,
    data_audio_root: Path,
    speaker_dir: Path,
    nisqa_dir: Path,
    base_model_source: str,
    train_run_dir: Path,
) -> dict[str, Any]:
    """Check that every required asset/weight/interpreter exists before running eval."""
    problems: list[str] = []
    checks: dict[str, bool] = {}

    def file_check(name: str, path: Path, label: str) -> None:
        ok = path.is_file()
        checks[name] = ok
        if not ok:
            problems.append(f"{label} missing: {path}")

    def dir_check(name: str, path: Path, label: str) -> None:
        ok = path.is_dir()
        checks[name] = ok
        if not ok:
            problems.append(f"{label} dir missing: {path}")

    checks["project_layout"] = (repo_root / "mita" / "eval" / "run_eval.py").is_file()
    if not checks["project_layout"]:
        problems.append(f"project layout missing mita/eval/run_eval.py under {repo_root}")

    file_check("refs", refs, "SIM refs")
    file_check("phrases", phrases, "phrases")
    file_check("frozen", frozen, "frozen metadata")
    file_check("manifest", manifest, "dev profile manifest")
    dir_check("dataset_audio_root", data_audio_root, "dataset audio root")

    vendor_models = repo_root.joinpath(*VENDOR_EVAL_MODELS_REL)
    vendor_checks = {
        "sv": vendor_models.joinpath(*VENDOR_SPEAKER_SV_REL).is_file(),
        "ssl": vendor_models.joinpath(*VENDOR_SPEAKER_SSL_REL).is_file(),
        "hubconf": any(vendor_models.joinpath(*rel).is_file() for rel in VENDOR_SPEAKER_HUBCONF_RELS),
    }
    checks["vendor_eval_models"] = all(vendor_checks.values())
    if not checks["vendor_eval_models"]:
        missing = [k for k, ok in vendor_checks.items() if not ok]
        problems.append(f"vendor/eval_models incomplete ({', '.join(missing)}) under {vendor_models}")

    checks["speaker_dir"] = _speaker_layout_present(speaker_dir, EVAL_V2_SPEAKER_LAYOUTS)
    if not checks["speaker_dir"]:
        problems.append(f"eval_v2 speaker model weights incomplete under {speaker_dir}")
    checks["nisqa_dir"] = _speaker_layout_present(nisqa_dir, EVAL_V2_NISQA_LAYOUTS)
    if not checks["nisqa_dir"]:
        problems.append(f"eval_v2 NISQA source/weights incomplete under {nisqa_dir}")

    checks["base_snapshot"] = base_model_source.startswith("hf_cache:")
    if not checks["base_snapshot"]:
        problems.append(
            "base model HF snapshot not found in artifacts/cache/hf (resolved fallback "
            f"{MODEL_NAME!r}); offline eval needs the local snapshot"
        )
    for name, path, label in (
        ("vendor_python", vendor_python(repo_root), "vendor venv python"),
        ("eval_v2_python", eval_v2_python(repo_root), "eval_v2 venv python"),
        ("project_python", project_python(repo_root), "project venv python"),
    ):
        file_check(name, path, label)
    dir_check("train_run_dir", train_run_dir, "train run dir")

    return {"ok": not problems, "problems": problems, **checks}
