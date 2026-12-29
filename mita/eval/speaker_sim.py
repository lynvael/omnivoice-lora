"""Speaker similarity (timbre match) for a rendered variant — vendor venv only.

Usage: python mita/eval/speaker_sim.py --audio-dir <dir> --out <json> --variant <name>
       python mita/eval/speaker_sim.py --make-refs --make-refs-out <path>

Frozen anchor: 60 refs (seed 42) in eval/sim_refs.json (tracked, read-only; never
written by this tool — --make-refs requires an explicit output path outside eval/).
sim_best (max over refs) is primary, ceiling is leave-one-out max; centroid kept for continuity.
Missing s3prl => SimUnavailableError; install with uv pip --no-deps s3prl==0.4.18.
"""

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # pyright: ignore[reportAttributeAccessIssue]

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mita import paths  # noqa: E402
from mita.eval import eval_guard  # noqa: E402

ROOT = paths.repo_root()
sys.path.insert(0, str(ROOT))

FINETUNE_MANIFEST = paths.inputs_root() / "raw" / "finetune" / "manifest_train.jsonl"
REFS_PATH = paths.eval_root() / "sim_refs.json"
PHRASES_PATH = paths.eval_root() / "phrases.jsonl"
EVAL_MODELS_DIR = paths.vendor_root() / "eval_models"
SV_WEIGHTS = "speaker_similarity/wavlm_large_finetune.pth"
SSL_DIR = "speaker_similarity/wavlm_large"
N_REFS = 60
REF_SEED = 42
SIM_MODEL_ID = f"ECAPA_TDNN_WAVLM:{Path(SV_WEIGHTS).stem}"
SIM_ALGO_VERSION = "sim-ecapa-wavlm-v1"


def sim_metadata() -> dict[str, str]:
    return {"sim_model_id": SIM_MODEL_ID, "sim_algo_version": SIM_ALGO_VERSION}


class SimUnavailableError(RuntimeError):
    """Upstream embedding model cannot be loaded in this environment."""


def verify_frozen(phrases_path: Path, allow_drift: bool) -> None:
    """Refuse to run if phrases drifted from the frozen set (unless --allow-drift)."""
    frozen_path = paths.eval_root() / "frozen.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    sha = hashlib.sha256(phrases_path.read_bytes()).hexdigest()
    if sha != frozen["phrases_sha256"]:
        if allow_drift:
            print(
                f"[warn] phrases drifted (sha256 {sha[:12]}... != frozen "
                f"{frozen['phrases_sha256'][:12]}...); --allow-drift set"
            )
        else:
            sys.exit(
                f"phrases file drifted from frozen set: sha256 {sha} != {frozen['phrases_sha256']}. "
                "Pass --allow-drift to override."
            )


def ffprobe_duration(path: str) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out)


def build_refs(out_path: Path, force: bool = False) -> dict:
    """Deterministically sample the frozen 60 clips from the finetune train manifest.

    Writes only outside protected trees; frozen eval/ is read-only even with force.
    """
    try:
        out_path = eval_guard.ensure_writable(Path(out_path), label="--make-refs-out")
    except eval_guard.EvalPathError as e:
        sys.exit(f"refusing to write reference set: {e}")
    if out_path.exists() and not force:
        sys.exit(f"refusing to overwrite existing reference set {out_path} (pass --force)")
    rows = [
        json.loads(line)
        for line in FINETUNE_MANIFEST.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows.sort(key=lambda r: r["audio_path"])  # order matters: sampled after sorting
    picked = random.Random(REF_SEED).sample(rows, N_REFS)
    refs = []
    for r in picked:
        p = Path(r["audio_path"])
        if not p.is_file():
            sys.exit(f"reference audio missing: {p}")
        refs.append(dict(id=r["id"], audio_path=r["audio_path"], duration_s=round(ffprobe_duration(str(p)), 3)))
    refs.sort(key=lambda r: r["id"])
    doc = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": str(FINETUNE_MANIFEST.relative_to(ROOT)),
        "selection": {
            "n": N_REFS,
            "seed": REF_SEED,
            "method": "rows sorted by audio_path, then random.Random(seed).sample(rows, n)",
        },
        "refs": refs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out_path} ({len(refs)} refs, total {sum(r['duration_s'] for r in refs):.1f}s)")
    return doc


def _windows_data_suffix(raw_path: str) -> str | None:
    normalized = raw_path.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    try:
        idx = parts.index("data")
    except ValueError:
        return None
    if any(part == ".." for part in parts[idx:]):
        return None
    return "/".join(parts[idx:])


def resolve_ref_audio_path(audio_path: str | Path) -> Path:
    """Resolve a frozen refs audio path, including legacy Windows absolute paths on POSIX.

    ``eval/sim_refs.json`` stores absolute Windows paths (``C:/.../data/raw/...``). On
    Linux those do not exist; map the ``data/...`` suffix through the legacy artifact
    layout so the same frozen refs file works on the server.
    """
    direct = paths.resolve_artifact_file(audio_path)
    if direct.is_file():
        return direct
    raw = str(audio_path)
    normalized = raw.replace("\\", "/")
    is_windows_abs = len(normalized) >= 3 and normalized[1] == ":" and normalized[2] == "/"
    if is_windows_abs or "\\" in raw or "/data/" in f"/{normalized}":
        suffix = _windows_data_suffix(raw)
        if suffix is not None:
            mapped = paths.legacy_artifact_path(suffix)
            if mapped is not None and mapped.is_file():
                return mapped
    return direct


def refs_sha256(refs: list[dict]) -> str:
    """Content hash over sorted (path, file sha256) of the reference clips."""
    h = hashlib.sha256()
    for r in sorted(refs, key=lambda r: r["audio_path"]):
        p = resolve_ref_audio_path(r["audio_path"])
        if not p.is_file():
            sys.exit(f"reference audio missing: {p}")
        fsha = hashlib.sha256(p.read_bytes()).hexdigest()
        h.update(f"{r['audio_path']}\n{fsha}\n".encode())
    return h.hexdigest()


def sim_refs_sha256(refs_path: Path) -> str:
    return hashlib.sha256(refs_path.read_bytes()).hexdigest()


def _ensure_hubconf(eval_models_dir: Path) -> None:
    """Copy hubconf.py up one dir (upstream torch.hub.load expects it at speaker_similarity/)."""
    src = eval_models_dir / SSL_DIR / "hubconf.py"
    dst = eval_models_dir / "speaker_similarity" / "hubconf.py"
    if src.is_file() and not dst.is_file():
        shutil.copyfile(src, dst)
        print(f"[cache fix] copied {src} -> {dst}")


def load_sv_model(eval_models_dir: Path, device: str):
    """Load the upstream ECAPA-TDNN/WavLM embedding model (SimUnavailableError on failure)."""
    import torch
    from omnivoice.eval.models.ecapa_tdnn_wavlm import ECAPA_TDNN_WAVLM

    sv_path = eval_models_dir / SV_WEIGHTS
    ssl_dir = eval_models_dir / SSL_DIR
    for p in (sv_path, ssl_dir / "wavlm_large.pt"):
        if not p.is_file():
            raise SimUnavailableError(
                f"eval model weights missing: {p} "
                "(run the k2-fsa/TTS_eval_models download first)"
            )
    _ensure_hubconf(eval_models_dir)
    try:
        model = ECAPA_TDNN_WAVLM(
            feat_dim=1024,
            channels=512,
            emb_dim=256,
            sr=16000,
            ssl_model_path=str(ssl_dir),
        )
    except Exception as e:
        raise SimUnavailableError(
            f"upstream ECAPA_TDNN_WAVLM load failed: {type(e).__name__}: {e}\n"
            "Root cause on this box: the local hubconf.py imports s3prl, which must be installed "
            "in the vendor venv (OmniVoice's optional 'eval' extra): "
            "uv pip install --python vendor/OmniVoice/.venv/Scripts/python.exe --no-deps s3prl==0.4.18"
        ) from e
    state = torch.load(sv_path, map_location="cpu")
    model.load_state_dict(state["model"], strict=False)
    model.to(device)
    model.eval()
    return model


def _free_model(model) -> None:
    import gc

    import torch

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def compute(
    audio_dir: str,
    variant: str,
    refs_path: str | None = None,
    eval_models_dir: str | None = None,
    device: str = "cuda:0",
    phrases: str | None = None,
    allow_drift: bool = False,
    limit: int = 0,
) -> dict:
    """Score variant clips (exact phrase ids) against the frozen 60-ref anchor."""
    import numpy as np
    import torch
    from omnivoice.eval.utils import load_eval_waveform

    refs_path_p = Path(refs_path or REFS_PATH)
    phrases_path = Path(phrases or PHRASES_PATH)
    eval_models_dir_p = Path(eval_models_dir or EVAL_MODELS_DIR)
    audio_dir_p = Path(audio_dir)
    verify_frozen(phrases_path, allow_drift)
    if not refs_path_p.is_file():
        sys.exit(
            f"reference set missing: {refs_path_p} "
            "(frozen eval/sim_refs.json is tracked and read-only; pass --refs PATH for a custom set)"
        )
    refs_doc = json.loads(refs_path_p.read_text(encoding="utf-8"))
    refs = refs_doc["refs"]

    rows = [
        json.loads(line)
        for line in phrases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit > 0:
        rows = rows[:limit]
    phrase_ids = [r["id"] for r in rows]

    model = load_sv_model(eval_models_dir_p, device)
    dev = torch.device(device)

    @torch.no_grad()
    def embed(path: str) -> torch.Tensor:
        speech = load_eval_waveform(path, 16000, device=dev, max_seconds=120)
        emb = model([speech])[0]
        return torch.nn.functional.normalize(emb, dim=0)

    ref_embs = torch.stack(
        [embed(str(resolve_ref_audio_path(r["audio_path"]))) for r in refs]
    )
    centroid = torch.nn.functional.normalize(ref_embs.mean(dim=0), dim=0)

    ref_cos_c = torch.nn.functional.cosine_similarity(ref_embs, centroid.unsqueeze(0), dim=1)
    ceiling_c = {
        "mean": float(ref_cos_c.mean()),
        "p10": float(np.percentile(ref_cos_c.cpu().numpy(), 10)),
        "p90": float(np.percentile(ref_cos_c.cpu().numpy(), 90)),
    }

    # leave-one-out ceiling: each ref vs the other 59
    cos_matrix = ref_embs @ ref_embs.T
    loo = cos_matrix.clone()
    loo.fill_diagonal_(float("-inf"))
    loo_max = loo.max(dim=1).values
    ceiling_b = {
        "mean": float(loo_max.mean()),
        "p10": float(np.percentile(loo_max.cpu().numpy(), 10)),
        "p90": float(np.percentile(loo_max.cpu().numpy(), 90)),
    }
    print(
        f"centroid: n={len(refs)}  ceiling mean={ceiling_c['mean']:.4f}  "
        f"p10={ceiling_c['p10']:.4f}  p90={ceiling_c['p90']:.4f}"
    )
    print(
        f"best(refs): n={len(refs)}  ceiling mean={ceiling_b['mean']:.4f}  "
        f"p10={ceiling_b['p10']:.4f}  p90={ceiling_b['p90']:.4f}"
    )

    per_phrase = []
    for pid in phrase_ids:
        wav = audio_dir_p / f"{pid}.wav"
        if not wav.is_file():
            sys.exit(f"missing audio: {wav}")
        emb = embed(str(wav))
        sim_c = float(torch.nn.functional.cosine_similarity(emb, centroid, dim=0))
        sims_b = (ref_embs @ emb).cpu().numpy()  # all L2-normalised
        sim_b = float(sims_b.max())
        per_phrase.append(dict(id=pid, sim_centroid=round(sim_c, 6), sim_best=round(sim_b, 6)))
        print(f"{pid}  centroid {sim_c:.4f}  best {sim_b:.4f}")

    _free_model(model)
    c_arr = np.array([p["sim_centroid"] for p in per_phrase])
    b_arr = np.array([p["sim_best"] for p in per_phrase])
    return {
        "variant": variant,
        "refs": {
            "n": len(refs),
            "refs_sha256": refs_sha256(refs),
            "sim_refs_sha256": sim_refs_sha256(refs_path_p),
        },
        **sim_metadata(),
        "sim_primary": "max_over_refs",
        "sim_centroid_mean": round(float(c_arr.mean()), 6),
        "sim_centroid_std": round(float(c_arr.std(ddof=1)), 6),
        "sim_centroid_min": round(float(c_arr.min()), 6),
        "sim_centroid_max": round(float(c_arr.max()), 6),
        "sim_centroid_ceiling": {k: round(v, 6) for k, v in ceiling_c.items()},
        "sim_best_mean": round(float(b_arr.mean()), 6),
        "sim_best_std": round(float(b_arr.std(ddof=1)), 6),
        "sim_best_min": round(float(b_arr.min()), 6),
        "sim_best_max": round(float(b_arr.max()), 6),
        "sim_best_ceiling": {k: round(v, 6) for k, v in ceiling_b.items()},
        "per_phrase": per_phrase,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--make-refs",
        action="store_true",
        help="sample the 60 reference clips (requires --make-refs-out outside frozen eval/)",
    )
    ap.add_argument(
        "--make-refs-out",
        default=None,
        help="output path for --make-refs; must be outside tracked frozen eval/ (eval/sim_refs.json is read-only)",
    )
    ap.add_argument("--force", action="store_true", help="allow overwriting a non-frozen refs preview or --out JSON")
    ap.add_argument("--audio-dir", default=None, help="variant dir with <id>.wav")
    ap.add_argument("--out", default=None, help="output JSON path")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--refs", default=None, help=f"reference set JSON (default {REFS_PATH})")
    ap.add_argument("--phrases", default=str(PHRASES_PATH), help="phrases JSONL; exactly its ids are scored")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N phrases (same slice as wer.py)")
    ap.add_argument("--allow-drift", action="store_true")
    ap.add_argument("--eval-models-dir", default=str(EVAL_MODELS_DIR))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if args.make_refs_out and not args.make_refs:
        sys.exit("--make-refs-out requires --make-refs")
    if args.make_refs:
        if not args.make_refs_out:
            sys.exit(
                "refusing to replace frozen tracked eval/sim_refs.json (read-only); "
                "pass --make-refs-out <path outside eval/> to write a derived reference set"
            )
        build_refs(Path(args.make_refs_out), force=args.force)
        return
    if not args.audio_dir or not args.out:
        sys.exit("--audio-dir and --out are required (or use --make-refs --make-refs-out PATH)")
    try:
        out = eval_guard.ensure_writable(Path(args.out), label="--out")
    except eval_guard.EvalPathError as e:
        sys.exit(str(e))
    result = compute(
        audio_dir=args.audio_dir,
        variant=args.variant or Path(args.audio_dir).name,
        refs_path=args.refs,
        eval_models_dir=args.eval_models_dir,
        device=args.device,
        phrases=args.phrases,
        allow_drift=args.allow_drift,
        limit=args.limit,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"json -> {out}")


if __name__ == "__main__":
    main()
