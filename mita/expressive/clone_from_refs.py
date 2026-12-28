r"""Voice-clone OmniVoice with the merged Mita model from Fish emotion references.

Runs under the vendor venv (torch + omnivoice + soundfile):

    vendor/OmniVoice/.venv/Scripts/python.exe -m mita.expressive.clone_from_refs
    vendor/OmniVoice/.venv/Scripts/python.exe mita/expressive/clone_from_refs.py

For every emotion reference in
``artifacts/inputs/expressive/emotion_refs/fish_p001/manifest.jsonl``
builds an OmniVoice voice-clone prompt (``create_voice_clone_prompt``) and renders the
same target phrase with ``instruct="mita"`` and a fixed seed. Writes:

    <out-dir>/phrases.jsonl        target phrase row
    <out-dir>/audio/<emotion>.wav  24 kHz mono PCM_16 WAVs
    <out-dir>/generation_meta.json model/params/per-style hashes, stats, flags

Model loading mirrors ``mita/runtime/run_mita_bf16.py`` (fp32 dir cast to bf16 at load).
"""

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # pyright: ignore[reportAttributeAccessIssue]

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mita import paths  # noqa: E402
from mita.runtime.runtime import free_model, load_model, patch_instruct  # noqa: E402

DEFAULT_REFS_DIR = paths.inputs_root() / "expressive" / "emotion_refs" / "fish_p001"
DEFAULT_OUT_DIR = paths.inputs_root() / "expressive" / "clone_refs" / "fish_p001" / "t01"

PHRASE_ID = "t01"
TARGET_TEXT = "Ну и куда это ты собрался?"
INSTRUCT = "mita"
LANGUAGE = "ru"
NUM_STEP = 64
GUIDANCE_SCALE = 2.0
T_SHIFT = 0.1
SPEED = 1.0
SEED = 1234
PREPROCESS_PROMPT = True
DEVICE = "cuda:0"
DTYPE_NAME = "bfloat16"

# Sanity gates mirrored from mita/runtime/generate.py (flag, never drop)
RMS_SILENCE = 1e-4
DUR_MIN_S = 0.3
DUR_MAX_S = 20.0
WPS_MAX = 5.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def repo_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def resolve_ref_audio(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    direct = ROOT / path
    if direct.is_file():
        return direct
    posix = path.as_posix()
    if posix.startswith("data/expressive/"):
        mapped = paths.inputs_root() / "expressive" / posix[len("data/expressive/"):]
        if mapped.is_file():
            return mapped
    return direct


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sanity_flags(audio, sr: int, text: str) -> list[str]:
    """Flag (never drop) clips that cannot be valid speech: silence, duration, speech rate."""
    import numpy as np

    flags = []
    rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
    dur = audio.size / sr
    if rms < RMS_SILENCE:
        flags.append("silence")
    if dur < DUR_MIN_S:
        flags.append("too_short")
    if dur > DUR_MAX_S:
        flags.append("too_long")
    words = len(text.split())
    if dur > 0 and words / dur > WPS_MAX:
        flags.append("too_fast")
    return flags


def read_ref_manifest(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            assert "emotion" in row and "audio_path" in row and "text_clean" in row, (
                f"ref manifest row missing emotion/audio_path/text_clean: {row}"
            )
            rows.append(row)
    if not rows:
        raise SystemExit(f"ref manifest is empty: {path}")
    return rows


def check_out_dir(out_dir: Path, force: bool) -> None:
    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        sys.exit(f"refusing to overwrite non-empty out-dir {out_dir} (pass --force)")
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--model",
        type=Path,
        default=None,
        help="model dir (default: current build full model dir from artifacts/releases/current.json)",
    )
    ap.add_argument("--refs-dir", type=Path, default=DEFAULT_REFS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--target-text", default=TARGET_TEXT)
    ap.add_argument("--phrase-id", default=PHRASE_ID)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--force", action="store_true", help="overwrite a non-empty out-dir")
    return ap.parse_args()


def main() -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from omnivoice.utils.common import fix_random_seed

    args = parse_args()
    model_dir = (args.model if args.model is not None else paths.current_full_model_dir()).resolve()
    refs_dir = args.refs_dir.resolve()
    out_dir = args.out_dir.resolve()

    if not model_dir.is_dir():
        sys.exit(f"model dir not found: {model_dir}")
    manifest_path = refs_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        sys.exit(f"ref manifest not found: {manifest_path}")

    ref_rows = read_ref_manifest(manifest_path)
    ref_manifest_sha = sha256_file(manifest_path)
    for row in ref_rows:
        ref_path = resolve_ref_audio(row["audio_path"])
        if not ref_path.is_file():
            sys.exit(f"ref audio for {row['emotion']!r} not found: {ref_path}")
        got_sha = sha256_file(ref_path)
        want_sha = row.get("sha256")
        if want_sha and got_sha != want_sha:
            sys.exit(
                f"ref audio sha256 mismatch for {row['emotion']!r}: "
                f"{got_sha} != manifest {want_sha} ({ref_path})"
            )

    check_out_dir(out_dir, args.force)
    phrases_path = out_dir / "phrases.jsonl"
    phrases_path.write_text(
        json.dumps({"id": args.phrase_id, "text": args.target_text}, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    patch_instruct(INSTRUCT)  # the stock whitelist does not know "mita"
    model = load_model(model=str(model_dir), device=args.device, dtype=torch.bfloat16)
    try:
        sr = int(cast(Any, model.sampling_rate))
        print(
            f"model={model_dir} sr={sr} dtype={DTYPE_NAME} device={args.device} "
            f"seed={args.seed} target={args.phrase_id}: {args.target_text!r}",
            flush=True,
        )

        per_style: list[dict[str, Any]] = []
        t_all = time.time()
        for row in ref_rows:
            emotion = row["emotion"]
            ref_path = resolve_ref_audio(row["audio_path"])
            ref_sha = sha256_file(ref_path)
            ref_text = row["text_clean"]

            prompt = model.create_voice_clone_prompt(
                ref_audio=str(ref_path),
                ref_text=ref_text,
                preprocess_prompt=PREPROCESS_PROMPT,
            )

            fix_random_seed(args.seed)  # immediately before the stochastic generate()
            t0 = time.time()
            audios = model.generate(
                text=[args.target_text],
                language=LANGUAGE,
                instruct=INSTRUCT,
                voice_clone_prompt=prompt,
                num_step=NUM_STEP,
                guidance_scale=GUIDANCE_SCALE,
                t_shift=T_SHIFT,
                postprocess_output=True,
                speed=SPEED,
            )
            wall_s = time.time() - t0
            del prompt

            audio = np.asarray(audios[0], dtype="float32")
            wav_path = out_dir / "audio" / f"{emotion}.wav"
            sf.write(str(wav_path), audio, sr)  # WAV default subtype: PCM_16
            wav_bytes = wav_path.read_bytes()
            rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
            peak = float(np.max(np.abs(audio))) if audio.size else 0.0
            dur = audio.size / sr
            flags = sanity_flags(audio, sr, args.target_text)

            per_style.append(
                {
                    "emotion": emotion,
                    "ref_path": repo_rel(ref_path),
                    "ref_sha256": ref_sha,
                    "ref_text": ref_text,
                    "target_id": args.phrase_id,
                    "target_text": args.target_text,
                    "output_path": repo_rel(wav_path),
                    "wav_sha256": hashlib.sha256(wav_bytes).hexdigest(),
                    "wav_bytes": len(wav_bytes),
                    "duration_s": round(dur, 4),
                    "rms": round(rms, 6),
                    "peak": round(peak, 6),
                    "wall_s": round(wall_s, 2),
                    "flags": flags,
                    "timestamp": utc_now(),
                }
            )
            flag_txt = f"  FLAG[{','.join(flags)}]" if flags else ""
            print(
                f"{emotion:<8} {dur:.2f}s  rms {rms:.3f}  peak {peak:.2f}  "
                f"{wall_s:.1f}s wall  {wav_path.name}{flag_txt}",
                flush=True,
            )

        meta = {
            "created_at": utc_now(),
            "model": str(model_dir),
            "model_rel": repo_rel(model_dir),
            "dtype": DTYPE_NAME,
            "device": args.device,
            "sampling_rate": sr,
            "target": {"id": args.phrase_id, "text": args.target_text},
            "refs_manifest": repo_rel(manifest_path),
            "refs_manifest_sha256": ref_manifest_sha,
            "params": {
                "num_step": NUM_STEP,
                "guidance_scale": GUIDANCE_SCALE,
                "t_shift": T_SHIFT,
                "postprocess_output": True,
                "speed": SPEED,
                "language": LANGUAGE,
                "instruct": INSTRUCT,
                "seed": args.seed,
                "preprocess_prompt": PREPROCESS_PROMPT,
                "batch": 1,
            },
            "n_styles": len(per_style),
            "wall_s_total": round(time.time() - t_all, 2),
            "env": {
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            },
            "per_style": per_style,
        }
        meta_path = out_dir / "generation_meta.json"
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"meta -> {meta_path}", flush=True)
    finally:
        free_model(model)


if __name__ == "__main__":
    main()
