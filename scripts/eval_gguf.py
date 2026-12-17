r"""Qualify omnivoice.cpp GGUF variants on the 20 frozen eval phrases (WER + SIM).

Usage (vendor venv — needs numpy/soundfile + eval.speaker_sim; WER shells out to the
PROJECT venv exactly like eval/run_eval.py):

    vendor\OmniVoice\.venv\Scripts\python.exe scripts\eval_gguf.py --variant gguf_q8_0 ^
        --base-gguf models_gguf\omnivoice-mita-base-Q8_0.gguf ^
        --codec-gguf models_gguf\omnivoice-mita-tokenizer-F32.gguf

    # reuse already-verified audio and only (re)score:
    ... scripts\eval_gguf.py --variant gguf_q8_0 --base-gguf ... --codec-gguf ... --skip-render

    # score pre-existing PyTorch reference audio (copies the wavs into eval/audio/<variant>/
    # with a provenance meta, then runs WER+SIM on them):
    ... scripts\eval_gguf.py --variant gguf_ref_pytorch --adopt-wavs tmp\gate_audio_pruned

Stages (failure policy mirrors eval/run_eval.py: a failed WER/SIM stage is fatal, no
results JSON is written, index untouched):
  1. render — per phrase i (0-based index in eval/phrases.jsonl): seed = seed_base*1000 + i,
     run vendor/omnivoice.cpp/build/omnivoice-tts.exe with
       --model <base.gguf> --codec <tokenizer.gguf> --lang ru --instruct mita
       --steps 64 --seed <seed> --device Vulkan0 -o <eval/audio/<variant>/<id>.wav>
     and the exact phrase text on stdin (UTF-8, no trailing newline — the text reaches the
     prompt byte-identical to the PyTorch path; the CLI adds <|denoise|> only with ref audio,
     prompt-tts.h:213-241, so the text-only prompt matches models_compact_pruned exactly).
     WAV stats (duration/rms/peak) + the generate.py sanity flags (silence/range/wps) are
     computed from the written file; every wav is sha256'd.
  2. WER — eval/wer.py via the PROJECT venv (faster-whisper large-v3, ru, beam 5), logs in
     eval/results/logs/<variant>.wer.log.
  3. SIM — eval/speaker_sim.compute in-process (ECAPA/WavLM vs the frozen 60-ref anchor).
  4. merge — eval/results/<variant>.json (run_eval-shaped: variant/instruct/seed/n_phrases/
     phrases_sha256/generation/wer/wer_verdict/sim/wall_s + GGUF artifact identity), and a
     small eval/results/gguf_index.json for the GGUF variant family.

NEVER touched by this script: eval/baseline.json, eval/results/index.json, eval/phrases.jsonl,
eval/frozen.json, models_compact/**, vendor/**. --force is required to overwrite an existing
non-empty audio dir or an existing results JSON; --skip-render re-verifies the existing audio
(wav set, phrases sha, per-phrase seeds, per-wav sha256, artifact shas) before scoring it.

The CLI has no guidance/t-shift flags; its defaults (2.0 / 0.1, Morney-confirmed) match the
PyTorch reference recipe (num_step 64, guidance 2.0, t_shift 0.1, seeds 1234*1000+i, ru,
mita). CLI post-proc peak-normalises to 0.5, same as the PyTorch path.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROJECT_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
DEFAULT_TTS_BIN = ROOT / "vendor" / "omnivoice.cpp" / "build" / "omnivoice-tts.exe"
DEFAULT_PHRASES = ROOT / "eval" / "phrases.jsonl"
FROZEN = ROOT / "eval" / "frozen.json"

# sanity gates identical to scripts/mita_voice/generate.py (imported, not copy-pasted)
from scripts.mita_voice.generate import sanity_flags  # noqa: E402


def die(msg: str) -> None:
    print(f"ABORT: {msg}", file=sys.stderr)
    sys.exit(1)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def read_phrases(path: Path, limit: int):
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit > 0:
        rows = rows[:limit]
    for i, row in enumerate(rows):
        row["_index"] = i
        assert "id" in row and "text" in row, f"phrase row missing id/text: {row}"
    return rows


def check_frozen_phrases(phrases_path: Path) -> None:
    """The frozen set must not have drifted (same guard wer.py applies)."""
    if not FROZEN.is_file():
        return
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    sha = hashlib.sha256(phrases_path.read_bytes()).hexdigest()
    if sha != frozen.get("phrases_sha256"):
        die(f"phrases file drifted from the frozen set: {sha} != {frozen.get('phrases_sha256')}")


def runtime_info(tts_bin: Path) -> dict:
    """Binary path + git commit of the runtime fork (read-only) + its version line."""
    info = {"binary": str(tts_bin), "binary_sha256": sha256_file(tts_bin),
            "runtime_commit": "unknown", "version_line": "unknown"}
    try:
        proc = subprocess.run(["git", "-C", str(tts_bin.parents[1]), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=30)
        if proc.returncode == 0:
            info["runtime_commit"] = proc.stdout.strip()
    except Exception:
        pass
    try:
        proc = subprocess.run([str(tts_bin), "--help"], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=60)
        first = (proc.stdout or proc.stderr or "").splitlines()
        if first:
            info["version_line"] = first[0].strip()
    except Exception:
        pass
    return info


# ---------------------------------------------------------------- render
def render_variant(rows, tts_bin: Path, base_gguf: Path, codec_gguf: Path, out_dir: Path,
                   steps: int, seed_base: int, lang: str, instruct: str, device: str,
                   log_path: Path) -> dict:
    import numpy as np
    import soundfile as sf

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "w", encoding="utf-8")

    per_phrase = []
    t_all = time.time()
    first_wall = None
    for row in rows:
        seed = seed_base * 1000 + row["_index"]
        wav_path = out_dir / f"{row['id']}.wav"
        cmd = [str(tts_bin),
               "--model", str(base_gguf), "--codec", str(codec_gguf),
               "--lang", lang, "--instruct", instruct,
               "--steps", str(steps), "--seed", str(seed),
               "--device", device, "-o", str(wav_path)]
        log_f.write(f"$ {' '.join(cmd)}\n< stdin: {row['text']!r}\n")
        log_f.flush()
        t0 = time.time()
        proc = subprocess.run(cmd, input=row["text"], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", cwd=str(ROOT))
        wall = time.time() - t0
        log_f.write(f"--- exit {proc.returncode} ({wall:.1f}s) ---\n{proc.stderr}\n\n")
        log_f.flush()
        if proc.returncode != 0 or not wav_path.is_file():
            die(f"tts CLI failed for {row['id']} (exit {proc.returncode}); see {log_path}\n"
                f"stderr tail: {(proc.stderr or '')[-800:]}")
        if first_wall is None:
            first_wall = wall
        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        audio = np.asarray(audio, dtype="float64").reshape(-1)
        if audio.ndim != 1:
            audio = audio.reshape(-1)
        dur = audio.size / sr
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        wav_bytes = wav_path.read_bytes()
        flags = sanity_flags(audio, sr, row["text"])
        per_phrase.append(dict(
            id=row["id"], seed=seed, seconds_audio=round(dur, 4), rms=round(rms, 6),
            peak=round(peak, 6), wall_s=round(wall, 2),
            wav_sha256=hashlib.sha256(wav_bytes).hexdigest(), wav_bytes=len(wav_bytes),
            flags=flags))
        flag_txt = f"  FLAG[{','.join(flags)}]" if flags else ""
        print(f"{row['id']}  {dur:.2f}s  rms {rms:.3f}  peak {peak:.2f}  "
              f"{wall:.1f}s wall{flag_txt}", flush=True)
    log_f.close()

    return {
        "seed_base": seed_base, "steps": steps, "lang": lang, "instruct": instruct,
        "device": device, "per_phrase": per_phrase,
        "first_phrase_wall_s": round(first_wall, 2) if first_wall is not None else None,
        "wall_s_total": round(time.time() - t_all, 2),
    }


def build_gen_meta(rows, phrases_path: Path, base_gguf: Path, codec_gguf: Path,
                   tts_bin: Path, device: str, render: dict) -> dict:
    rt = runtime_info(tts_bin)
    return {
        "phrases": str(phrases_path),
        "phrases_sha256": hashlib.sha256(phrases_path.read_bytes()).hexdigest(),
        "instruct": render["instruct"],
        "language": render["lang"],
        "seed": render["seed_base"],
        "params": {"steps": render["steps"], "language": render["lang"], "batch": 1,
                   "postprocess": "CLI default (peak-normalised to 0.5)",
                   "guidance_scale": "CLI default 2.0 (no flag exists)",
                   "t_shift": "CLI default 0.1 (no flag exists)"},
        "renderer": {"kind": "omnivoice.cpp CLI (one process per phrase)", "device": device, **rt},
        "model": {
            "base_gguf": str(base_gguf.resolve()), "base_sha256": sha256_file(base_gguf),
            "base_bytes": base_gguf.stat().st_size,
            "codec_gguf": str(codec_gguf.resolve()), "codec_sha256": sha256_file(codec_gguf),
            "codec_bytes": codec_gguf.stat().st_size,
        },
        "n_phrases": len(rows),
        "load_s": render["first_phrase_wall_s"],
        "wall_s_total": render["wall_s_total"],
        "per_phrase": render["per_phrase"],
    }


# ---------------------------------------------------------------- reuse / adopt
def verify_existing(gen_meta: dict, audio_dir: Path, rows, base_gguf: Path, codec_gguf: Path) -> None:
    """--skip-render: prove the existing audio belongs to THIS variant config."""
    wav_ids = {w.stem for w in audio_dir.glob("*.wav")}
    expected = {r["id"] for r in rows}
    missing, extra = expected - wav_ids, wav_ids - expected
    if missing or extra:
        die(f"--skip-render: wav set mismatch in {audio_dir}: missing={sorted(missing)} extra={sorted(extra)}")
    pp = {p["id"]: p for p in gen_meta.get("per_phrase", [])}
    for i, r in enumerate(rows):
        want_seed = gen_meta["seed"] * 1000 + i
        if pp.get(r["id"], {}).get("seed") != want_seed:
            die(f"--skip-render: seed mismatch for {r['id']}: {pp.get(r['id'], {}).get('seed')!r} != {want_seed}")
    for r in rows:
        p = pp.get(r["id"], {})
        wav = audio_dir / f"{r['id']}.wav"
        disk = sha256_file(wav)
        if p.get("wav_sha256") != disk:
            die(f"--skip-render: wav_sha256 mismatch for {r['id']}: meta {p.get('wav_sha256')} != disk {disk}")
    m = gen_meta.get("model") or {}
    if m.get("base_sha256") and m["base_sha256"] != sha256_file(base_gguf):
        die(f"--skip-render: base GGUF sha {m['base_sha256']} != current {sha256_file(base_gguf)} "
            "— the audio was rendered with a different artifact")
    if m.get("codec_sha256") and m["codec_sha256"] != sha256_file(codec_gguf):
        die(f"--skip-render: codec GGUF sha mismatch — the audio was rendered with a different codec")


def adopt_wavs(src_dir: Path, audio_dir: Path, rows, phrases_path: Path, variant: str) -> dict:
    """Copy pre-existing reference wavs into eval/audio/<variant>/ with a provenance meta."""
    import numpy as np
    import soundfile as sf

    src_meta_path = src_dir / "generation_meta.json"
    if not src_meta_path.is_file():
        die(f"--adopt-wavs: {src_meta_path} missing — the source dir must carry its generation meta")
    src_meta = json.loads(src_meta_path.read_text(encoding="utf-8"))
    src_pp = {p["id"]: p for p in src_meta.get("per_phrase", [])}

    audio_dir.mkdir(parents=True, exist_ok=True)
    per_phrase = []
    for r in rows:
        src_wav = src_dir / f"{r['id']}.wav"
        if not src_wav.is_file():
            die(f"--adopt-wavs: {src_wav} missing")
        dst_wav = audio_dir / f"{r['id']}.wav"
        shutil.copyfile(src_wav, dst_wav)
        audio, sr = sf.read(str(dst_wav), dtype="float32")
        audio = np.asarray(audio, dtype="float64").reshape(-1)
        dur = audio.size / sr
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        sp = src_pp.get(r["id"], {})
        flags = sanity_flags(audio, sr, r["text"])
        if sp.get("flags") and sorted(sp["flags"]) != sorted(flags):
            print(f"[warn] {r['id']}: source flags {sp['flags']} != recomputed {flags}")
        per_phrase.append(dict(
            id=r["id"], seed=sp.get("seed"), seconds_audio=round(dur, 4), rms=round(rms, 6),
            peak=round(peak, 6), wall_s=sp.get("wall_s"),
            wav_sha256=sha256_file(dst_wav), wav_bytes=dst_wav.stat().st_size, flags=flags))

    gen_meta = {
        "phrases": str(phrases_path),
        "phrases_sha256": hashlib.sha256(phrases_path.read_bytes()).hexdigest(),
        "instruct": src_meta.get("instruct"),
        "language": (src_meta.get("params") or {}).get("language"),
        "seed": src_meta.get("seed"),
        "params": src_meta.get("params"),
        "renderer": {
            "kind": "PyTorch reference audio, adopted (not rendered by this script)",
            "adopted_from": str(src_dir.resolve()),
            "source_meta": str(src_meta_path.resolve()),
            "source_meta_sha256": sha256_file(src_meta_path),
            "source_model": src_meta.get("model"),
            "source_model_sha256": src_meta.get("model_sha256"),
        },
        "n_phrases": len(rows),
        "load_s": src_meta.get("load_s"),
        "wall_s_total": src_meta.get("wall_s_total"),
        "per_phrase": per_phrase,
        "variant": variant,
    }
    return gen_meta


# ---------------------------------------------------------------- WER / SIM stages (run_eval mirrors)
def stage_wer(phrases_path: Path, audio_dir: Path, results_dir: Path, variant: str, limit: int):
    wer_json = results_dir / f"{variant}.wer.json"
    log_path = results_dir / "logs" / f"{variant}.wer.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if wer_json.exists():
        wer_json.unlink()  # a stale wer.json must never survive a failed run
    cmd = [str(PROJECT_PYTHON), str(ROOT / "eval" / "wer.py"),
           "--phrases", str(phrases_path), "--audio-dir", str(audio_dir),
           "--out", str(wer_json), "--variant", variant]
    if limit > 0:
        cmd += ["--limit", str(limit)]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    wall = time.time() - t0
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"$ {' '.join(cmd)}\n\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}\n")
    sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        die(f"WER stage failed (exit {proc.returncode}); see {log_path} — no results written")
    return json.loads(wer_json.read_text(encoding="utf-8")), wall


def stage_sim(audio_dir: Path, variant: str, phrases_path: Path, device: str, limit: int):
    from eval.speaker_sim import compute

    t0 = time.time()
    try:
        result = compute(audio_dir=str(audio_dir), variant=variant, device=device,
                         phrases=str(phrases_path), limit=limit)
    except SystemExit:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        die(f"SIM stage failed: {type(e).__name__}: {e} — no results written")
    return result, time.time() - t0


def wer_verdict(wer: dict) -> str:
    """WER is a veto, not a ranker: pass iff pooled <= 3% AND no phrase > 50% (run_eval rule)."""
    worst = max(p["wer_pct"] for p in wer["per_phrase"])
    return "pass" if (wer["wer_pct"] <= 3.0 and worst <= 50.0) else "fail"


def update_gguf_index(results_dir: Path, merged: dict) -> None:
    """Small index for the GGUF family only; eval/results/index.json is NEVER touched here."""
    index_path = results_dir / "gguf_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else []
    wer = merged.get("wer") or {}
    sim = merged.get("sim") or {}
    entry = {
        "variant": merged["variant"],
        "created": merged["created"],
        "instruct": merged["instruct"],
        "steps": (merged.get("generation", {}).get("params") or {}).get("steps"),
        "seed": merged["seed"],
        "n_phrases": merged.get("n_phrases"),
        "base_gguf": (merged.get("model") or {}).get("base_gguf"),
        "base_sha256": (merged.get("model") or {}).get("base_sha256"),
        "codec_gguf": (merged.get("model") or {}).get("codec_gguf"),
        "codec_sha256": (merged.get("model") or {}).get("codec_sha256"),
        "runtime_commit": (merged.get("generation", {}).get("renderer") or {}).get("runtime_commit"),
        "wer_pct": wer.get("wer_pct"),
        "wer_verdict": merged.get("wer_verdict"),
        "sim_best_mean": sim.get("sim_best_mean"),
        "sim_best_std": sim.get("sim_best_std"),
        "sim_centroid_mean": sim.get("sim_centroid_mean"),
        "flags": merged.get("flags", []),
    }
    index = [e for e in index if e.get("variant") != merged["variant"]]
    index.append(entry)
    index.sort(key=lambda e: e["variant"])
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--base-gguf", default=None, help="LLM GGUF (required unless --adopt-wavs)")
    ap.add_argument("--codec-gguf", default=None, help="tokenizer GGUF, F32 (required unless --adopt-wavs)")
    ap.add_argument("--tts-bin", default=str(DEFAULT_TTS_BIN))
    ap.add_argument("--phrases", default=str(DEFAULT_PHRASES))
    ap.add_argument("--out-dir", default=str(ROOT / "eval" / "audio"))
    ap.add_argument("--results-dir", default=str(ROOT / "eval" / "results"))
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1234, help="seed base; per-phrase seed = seed*1000+i")
    ap.add_argument("--lang", default="ru")
    ap.add_argument("--instruct", default="mita")
    ap.add_argument("--device", default="Vulkan0", help="omnivoice-tts.exe compute device (ggml)")
    ap.add_argument("--torch-device", default="cuda:0",
                    help="torch device for the SIM stage (eval.speaker_sim), NOT the CLI device")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing non-empty audio dir / results JSON")
    ap.add_argument("--skip-render", action="store_true",
                    help="reuse existing verified audio (wav set, phrase sha, seeds, wav shas, artifact shas)")
    ap.add_argument("--adopt-wavs", default=None,
                    help="score pre-existing reference audio: copy <dir>/*.wav into the variant dir "
                         "with a provenance meta, then run WER+SIM (no GGUF args needed)")
    ap.add_argument("--skip-wer", action="store_true")
    ap.add_argument("--skip-sim", action="store_true")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    variant = args.variant
    phrases_path = Path(args.phrases)
    audio_dir = Path(args.out_dir) / variant
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{variant}.json"

    check_frozen_phrases(phrases_path)
    rows = read_phrases(phrases_path, args.limit)
    if not rows:
        die("no phrases read")

    if args.adopt_wavs:
        if args.skip_render:
            die("--adopt-wavs and --skip-render are mutually exclusive")
        src_dir = Path(args.adopt_wavs)
        if audio_dir.exists() and any(audio_dir.iterdir()) and not args.force:
            die(f"{audio_dir} is non-empty (pass --force)")
        if audio_dir.exists():
            shutil.rmtree(audio_dir)
        print(f"=== variant {variant} | ADOPT reference wavs from {src_dir} ===")
        gen_meta = adopt_wavs(src_dir, audio_dir, rows, phrases_path, variant)
        (audio_dir / "generation_meta.json").write_text(
            json.dumps(gen_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        render_s = 0.0
    else:
        if not args.base_gguf or not args.codec_gguf:
            die("--base-gguf and --codec-gguf are required (or use --adopt-wavs)")
        base_gguf, codec_gguf = Path(args.base_gguf), Path(args.codec_gguf)
        for p in (base_gguf, codec_gguf):
            if not p.is_file():
                die(f"missing GGUF: {p}")
        tts_bin = Path(args.tts_bin)
        if not tts_bin.is_file():
            die(f"tts binary not found: {tts_bin} (build vendor/omnivoice.cpp first)")

        print(f"=== variant {variant} | base={base_gguf.name} | codec={codec_gguf.name} | "
              f"steps={args.steps} seed={args.seed} device={args.device} ===")
        if args.skip_render:
            meta_path = audio_dir / "generation_meta.json"
            if not meta_path.is_file():
                die(f"--skip-render: {meta_path} missing")
            gen_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if gen_meta.get("phrases_sha256") != hashlib.sha256(phrases_path.read_bytes()).hexdigest():
                die("--skip-render: phrases_sha256 mismatch (frozen set drifted?)")
            verify_existing(gen_meta, audio_dir, rows, base_gguf, codec_gguf)
            print(f"[reuse] verified {audio_dir}: {len(gen_meta['per_phrase'])} wavs "
                  "(wav set, phrase sha, seeds, wav shas, artifact shas)")
            render_s = 0.0
        else:
            if audio_dir.exists() and any(audio_dir.iterdir()) and not args.force:
                die(f"{audio_dir} is non-empty (pass --force)")
            if audio_dir.exists():
                shutil.rmtree(audio_dir)
            render = render_variant(rows, tts_bin, base_gguf, codec_gguf, audio_dir,
                                    args.steps, args.seed, args.lang, args.instruct,
                                    args.device, results_dir / "logs" / f"{variant}.render.log")
            gen_meta = build_gen_meta(rows, phrases_path, base_gguf, codec_gguf, tts_bin,
                                      args.device, render)
            (audio_dir / "generation_meta.json").write_text(
                json.dumps(gen_meta, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8", newline="\n")
            render_s = gen_meta["wall_s_total"]

    # ---- metrics -------------------------------------------------------------
    if args.skip_wer:
        wer, wer_s = None, 0.0
        print("[skip] WER")
    else:
        wer, wer_s = stage_wer(phrases_path, audio_dir, results_dir, variant, args.limit)
    if args.skip_sim:
        sim, sim_s = None, 0.0
        print("[skip] SIM")
    else:
        sim, sim_s = stage_sim(audio_dir, variant, phrases_path, args.torch_device, args.limit)

    flags = [f"{p['id']}:{','.join(p['flags'])}" for p in gen_meta["per_phrase"] if p["flags"]]
    merged = {
        "variant": variant,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "instruct": gen_meta.get("instruct"),
        "model": gen_meta.get("model"),  # GGUF artifact identity (paths + sha256) or adopted provenance
        "seed": gen_meta.get("seed"),
        "limit": args.limit if args.limit > 0 else None,
        "n_phrases": len(gen_meta["per_phrase"]),
        "phrases_sha256": gen_meta["phrases_sha256"],
        "generation": gen_meta,
        "reused_audio": bool(args.skip_render or args.adopt_wavs),
        "flags": flags,
        "wall_s": {"render": round(render_s, 2), "wer": round(wer_s, 2), "sim": round(sim_s, 2)},
    }
    if wer is not None:
        merged["wer"] = wer
        merged["wer_verdict"] = wer_verdict(wer)
    if sim is not None:
        merged["sim"] = sim
    if out_path.exists() and not args.force:
        die(f"{out_path} exists (pass --force to overwrite)")
    out_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8", newline="\n")
    update_gguf_index(results_dir, merged)
    print(f"\nmerged -> {out_path}")
    print(f"wall: render {render_s:.1f}s, wer {wer_s:.1f}s, sim {sim_s:.1f}s")
    if wer is not None:
        print(f"WER {wer['wer_pct']:.2f}% -> {merged['wer_verdict']}")
    if sim is not None:
        print(f"sim_best {sim['sim_best_mean']:.6f} ± {sim['sim_best_std']:.6f} | "
              f"sim_centroid {sim['sim_centroid_mean']:.6f}")


if __name__ == "__main__":
    main()