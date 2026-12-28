r"""Qualify omnivoice.cpp GGUF variants on the 20 frozen eval phrases (WER + SIM).

Usage (vendor venv): python mita/eval/eval_gguf.py --variant gguf_q8_0 --base-gguf <base.gguf> --codec-gguf <codec.gguf>
Defaults to the CUDA package binary of the current release build and --device CUDA0; a missing
default CUDA binary fails loudly (pass --tts-bin/--device explicitly for another backend/package).
Also: --skip-render (reuse verified audio) or --adopt-wavs <dir>; failed WER/SIM stages are fatal.
"""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # pyright: ignore[reportAttributeAccessIssue]

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mita import paths  # noqa: E402
from mita.eval import eval_guard  # noqa: E402
from mita.eval import identity as eval_identity

ROOT = paths.repo_root()
sys.path.insert(0, str(ROOT))

PROJECT_PYTHON = paths.venv_root() / "Scripts" / "python.exe"
DEFAULT_DEVICE = "CUDA0"
EXE_SUFFIX = ".exe" if sys.platform == "win32" else ""
DEFAULT_PHRASES = paths.eval_root() / "phrases.jsonl"
FROZEN = paths.eval_root() / "frozen.json"

from mita.runtime.generate import sanity_flags  # noqa: E402


def die(msg: str) -> None:
    print(f"ABORT: {msg}", file=sys.stderr)
    sys.exit(1)


def package_platform_name() -> str:
    plat = {"win32": "windows", "linux": "linux", "darwin": "macos"}.get(sys.platform, sys.platform)
    machine = platform.machine().lower()
    arch = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(machine, machine)
    return f"{plat}-{arch}"


def default_tts_bin() -> Path | None:
    """Default CUDA omnivoice-tts binary inside the current release build package."""
    try:
        package_dir = paths.current_package_dir()
    except paths.ReleasePointerError:
        return None
    return package_dir / package_platform_name() / "cuda" / f"omnivoice-tts{EXE_SUFFIX}"


def resolve_tts_bin(explicit: str | None) -> Path:
    """Resolve explicit or default CUDA tts binary; fail loudly when missing (no Vulkan/CPU fallback)."""
    if explicit is None:
        default = default_tts_bin()
        if default is None:
            die(
                "no default CUDA tts binary: release pointer is missing or invalid "
                f"({paths.current_release_path()}) — pass --tts-bin <path> and --device <device> explicitly"
            )
        explicit = str(default)
    tts_bin = Path(explicit)
    if not tts_bin.is_file():
        expected_default = default_tts_bin()
        if expected_default is not None and tts_bin == expected_default:
            die(
                f"default CUDA tts binary not found: {tts_bin} — "
                "build/package the CUDA binary (python -m mita.build.build_omnivoice_cpp --cuda "
                "--package artifacts/models/<new-build-id>/build/<platform>-<arch>/cuda) "
                "or pass --tts-bin <path> and --device <device> explicitly"
            )
        die(f"tts binary not found: {tts_bin} — pass --tts-bin <path> and --device <device> explicitly")
    return tts_bin


def device_backend(device: str) -> str:
    return device.rstrip("0123456789").strip().lower() or "unknown"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def read_phrases(path: Path, limit: int):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit > 0:
        rows = rows[:limit]
    for i, row in enumerate(rows):
        row["_index"] = i
        assert "id" in row and "text" in row, f"phrase row missing id/text: {row}"
    return rows


def check_frozen_phrases(phrases_path: Path) -> None:
    """Refuse phrases that drifted from the frozen set (same guard as wer.py)."""
    if not FROZEN.is_file():
        return
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    sha = hashlib.sha256(phrases_path.read_bytes()).hexdigest()
    if sha != frozen.get("phrases_sha256"):
        die(f"phrases file drifted from the frozen set: {sha} != {frozen.get('phrases_sha256')}")


def runtime_info(tts_bin: Path) -> dict:
    """Binary path/sha256 + git commit + version line (read-only)."""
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
        "renderer": {
            "kind": "omnivoice.cpp CLI (one process per phrase)",
            "backend": device_backend(device),
            "device": device,
            **rt,
        },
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


def verify_existing(gen_meta: dict, audio_dir: Path, rows, base_gguf: Path, codec_gguf: Path) -> None:
    """--skip-render: verify existing audio matches this variant's artifacts and seeds."""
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
        die("--skip-render: codec GGUF sha mismatch — the audio was rendered with a different codec")


def adopt_wavs(src_dir: Path, audio_dir: Path, rows, phrases_path: Path, variant: str) -> dict:
    """Adopt pre-existing reference wavs into artifacts/runs/eval/audio/<variant>/ with provenance meta."""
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


def stage_wer(phrases_path: Path, audio_dir: Path, results_dir: Path, variant: str, limit: int):
    wer_json = results_dir / f"{variant}.wer.json"
    log_path = results_dir / "logs" / f"{variant}.wer.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if wer_json.exists():
        wer_json.unlink()  # no stale wer.json may survive a failed run
    cmd = [str(PROJECT_PYTHON), str(paths.repo_root() / "mita" / "eval" / "wer.py"),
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
    from mita.eval.speaker_sim import compute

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
    """WER is a veto: pass iff pooled <= 3% AND no phrase > 50% (same as run_eval)."""
    worst = max(p["wer_pct"] for p in wer["per_phrase"])
    return "pass" if (wer["wer_pct"] <= 3.0 and worst <= 50.0) else "fail"


def update_gguf_index(results_dir: Path, merged: dict) -> None:
    """GGUF-only index; artifacts/runs/eval/results/index.json is never touched here."""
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


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--base-gguf", default=None, help="LLM GGUF (required unless --adopt-wavs)")
    ap.add_argument("--codec-gguf", default=None, help="tokenizer GGUF, F32 (required unless --adopt-wavs)")
    default_bin = default_tts_bin()
    ap.add_argument(
        "--tts-bin",
        default=str(default_bin) if default_bin is not None else None,
        help="omnivoice-tts binary (default: CUDA package binary under the current release build; "
             "pass --tts-bin and --device explicitly to use another backend/package)",
    )
    ap.add_argument("--phrases", default=str(DEFAULT_PHRASES))
    ap.add_argument("--out-dir", default=str(paths.eval_outputs_root() / "audio"))
    ap.add_argument("--results-dir", default=str(paths.eval_outputs_root() / "results"))
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1234, help="seed base; per-phrase seed = seed*1000+i")
    ap.add_argument("--lang", default="ru")
    ap.add_argument("--instruct", default="mita")
    ap.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help="omnivoice-tts compute device (ggml; default CUDA0 for the CUDA package; "
             "pass Vulkan0/CPU explicitly only if intended)",
    )
    ap.add_argument("--torch-device", default="cuda:0",
                    help="torch device for the SIM stage (mita.eval.speaker_sim), NOT the CLI device")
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
    try:
        variant = eval_guard.validate_variant(args.variant)
    except ValueError as e:
        die(str(e))
    phrases_path = Path(args.phrases)
    try:
        out_dir = eval_guard.ensure_writable(Path(args.out_dir), label="--out-dir")
        results_dir = eval_guard.ensure_writable(Path(args.results_dir), label="--results-dir")
        audio_dir = eval_guard.ensure_within(out_dir, out_dir / variant, label="audio dir")
        eval_guard.ensure_writable(audio_dir, label="audio dir")
        derived = {
            "result JSON": results_dir / f"{variant}.json",
            "WER JSON": results_dir / f"{variant}.wer.json",
            "WER log": results_dir / "logs" / f"{variant}.wer.log",
            "render log": results_dir / "logs" / f"{variant}.render.log",
            "gguf index": results_dir / "gguf_index.json",
        }
        for label, path in derived.items():
            eval_guard.ensure_within(results_dir, path, label=label)
            eval_guard.ensure_writable(path, label=label)
    except eval_guard.EvalPathError as e:
        die(str(e))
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
        tts_bin = resolve_tts_bin(args.tts_bin)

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

    try:
        evaluation_identity = eval_identity.resolve_evaluation_identity(
            gen_meta,
            allow_missing_fingerprints=bool(args.skip_render or args.adopt_wavs),
        )
    except eval_identity.IdentityError as exc:
        die(f"evaluation identity failed: {exc} — no results written")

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
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "instruct": gen_meta.get("instruct"),
        "model": gen_meta.get("model"),  # GGUF paths + sha256, or adopted provenance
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
    if evaluation_identity is not None:
        merged["evaluation_identity"] = evaluation_identity
    records = {"result": out_path.name, "index": "gguf_index.json"}
    if wer is not None:
        records["wer"] = f"{variant}.wer.json"
    if sim is not None:
        records["sim"] = out_path.name
    if not (args.skip_render or args.adopt_wavs):
        records["render_log"] = f"logs/{variant}.render.log"
    merged["records"] = records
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