r"""Sanity checks for cloned emotion WAVs (two modes, two venvs).

ASR mode (project venv, faster-whisper, no torch):

    .venv/Scripts/python.exe -m mita.expressive.clone_refs_sanity asr \
        --audio-dir artifacts/inputs/expressive/clone_refs/fish_p001/t01/audio \
        --text "Ну и куда это ты собрался?" \
        --out artifacts/inputs/expressive/clone_refs/fish_p001/t01/asr_sanity.json

    .venv/Scripts/python.exe mita/expressive/clone_refs_sanity.py asr ...

Prosody mode (vendor venv, librosa):

    vendor/OmniVoice/.venv/Scripts/python.exe -m mita.expressive.clone_refs_sanity prosody \
        --audio-dir artifacts/inputs/expressive/clone_refs/fish_p001/t01/audio \
        --out artifacts/inputs/expressive/clone_refs/fish_p001/t01/prosody_sanity.json

    vendor/OmniVoice/.venv/Scripts/python.exe mita/expressive/clone_refs_sanity.py prosody ...

ASR reuses ``normalize`` / ``word_levenshtein`` and the large-v3 decode settings from
``mita/eval/wer.py`` with the same WAV-per-emotion layout as the emotion-ref sanity files.
"""

import argparse
import json
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # pyright: ignore[reportAttributeAccessIssue]

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

EMOTIONS = ["neutral", "happy", "sad", "angry", "playful", "whisper", "nervous", "ominous"]


def run_asr(audio_dir: Path, text: str, out: Path) -> None:
    from mita.eval.wer import BEAM_SIZE, LANGUAGE, MODEL_NAME, load_asr, normalize, word_levenshtein

    t0 = time.time()
    model, device, compute = load_asr()
    print(f"ASR: {MODEL_NAME} on {device}/{compute} (loaded in {time.time() - t0:.1f}s)", flush=True)

    rows = []
    tot_S = tot_D = tot_I = tot_ref = 0
    for emotion in EMOTIONS:
        wav = audio_dir / f"{emotion}.wav"
        if not wav.is_file():
            sys.exit(f"missing audio: {wav}")
        segments, info = model.transcribe(
            str(wav),
            language=LANGUAGE,
            beam_size=BEAM_SIZE,
            temperature=0,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        hyp_raw = "".join(seg.text for seg in segments).strip()
        ref_n = normalize(text)
        hyp_n = normalize(hyp_raw)
        S, D, ins = word_levenshtein(ref_n.split(), hyp_n.split())
        ref_words = len(ref_n.split())
        row = {
            "emotion": emotion,
            "hyp": hyp_n,
            "wer_pct": round(100.0 * (S + D + ins) / ref_words, 2) if ref_words else 0.0,
            "S": S,
            "D": D,
            "I": ins,
            "ref_words": ref_words,
            "duration_s": round(float(info.duration), 3),
        }
        rows.append(row)
        tot_S += S
        tot_D += D
        tot_I += ins
        tot_ref += ref_words
        print(
            f"{emotion:<8} S={S} D={D} I={ins}  wer {row['wer_pct']:.1f}%  "
            f"hyp «{hyp_raw}»",
            flush=True,
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    agg = round(100.0 * (tot_S + tot_D + tot_I) / tot_ref, 2) if tot_ref else 0.0
    print(f"AGGREGATE: WER {agg:.2f}% (S={tot_S} D={tot_D} I={tot_I}) / ref_words={tot_ref}")
    print(f"json -> {out}")


def run_prosody(audio_dir: Path, out: Path) -> None:
    import librosa
    import numpy as np

    rows = []
    for emotion in EMOTIONS:
        wav = audio_dir / f"{emotion}.wav"
        if not wav.is_file():
            sys.exit(f"missing audio: {wav}")
        y, sr = librosa.load(str(wav), sr=None, mono=True)
        dur = y.shape[-1] / sr
        rms = float(np.sqrt(np.mean(np.square(y)))) if y.size else 0.0
        rms_db = round(20.0 * float(np.log10(rms)), 2) if rms > 0 else None
        f0, voiced_flag, voiced_prob = librosa.pyin(y, fmin=60, fmax=500, sr=sr)
        f0v = f0[np.isfinite(f0)]
        if f0v.size:
            p10, p50, p90 = (float(v) for v in np.percentile(f0v, [10, 50, 90]))
            row_f0 = {
                "f0_median_hz": round(p50, 1),
                "f0_p10_hz": round(p10, 1),
                "f0_p90_hz": round(p90, 1),
                "f0_range_st": round(12.0 * float(np.log2(p90 / p10)), 1) if p10 > 0 else None,
            }
        else:
            row_f0 = {
                "f0_median_hz": None,
                "f0_p10_hz": None,
                "f0_p90_hz": None,
                "f0_range_st": None,
            }
        row = {
            "emotion": emotion,
            "duration_s": round(float(dur), 3),
            "rms_db": rms_db,
            **row_f0,
        }
        rows.append(row)
        print(
            f"{emotion:<8} dur {row['duration_s']:.2f}s  rms {row['rms_db']} dB  "
            f"f0 {row['f0_median_hz']} Hz [{row['f0_p10_hz']}..{row['f0_p90_hz']}]  "
            f"range {row['f0_range_st']} st",
            flush=True,
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"json -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    p_asr = sub.add_parser("asr", help="faster-whisper large-v3 sanity (project venv)")
    p_asr.add_argument("--audio-dir", type=Path, required=True)
    p_asr.add_argument("--text", required=True)
    p_asr.add_argument("--out", type=Path, required=True)

    p_pro = sub.add_parser("prosody", help="librosa duration/rms/f0 sanity (vendor venv)")
    p_pro.add_argument("--audio-dir", type=Path, required=True)
    p_pro.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    if args.mode == "asr":
        run_asr(args.audio_dir, args.text, args.out)
    else:
        run_prosody(args.audio_dir, args.out)


if __name__ == "__main__":
    main()
