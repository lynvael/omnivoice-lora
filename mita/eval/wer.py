"""Intelligibility (WER) for a rendered variant — runs under the PROJECT venv (no torch).

Usage: python mita/eval/wer.py --phrases eval/phrases.jsonl --audio-dir <dir> --out <json> --variant <name>
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mita import paths  # noqa: E402
from mita.eval import eval_guard  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # pyright: ignore[reportAttributeAccessIssue]

def _num2words_version() -> str | None:
    try:
        return version("num2words")
    except PackageNotFoundError:
        return None


# num2words is imported lazily in normalize(); wer.py stays importable in envs without it
# (e.g. the vendor venv where run_eval imports the CUDA env helpers from this module).
NUM2WORDS_VERSION = _num2words_version()


def _faster_whisper_version() -> str | None:
    try:
        return version("faster-whisper")
    except PackageNotFoundError:
        try:
            import faster_whisper
        except Exception:
            return None
        value = getattr(faster_whisper, "__version__", None)
        return value if isinstance(value, str) and value else None


FASTER_WHISPER_VERSION = _faster_whisper_version()

ROOT = paths.repo_root()

MODEL_NAME = "large-v3"
LANGUAGE = "ru"
BEAM_SIZE = 5
PROBE = None  # built lazily in load_asr

def configure_windows_cuda_dlls(
    platform_name: str | None = None,
    venv_root: Path | None = None,
    env: dict[str, str] | None = None,
) -> list[Path]:
    """Windows-only ctranslate2 CUDA DLL PATH workaround; POSIX uses the system loader."""
    platform_name = sys.platform if platform_name is None else platform_name
    if platform_name != "win32":
        return []
    root = paths.venv_root() if venv_root is None else Path(venv_root)
    environ = os.environ if env is None else env
    added: list[Path] = []
    for pkg in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc"):
        d = root / "Lib" / "site-packages" / "nvidia" / pkg / "bin"
        if d.is_dir():
            environ["PATH"] = str(d) + os.pathsep + environ.get("PATH", "")
            added.append(d)
    return added


_POSIX_CUDA_PRELOAD_NAMES = (
    "libcublasLt.so.12",
    "libcublas.so.12",
    "libcudart.so.12",
    "libcudnn.so.9",
    "libnvrtc.so.12",
)
_PRELOADED_HANDLES: list[object] = []


def posix_cuda_lib_dirs(venv_root: Path | None = None, platform_name: str | None = None) -> list[Path]:
    """Existing ``<venv>/lib/python*/site-packages/nvidia/*/lib`` dirs (always empty on Windows)."""
    platform_name = sys.platform if platform_name is None else platform_name
    if platform_name == "win32":
        return []
    root = paths.venv_root() if venv_root is None else Path(venv_root)
    seen: set[str] = set()
    dirs: list[Path] = []
    for d in sorted(root.glob("lib/python*/site-packages/nvidia/*/lib")):
        if not d.is_dir():
            continue
        key = str(d.resolve())
        if key in seen:
            continue
        seen.add(key)
        dirs.append(d)
    return dirs


def with_posix_cuda_libs_env(
    env: dict[str, str] | None = None,
    venv_root: Path | None = None,
    platform_name: str | None = None,
) -> dict[str, str]:
    """Return a copy of ``env`` with pip nvidia ``*/lib`` dirs prepended to ``LD_LIBRARY_PATH``.

    Intended to be passed to subprocesses so glibc reads the path at process start.
    Windows (no POSIX dirs) returns the env copy unchanged.
    """
    result = dict(os.environ if env is None else env)
    dirs = posix_cuda_lib_dirs(venv_root=venv_root, platform_name=platform_name)
    if not dirs:
        return result
    parts: list[str] = []
    seen: set[str] = set()
    for d in dirs:
        value = str(d)
        if value not in seen:
            seen.add(value)
            parts.append(value)
    existing = result.get("LD_LIBRARY_PATH", "")
    for part in existing.split(os.pathsep):
        if part and part not in seen:
            seen.add(part)
            parts.append(part)
    result["LD_LIBRARY_PATH"] = os.pathsep.join(parts)
    return result


def preload_posix_cuda_libs(
    venv_root: Path | None = None,
    platform_name: str | None = None,
    loader=None,
) -> list[str]:
    """Fallback for direct ``wer.py`` execution: dlopen pip CUDA libs RTLD_GLOBAL before ctranslate2.

    LD_LIBRARY_PATH cannot help once the process is running; this makes the libraries visible
    to ctranslate2's bare-soname dlopen calls. A failing load is an explicit error (no fallback).
    """
    platform_name = sys.platform if platform_name is None else platform_name
    if platform_name == "win32":
        return []
    dirs = posix_cuda_lib_dirs(venv_root=venv_root, platform_name=platform_name)
    if not dirs:
        return []
    if loader is None:
        import ctypes

        rtl_global = getattr(ctypes, "RTLD_GLOBAL", 0)

        def loader_default(path: Path):
            return ctypes.CDLL(str(path), mode=rtl_global)

        loader = loader_default
    loaded: list[str] = []
    for name in _POSIX_CUDA_PRELOAD_NAMES:
        path = next((d / name for d in dirs if (d / name).is_file()), None)
        if path is None:
            continue
        try:
            handle = loader(path)
        except Exception as exc:
            raise RuntimeError(f"CUDA library preload failed for {path}: {type(exc).__name__}: {exc}") from exc
        _PRELOADED_HANDLES.append(handle)
        loaded.append(str(path))
    return loaded


configure_windows_cuda_dlls()


def verify_frozen(phrases_path: Path, allow_drift: bool) -> None:
    """Refuse to run if the phrases file drifted from the frozen set."""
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


def normalize(text: str) -> str:
    """Normalise text identically on both sides; integer tokens verbalised (ru)."""
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = text.replace("ё", "е")
    text = re.sub(r"[^a-zа-я0-9]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    def verbalise(tok: str) -> str:
        if not re.fullmatch(r"\d+", tok):
            return tok
        import num2words

        return num2words.num2words(int(tok), lang="ru")

    text = " ".join(verbalise(t) for t in text.split())
    return re.sub(r"\s+", " ", text).strip()


def word_levenshtein(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Word-level Levenshtein DP with backtrace. Returns (S, D, I)."""
    m, n = len(ref), len(hyp)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        ri = ref[i - 1]
        for j in range(1, n + 1):
            if ri == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j - 1], dp[i - 1][j], dp[i][j - 1])
    i, j = m, n
    S = D = ins = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            S += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            D += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return S, D, ins


def load_asr():
    import numpy as np

    preload_posix_cuda_libs()
    from faster_whisper import WhisperModel

    global PROBE
    PROBE = np.zeros(1600, dtype=np.float32)  # 0.1 s silence @16 kHz
    try:
        model = WhisperModel(MODEL_NAME, device="cuda", compute_type="float16")
        list(model.transcribe(PROBE, language=LANGUAGE, beam_size=1)[0])  # force first GPU op
    except Exception as exc:
        raise RuntimeError(
            f"CUDA ASR init failed for faster-whisper {MODEL_NAME} (device=cuda, compute_type=float16): "
            f"{type(exc).__name__}: {exc}. CUDA is required; no CPU fallback is performed."
        ) from exc
    return model, "cuda", "float16"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phrases", required=True)
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default=None, help="variant name recorded in the JSON")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N phrases (same slice as generate.py)")
    ap.add_argument("--allow-drift", action="store_true", help="run even if phrases.jsonl drifted from the frozen set")
    args = ap.parse_args()

    try:
        out = eval_guard.ensure_writable(Path(args.out), label="--out")
    except eval_guard.EvalPathError as e:
        sys.exit(str(e))
    phrases_path = Path(args.phrases)
    audio_dir = Path(args.audio_dir)
    verify_frozen(phrases_path, args.allow_drift)

    rows = [json.loads(line) for line in phrases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    t0 = time.time()
    model, device, compute = load_asr()
    print(f"ASR: {MODEL_NAME} on {device}/{compute} (loaded in {time.time() - t0:.1f}s)")

    per_phrase = []
    tot_S = tot_D = tot_I = tot_ref = 0
    for row in rows:
        wav = audio_dir / f"{row['id']}.wav"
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
        ref_n = normalize(row["text_ref"])
        hyp_n = normalize(hyp_raw)
        S, D, ins = word_levenshtein(ref_n.split(), hyp_n.split())
        ref_words = len(ref_n.split())
        per_phrase.append(
            dict(
                id=row["id"],
                ref=ref_n,
                hyp=hyp_n,
                hyp_raw=hyp_raw,
                S=S,
                D=D,
                I=ins,
                ref_words=ref_words,
                wer_pct=round(100.0 * (S + D + ins) / ref_words, 2) if ref_words else 0.0,
                duration_s=round(float(info.duration), 3),
            )
        )
        tot_S += S
        tot_D += D
        tot_I += ins
        tot_ref += ref_words
        print(
            f"{row['id']}  ref_words={ref_words}  S={S} D={D} I={ins}  "
            f"wer {per_phrase[-1]['wer_pct']:.1f}%  hyp «{hyp_raw}»"
        )

    wer_pct = round(100.0 * (tot_S + tot_D + tot_I) / tot_ref, 2) if tot_ref else 0.0
    result = {
        "variant": args.variant or audio_dir.name,
        "phrases_sha256": hashlib.sha256(phrases_path.read_bytes()).hexdigest(),
        "asr": {
            "model": MODEL_NAME,
            "faster_whisper_version": FASTER_WHISPER_VERSION,
            "device": device,
            "compute_type": compute,
            "language": LANGUAGE,
            "beam_size": BEAM_SIZE,
            "temperature": 0,
            "vad_filter": False,
            "condition_on_previous_text": False,
        },
        "normalisation": {
            "scheme": (
                "NFKC, lowercase, ё->е, non-letter/digit->space, pure-integer tokens "
                "verbalised via num2words(lang=ru) on both sides"
            ),
            "num2words_version": NUM2WORDS_VERSION,
        },
        "wer_pct": wer_pct,
        "S": tot_S,
        "D": tot_D,
        "I": tot_I,
        "ref_words": tot_ref,
        "wall_s": round(time.time() - t0, 2),
        "per_phrase": per_phrase,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"AGGREGATE: WER {wer_pct:.2f}%  (S={tot_S} D={tot_D} I={tot_I}) / ref_words={tot_ref}")
    print(f"json -> {out}")


if __name__ == "__main__":
    main()
