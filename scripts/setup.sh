#!/usr/bin/env bash
# ============================================================================
#  omnivoice-lora - install / repair Python environments (bash)
#
#  For Git Bash / MSYS2 on Windows (the venvs are Windows venvs, so the
#  interpreters are Scripts/python.exe). Run from anywhere:
#  bash scripts/setup.sh
#
#  Two separate venvs (never mix them):
#    .venv                          Python 3.12, faster-whisper only, NO torch
#                                   (managed by root pyproject.toml + uv.lock)
#    vendor/OmniVoice/.venv         Python 3.12, torch 2.8.0+cu128, omnivoice, peft
#                                   (managed by vendor/OmniVoice/uv.lock)
#
#  Idempotent. If a venv is detected as stale (project folder moved/renamed),
#  it is deleted and rebuilt - the only reliable way to refresh the console
#  script shims and the editable install. Both root and vendor packages come
#  from committed uv.lock files; --locked fails loudly on drift.
# ============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! command -v uv >/dev/null 2>&1; then
    echo "[ERROR] uv not found on PATH." >&2
    echo "        Install it first: https://docs.astral.sh/uv/" >&2
    exit 1
fi

if [ ! -f pyproject.toml ] || [ ! -f uv.lock ]; then
    echo "[ERROR] root pyproject.toml or uv.lock is missing." >&2
    echo "        Run 'uv lock' in the project root and retry." >&2
    exit 1
fi

if [ ! -f vendor/OmniVoice/pyproject.toml ]; then
    echo "[ERROR] vendor/OmniVoice is missing or incomplete." >&2
    echo "        This script does not clone it." >&2
    exit 1
fi

command -v ffmpeg >/dev/null 2>&1 || \
    echo "[WARN] ffmpeg not found on PATH - needed only for data extraction."

VENV_PY=.venv/Scripts/python.exe
VENDOR_PY=vendor/OmniVoice/.venv/Scripts/python.exe

# --- stale detection must run BEFORE uv sync touches activate.bat ----------
STALE=0
if [ -f "$VENV_PY" ]; then
    "$VENV_PY" -c "import pathlib,sys; t=(pathlib.Path(sys.prefix)/'Scripts'/'activate.bat').read_text('utf-8',errors='ignore'); sys.exit(0 if sys.prefix.lower() in t.lower() else 1)" || STALE=1
fi
VSTALE=0
if [ -f "$VENDOR_PY" ]; then
    # Functional probe: a stale venv cannot run its own console scripts.
    vendor/OmniVoice/.venv/Scripts/accelerate.exe --help >/dev/null 2>&1 || VSTALE=1
fi

echo "=== [1/3] project venv (.venv): STT / WER ==============================="
if [ "$STALE" -eq 1 ]; then
    echo "[WARN] .venv belongs to another path - rebuilding it."
    rm -rf .venv
    if [ -d .venv ]; then
        echo "[ERROR] could not delete .venv - close any running Python and retry." >&2
        exit 1
    fi
fi
# Dependencies (faster-whisper, num2words, huggingface-hub, numpy and the
# CUDA 12 runtime DLLs for CTranslate2) are declared in pyproject.toml and
# pinned with their transitive closure in uv.lock. --locked refuses to
# re-resolve if the two drift apart.
uv sync --locked --python 3.12

echo "=== [2/3] vendor venv (vendor/OmniVoice/.venv): torch + omnivoice ======"
if [ "$VSTALE" -eq 1 ]; then
    echo "[WARN] vendor/OmniVoice/.venv belongs to another path - rebuilding it."
    rm -rf vendor/OmniVoice/.venv
    if [ -d vendor/OmniVoice/.venv ]; then
        echo "[ERROR] could not delete vendor/OmniVoice/.venv - close any running Python and retry." >&2
        exit 1
    fi
fi
(
    cd vendor/OmniVoice
    # uv.lock is committed and pinned to the verified set (peft 0.21.3);
    # --locked fails loudly instead of silently re-resolving and upgrading.
    uv sync --locked --python 3.12 --extra lora --inexact
)

# s3prl is NOT in uv.lock and must stay pinned; --no-deps keeps it from
# dragging in a second torch/numpy.
uv pip install --python "$VENDOR_PY" --no-deps s3prl==0.4.18

echo "=== [3/3] verify ======================================================="
"$VENDOR_PY" -c "import torch; assert '+cu128' in torch.__version__, 'torch is not cu128: ' + torch.__version__; assert torch.cuda.is_available(), 'CUDA is not available'; print('torch ok:', torch.__version__)"
"$VENDOR_PY" -c "import importlib.metadata as m, torchaudio, accelerate, peft, transformers, omnivoice; from s3prl.upstream.wavlm.expert import UpstreamExpert; print('vendor venv ok: omnivoice', m.version('omnivoice'), '| peft', m.version('peft'), '| accelerate', m.version('accelerate'))"
vendor/OmniVoice/.venv/Scripts/accelerate.exe --help >/dev/null 2>&1 || {
    echo "[ERROR] accelerate.exe does not run - the venv shims are broken." >&2
    exit 1
}
vendor/OmniVoice/.venv/Scripts/omnivoice-infer.exe --help >/dev/null 2>&1 || {
    echo "[ERROR] omnivoice-infer.exe does not run - the venv shims are broken." >&2
    exit 1
}

"$VENV_PY" -c "import importlib.metadata as m, importlib.util, faster_whisper, num2words, huggingface_hub, ctranslate2; assert importlib.util.find_spec('torch') is None, 'torch leaked into .venv'; print('project venv ok: faster-whisper', m.version('faster-whisper'), '| ctranslate2', m.version('ctranslate2'), '| huggingface-hub', m.version('huggingface-hub'))"
"$VENV_PY" -c "import pathlib, sys; b = pathlib.Path(sys.prefix)/'Lib'/'site-packages'/'nvidia'; need = ['cublas/bin/cublas64_12.dll', 'cudnn/bin/cudnn64_9.dll', 'cuda_runtime/bin/cudart64_12.dll', 'cuda_nvrtc/bin/nvrtc64_120_0.dll']; miss = [p for p in need if not (b/p).is_file()]; print('cuda dlls ok' if not miss else 'missing CUDA DLLs: ' + ', '.join(miss)); sys.exit(1 if miss else 0)"

echo
echo "Done. Both environments are ready."
