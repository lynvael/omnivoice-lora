@echo off
REM ============================================================================
REM  omnivoice-lora - install / repair Python environments
REM
REM  Two separate venvs (never mix them):
REM    .venv                          Python 3.12, faster-whisper only, NO torch
REM    vendor\OmniVoice\.venv         Python 3.12, torch 2.8.0+cu128, omnivoice, peft
REM
REM  Idempotent. If a venv is detected as stale (project folder moved/renamed),
REM  it is deleted and rebuilt - the only reliable way to refresh the console
REM  script shims and the editable install.
REM ============================================================================
setlocal
cd /d "%~dp0"
if not exist "setup.cmd" (
    echo [ERROR] cannot cd to the project root: %~dp0
    exit /b 1
)

where uv >nul 2>nul
if errorlevel 1 (
    echo [ERROR] "uv" not found on PATH.
    echo         Install it first: https://docs.astral.sh/uv/
    exit /b 1
)

if not exist "vendor\OmniVoice\pyproject.toml" (
    echo [ERROR] vendor\OmniVoice is missing or incomplete.
    echo         This script does not clone it.
    exit /b 1
)

where ffmpeg >nul 2>nul
if errorlevel 1 echo [WARN] ffmpeg not found on PATH - needed only for data extraction.

set "VENV_PY=.venv\Scripts\python.exe"
set "VENDOR_PY=vendor\OmniVoice\.venv\Scripts\python.exe"

REM --- stale detection must run BEFORE uv venv rewrites activate.bat ---------
set "STALE=0"
if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import pathlib,sys; t=(pathlib.Path(sys.prefix)/'Scripts'/'activate.bat').read_text('utf-8',errors='ignore'); sys.exit(0 if sys.prefix.lower() in t.lower() else 1)" || set "STALE=1"
)
set "VSTALE=0"
if exist "%VENDOR_PY%" (
    REM Functional probe: a stale venv cannot run its own console scripts.
    vendor\OmniVoice\.venv\Scripts\accelerate.exe --help >nul 2>nul || set "VSTALE=1"
)

echo === [1/3] project venv (.venv): STT / WER ===============================
if "%STALE%"=="1" (
    echo [WARN] .venv belongs to another path - rebuilding it.
    rmdir /s /q ".venv"
    if exist ".venv" (
        echo [ERROR] could not delete .venv - close any running Python and retry.
        goto :fail
    )
)
uv venv .venv --python 3.12 --prompt omnivoice-lora --allow-existing
if errorlevel 1 goto :fail

uv pip install --python "%VENV_PY%" faster-whisper==1.2.1 num2words==0.5.14
if errorlevel 1 goto :fail

REM CTranslate2 (faster-whisper) needs the CUDA 12 runtime DLLs on Windows;
REM scripts\transcribe_stt.py puts these on PATH itself. Pinned to the set the
REM project was verified with.
uv pip install --python "%VENV_PY%" ^
    nvidia-cublas-cu12==12.9.2.10 nvidia-cudnn-cu12==9.28.1.4 ^
    nvidia-cuda-runtime-cu12==12.9.79 nvidia-cuda-nvrtc-cu12==12.9.86
if errorlevel 1 goto :fail

echo === [2/3] vendor venv (vendor\OmniVoice\.venv): torch + omnivoice ======
if "%VSTALE%"=="1" (
    echo [WARN] vendor\OmniVoice\.venv belongs to another path - rebuilding it.
    rmdir /s /q "vendor\OmniVoice\.venv"
    if exist "vendor\OmniVoice\.venv" (
        echo [ERROR] could not delete vendor\OmniVoice\.venv - close any running Python and retry.
        goto :fail
    )
)
pushd vendor\OmniVoice
if errorlevel 1 goto :fail
REM uv.lock is committed and pinned to the verified set (peft 0.21.3);
REM --locked fails loudly instead of silently re-resolving and upgrading.
uv sync --locked --python 3.12 --extra lora --inexact
if errorlevel 1 (popd & goto :fail)
popd

REM s3prl is NOT in uv.lock and must stay pinned; --no-deps keeps it from
REM dragging in a second torch/numpy.
uv pip install --python "%VENDOR_PY%" --no-deps s3prl==0.4.18
if errorlevel 1 goto :fail

echo === [3/3] verify =======================================================
"%VENDOR_PY%" -c "import torch; assert '+cu128' in torch.__version__, 'torch is not cu128: ' + torch.__version__; assert torch.cuda.is_available(), 'CUDA is not available'; print('torch ok:', torch.__version__)"
if errorlevel 1 goto :fail
"%VENDOR_PY%" -c "import importlib.metadata as m, torchaudio, accelerate, peft, transformers, omnivoice; from s3prl.upstream.wavlm.expert import UpstreamExpert; print('vendor venv ok: omnivoice', m.version('omnivoice'), '| peft', m.version('peft'), '| accelerate', m.version('accelerate'))"
if errorlevel 1 goto :fail
vendor\OmniVoice\.venv\Scripts\accelerate.exe --help >nul 2>nul
if errorlevel 1 (
    echo [ERROR] accelerate.exe does not run - the venv shims are broken.
    goto :fail
)
vendor\OmniVoice\.venv\Scripts\omnivoice-infer.exe --help >nul 2>nul
if errorlevel 1 (
    echo [ERROR] omnivoice-infer.exe does not run - the venv shims are broken.
    goto :fail
)

"%VENV_PY%" -c "import importlib.metadata as m, importlib.util, faster_whisper, num2words, ctranslate2; assert importlib.util.find_spec('torch') is None, 'torch leaked into .venv'; print('project venv ok: faster-whisper', m.version('faster-whisper'), '| ctranslate2', m.version('ctranslate2'))"
if errorlevel 1 goto :fail
"%VENV_PY%" -c "import pathlib, sys; b = pathlib.Path(sys.prefix)/'Lib'/'site-packages'/'nvidia'; need = ['cublas/bin/cublas64_12.dll', 'cudnn/bin/cudnn64_9.dll', 'cuda_runtime/bin/cudart64_12.dll', 'cuda_nvrtc/bin/nvrtc64_120_0.dll']; miss = [p for p in need if not (b/p).is_file()]; print('cuda dlls ok' if not miss else 'missing CUDA DLLs: ' + ', '.join(miss)); sys.exit(1 if miss else 0)"
if errorlevel 1 goto :fail

echo.
echo Done. Both environments are ready.
exit /b 0

:fail
echo.
echo [FAILED] see the error above.
exit /b 1
