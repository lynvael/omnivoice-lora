@echo off
setlocal EnableExtensions

rem Publish OmniVoice Mita release artifacts to Hugging Face Hub via the
rem huggingface_hub CLI (python -m huggingface_hub.cli.hf upload).
rem
rem Usage: scripts\publish_hf.cmd [--yes] [REPO_ID]
rem
rem Safe by default: without --yes the script validates local inputs and
rem prints the exact CLI commands that would run; nothing is uploaded.
rem With --yes it checks auth via `hf auth whoami`, then uploads the 5
rem allowlisted items in order and aborts on the first failure.
rem
rem REPO_ID defaults to HF_REPO_ID if set, otherwise
rem illeniumx/omnivoice-mita-lora. It can also be passed as the optional
rem positional argument (with or without --yes).
rem
rem Allowlist (nothing else is ever uploaded):
rem   models_compact/         to models_compact/
rem   models_compact_pruned/  to models_compact_pruned/
rem   models_gguf/            to models_gguf/
rem   build/                  to build/
rem   docs/hf/README.md       to README.md
rem Never uploaded: scripts/, eval/, data/, tmp/, vendor/, .venv/, logs/, runs/.

set "DEFAULT_REPO_ID=illeniumx/omnivoice-mita-lora"
set "REPO_TYPE=model"
set "COMMIT_MESSAGE=Upload OmniVoice Mita artifacts"
set "YES=0"
set "REPO_ARG="
set "PY="

:parse_args
if "%~1"=="" goto args_done
set "ARG=%~1"
if /i "%ARG%"=="--help" goto help
if /i "%ARG%"=="-h" goto help
if /i "%ARG%"=="--yes" (
  set "YES=1"
  shift
  goto parse_args
)
if "%ARG:~0,1%"=="-" (
  echo ERROR: unknown option: %ARG% 1>&2
  call :print_usage
  exit /b 2
)
if defined REPO_ARG (
  echo ERROR: too many positional arguments: %ARG% 1>&2
  exit /b 2
)
set "REPO_ARG=%ARG%"
shift
goto parse_args

:help
call :print_usage
exit /b 0

:args_done
set "REPO_ID=%HF_REPO_ID%"
if defined REPO_ARG set "REPO_ID=%REPO_ARG%"
if not defined REPO_ID set "REPO_ID=%DEFAULT_REPO_ID%"
if /i "%REPO_ID%"=="%REPO_ID:/=%" (
  echo ERROR: invalid repo id "%REPO_ID%" - expected namespace/name 1>&2
  exit /b 2
)

pushd "%~dp0.." >nul 2>&1
if errorlevel 1 (
  echo ERROR: cannot enter repository root from "%~dp0.." 1>&2
  exit /b 1
)
set "ROOT=%CD%"

if exist "%ROOT%\.venv\Scripts\python.exe" (
  set "PY=%ROOT%\.venv\Scripts\python.exe"
) else (
  where python >nul 2>nul
  if errorlevel 1 (
    echo ERROR: Python not found. Expected "%ROOT%\.venv\Scripts\python.exe" or "python" on PATH. 1>&2
    popd >nul
    exit /b 1
  )
  set "PY=python"
)

"%PY%" -c "import huggingface_hub" >nul 2>nul
if errorlevel 1 (
  echo ERROR: huggingface_hub is not importable with "%PY%". 1>&2
  popd >nul
  exit /b 1
)

echo Python : %PY%
"%PY%" -c "import huggingface_hub, sys; print('Hub    : huggingface_hub ' + huggingface_hub.__version__ + ' / Python ' + sys.version.split()[0])"
echo Repo   : %REPO_ID% [type: %REPO_TYPE%]
echo.

set "MISSING=0"
for %%D in (models_compact models_compact_pruned models_gguf build) do (
  if not exist "%%D\" (
    echo ERROR: missing directory: %%D 1>&2
    set "MISSING=1"
  )
)
for %%F in (docs\hf\README.md build\README.md) do (
  if not exist "%%F" (
    echo ERROR: missing required file: %%F 1>&2
    set "MISSING=1"
  )
)
if "%MISSING%"=="1" (
  echo ERROR: required upload inputs are missing; nothing was uploaded. 1>&2
  popd >nul
  exit /b 1
)

if "%YES%"=="0" goto dry_run

echo Checking Hugging Face authentication...
"%PY%" -m huggingface_hub.cli.hf auth whoami
if errorlevel 1 (
  echo ERROR: Hugging Face authentication failed. 1>&2
  echo Run once: "%PY%" -c "from huggingface_hub import login; login()" 1>&2
  echo Or set HF_TOKEN in this shell, then re-run with --yes. 1>&2
  popd >nul
  exit /b 1
)
echo.
call :upload models_compact models_compact
if errorlevel 1 goto upload_failed
call :upload models_compact_pruned models_compact_pruned
if errorlevel 1 goto upload_failed
call :upload models_gguf models_gguf
if errorlevel 1 goto upload_failed
call :upload build build
if errorlevel 1 goto upload_failed
call :upload docs\hf\README.md README.md
if errorlevel 1 goto upload_failed
echo.
echo DONE: uploaded allowlisted artifacts to %REPO_ID%
popd >nul
exit /b 0

:upload_failed
popd >nul
exit /b 1

:dry_run
echo Mode   : DRY RUN - no upload. Pass --yes to upload.
echo.
echo Run from: %ROOT%
call :print_upload models_compact models_compact
call :print_upload models_compact_pruned models_compact_pruned
call :print_upload models_gguf models_gguf
call :print_upload build build
call :print_upload docs\hf\README.md README.md
echo.
echo Scope  : allowlisted items only; scripts/, eval/, data/, tmp/, vendor/, .venv/ are never uploaded.
echo Dry run complete. Nothing was uploaded.
popd >nul
exit /b 0

:upload
echo.
call :print_upload "%~1" "%~2"
"%PY%" -m huggingface_hub.cli.hf upload "%REPO_ID%" "%~1" "%~2" --repo-type %REPO_TYPE% --commit-message "%COMMIT_MESSAGE%"
if errorlevel 1 (
  echo ERROR: upload failed for "%~1". Aborting; re-run with --yes to resume. 1>&2
  exit /b 1
)
exit /b 0

:print_upload
echo   "%PY%" -m huggingface_hub.cli.hf upload "%REPO_ID%" "%~1" "%~2" --repo-type %REPO_TYPE% --commit-message "%COMMIT_MESSAGE%"
exit /b 0

:print_usage
echo Usage: scripts\publish_hf.cmd [--yes] [REPO_ID]
echo.
echo Upload the allowlisted OmniVoice Mita artifacts to Hugging Face Hub using
echo the huggingface_hub CLI (python -m huggingface_hub.cli.hf upload).
echo.
echo Without --yes the script only validates local inputs and prints the upload
echo commands that would run. Pass --yes to check auth via auth whoami and upload.
echo.
echo Arguments:
echo   REPO_ID    Target repository id. Default: HF_REPO_ID if set, otherwise
echo              illeniumx/omnivoice-mita-lora
echo.
echo Options:
echo   --yes      Perform the upload. Without it, dry-run only.
echo   -h, --help Show this help.
echo.
echo Upload allowlist:
echo   models_compact/         to models_compact/
echo   models_compact_pruned/  to models_compact_pruned/
echo   models_gguf/            to models_gguf/
echo   build/                  to build/
echo   docs/hf/README.md       to README.md
echo.
echo Never uploaded: scripts/, eval/, data/, tmp/, vendor/, .venv/, logs/, runs/.
exit /b 0
