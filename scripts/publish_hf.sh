#!/usr/bin/env bash
# Publish OmniVoice Mita release artifacts to Hugging Face Hub via the
# huggingface_hub CLI (python -m huggingface_hub.cli.hf upload).
#
# Usage:
#   scripts/publish_hf.sh [--yes] [REPO_ID]
#
# Safe by default: without --yes the script validates local inputs and prints
# the exact CLI commands that would run; nothing is uploaded. With --yes it
# checks auth via `hf auth whoami`, then uploads the 5 allowlisted items in
# order and aborts on the first failure.
#
# REPO_ID defaults to $HF_REPO_ID if set, otherwise illeniumx/omnivoice-mita-lora.
# REPO_ID can also be passed as the optional positional argument (with or
# without --yes).
#
# Allowlist (nothing else is ever uploaded):
#   models_compact/         -> models_compact/
#   models_compact_pruned/  -> models_compact_pruned/
#   models_gguf/            -> models_gguf/
#   build/                  -> build/
#   docs/hf/README.md       -> README.md
# Never uploaded: scripts/, eval/, data/, tmp/, vendor/, .venv/, logs/, runs/.
#
# Auth: the token is cached by huggingface_hub. Create a write token at
# https://huggingface.co/settings/tokens and run once:
#   .venv/Scripts/python.exe -c "from huggingface_hub import login; login()"
# or set HF_TOKEN in the environment.

set -euo pipefail

DEFAULT_REPO_ID="illeniumx/omnivoice-mita-lora"
REPO_TYPE="model"
COMMIT_MESSAGE="Upload OmniVoice Mita artifacts"

usage() {
  cat <<'EOF'
Usage: scripts/publish_hf.sh [--yes] [REPO_ID]

Upload the allowlisted OmniVoice Mita artifacts to Hugging Face Hub using the
huggingface_hub CLI (python -m huggingface_hub.cli.hf upload).

Without --yes the script only validates local inputs and prints the upload
commands that would run. Pass --yes to check auth via `auth whoami` and upload.

Arguments:
  REPO_ID    Target repository id. Default: $HF_REPO_ID if set, otherwise
             illeniumx/omnivoice-mita-lora

Options:
  --yes      Perform the upload. Without it, dry-run only.
  -h, --help Show this help.

Upload allowlist:
  models_compact/         -> models_compact/
  models_compact_pruned/  -> models_compact_pruned/
  models_gguf/            -> models_gguf/
  build/                  -> build/
  docs/hf/README.md       -> README.md

Never uploaded: scripts/, eval/, data/, tmp/, vendor/, .venv/, logs/, runs/.
EOF
}

YES=0
REPO_ARG=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --yes)
      YES=1
      ;;
    --)
      shift
      while [ "$#" -gt 0 ]; do
        if [ -n "$REPO_ARG" ]; then
          echo "ERROR: too many positional arguments: $1" >&2
          exit 2
        fi
        REPO_ARG="$1"
        shift
      done
      break
      ;;
    -*)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [ -n "$REPO_ARG" ]; then
        echo "ERROR: too many positional arguments: $1" >&2
        exit 2
      fi
      REPO_ARG="$1"
      ;;
  esac
  shift
done

REPO_ID="${HF_REPO_ID:-$DEFAULT_REPO_ID}"
if [ -n "$REPO_ARG" ]; then
  REPO_ID="$REPO_ARG"
fi
if [ -z "$REPO_ID" ]; then
  echo "ERROR: empty repository id" >&2
  exit 2
fi
case "$REPO_ID" in
  */*) ;;
  *)
    echo "ERROR: invalid repo id '$REPO_ID' (expected namespace/name)" >&2
    exit 2
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

if [ -x "$ROOT/.venv/Scripts/python.exe" ]; then
  PY="$ROOT/.venv/Scripts/python.exe"
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PY="$(command -v python)"
else
  echo "ERROR: Python not found (.venv/Scripts/python.exe, .venv/bin/python, or python3 on PATH)." >&2
  exit 1
fi

if ! "$PY" -c "import huggingface_hub" >/dev/null 2>&1; then
  echo "ERROR: huggingface_hub is not importable with $PY" >&2
  exit 1
fi
HUB_VERSION="$("$PY" -c "import huggingface_hub; print(huggingface_hub.__version__)")"

MISSING=0
for d in models_compact models_compact_pruned models_gguf build; do
  if [ ! -d "$d" ]; then
    echo "ERROR: missing directory: $d/" >&2
    MISSING=1
  fi
done
for f in docs/hf/README.md build/README.md; do
  if [ ! -f "$f" ]; then
    echo "ERROR: missing required file: $f" >&2
    MISSING=1
  fi
done
if [ "$MISSING" -ne 0 ]; then
  echo "ERROR: required upload inputs are missing; nothing was uploaded." >&2
  exit 1
fi

print_cmd() {
  printf '  "%s" -m huggingface_hub.cli.hf upload "%s" "%s" "%s" --repo-type %s --commit-message "%s"\n' \
    "$PY" "$REPO_ID" "$1" "$2" "$REPO_TYPE" "$COMMIT_MESSAGE"
}

print_all_cmds() {
  print_cmd models_compact models_compact
  print_cmd models_compact_pruned models_compact_pruned
  print_cmd models_gguf models_gguf
  print_cmd build build
  print_cmd docs/hf/README.md README.md
}

upload_item() {
  UPLOAD_SRC="$1"
  UPLOAD_DST="$2"
  UPLOAD_INDEX="$3"
  echo "[$UPLOAD_INDEX/5] upload $UPLOAD_SRC -> $UPLOAD_DST"
  print_cmd "$UPLOAD_SRC" "$UPLOAD_DST"
  if ! "$PY" -m huggingface_hub.cli.hf upload "$REPO_ID" "$UPLOAD_SRC" "$UPLOAD_DST" \
      --repo-type "$REPO_TYPE" --commit-message "$COMMIT_MESSAGE"; then
    echo "ERROR: upload failed for $UPLOAD_SRC. Aborting; re-run with --yes to resume (uploads are idempotent)." >&2
    exit 1
  fi
  echo
}

echo "Python : $PY (huggingface_hub $HUB_VERSION)"
echo "Repo   : $REPO_ID [type: $REPO_TYPE]"
echo

if [ "$YES" -ne 1 ]; then
  echo "Mode   : DRY RUN - no upload. Pass --yes to upload."
  echo
  echo "Run from: $ROOT"
  print_all_cmds
  echo
  echo "Scope  : allowlisted items only; scripts/, eval/, data/, tmp/, vendor/, .venv/ are never uploaded."
  echo "Dry run complete. Nothing was uploaded."
  exit 0
fi

echo "Checking Hugging Face authentication..."
if ! "$PY" -m huggingface_hub.cli.hf auth whoami; then
  echo "ERROR: Hugging Face authentication failed." >&2
  echo "Run once: \"$PY\" -c \"from huggingface_hub import login; login()\"" >&2
  echo "Or set HF_TOKEN in the environment, then re-run with --yes." >&2
  exit 1
fi
echo

upload_item models_compact models_compact 1
upload_item models_compact_pruned models_compact_pruned 2
upload_item models_gguf models_gguf 3
upload_item build build 4
upload_item docs/hf/README.md README.md 5

echo "DONE: uploaded allowlisted artifacts to $REPO_ID"
