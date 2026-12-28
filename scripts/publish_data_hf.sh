#!/usr/bin/env bash
# Publish the local Mita dataset inputs/views (artifacts/inputs/* and
# artifacts/derived/*) to the PRIVATE Hugging Face DATASET repository
# illeniumx/mita. The remote layout under data/ is preserved: each local
# subtree is uploaded to its old remote path (e.g. artifacts/inputs/raw ->
# data/raw, artifacts/derived/omni -> data/omni).
#
# !!! PRIVATE / PERSONAL DATA !!!
# artifacts/inputs/* and artifacts/derived/* contain the canonical dataset,
# derived views and raw source data under artifacts/inputs/raw/ (game voice
# audio, transcripts, fine-tune splits, manifests). Upload it ONLY to the
# private dataset repo below. NEVER upload this data to the model repo
# illeniumx/omnivoice-mita-lora - that repo is for model artifacts only and is
# handled by scripts/publish_hf.sh.
#
# Usage:
#   scripts/publish_data_hf.sh [--yes] [REPO_ID]
#
# Safe by default: without --yes the script validates local inputs and prints
# the exact upload commands; nothing is uploaded. With --yes it verifies auth,
# refuses unless the target exists as a PRIVATE dataset repo, then uploads each
# subtree to its remote path (folder uploads are resumable and idempotent).
#
# REPO_ID defaults to $HF_DATASET_REPO_ID if set, otherwise illeniumx/mita.
# REPO_ID can also be passed as the optional positional argument.
#
# Local -> remote mapping (one upload per subtree):
#   artifacts/inputs/raw        -> data/raw
#   artifacts/inputs/dataset    -> data/dataset
#   artifacts/inputs/expressive -> data/expressive
#   artifacts/inputs/distil     -> data/distil
#   artifacts/inputs/eval       -> data/eval
#   artifacts/derived/omni      -> data/omni
#   artifacts/derived/omni_v2   -> data/omni_v2
#   artifacts/derived/piper     -> data/piper
# Never uploaded: artifacts/runs/, artifacts/models/, artifacts/cache/,
# artifacts/scratch/, artifacts/logs/, artifacts/releases/, scripts/, eval/,
# vendor/, .venv/.
#
# Safety guards:
#   - Refuses to upload if any .env / .env.* file exists under the local sources.
#   - Always passes --exclude '.env' --exclude '**/.env' as defense-in-depth.
#   - Only ever uses --repo-type dataset; never targets a model repo.
#   - Refuses to target illeniumx/omnivoice-mita-lora (the model repo).
#   - Refuses if the dataset repo is missing or is public.
#
# Auth: the token is cached by huggingface_hub, or set HF_TOKEN in the
# environment. Tokens are never printed. Requires write access to the dataset
# repo. Create a write token at https://huggingface.co/settings/tokens and
# run once:
#   .venv/Scripts/python.exe -c "from huggingface_hub import login; login()"

set -euo pipefail

DEFAULT_REPO_ID="illeniumx/mita"
MODEL_REPO_ID="illeniumx/omnivoice-mita-lora"
REPO_TYPE="dataset"
COMMIT_MESSAGE="Upload Mita dataset (private)"

# Local subtree -> remote path inside the dataset repo (old remote layout).
MAPPINGS=(
  "artifacts/inputs/raw:data/raw"
  "artifacts/inputs/dataset:data/dataset"
  "artifacts/inputs/expressive:data/expressive"
  "artifacts/inputs/distil:data/distil"
  "artifacts/inputs/eval:data/eval"
  "artifacts/derived/omni:data/omni"
  "artifacts/derived/omni_v2:data/omni_v2"
  "artifacts/derived/piper:data/piper"
)

usage() {
  cat <<'EOF'
Usage: scripts/publish_data_hf.sh [--yes] [REPO_ID]

Upload the local Mita dataset folders (artifacts/inputs/* and
artifacts/derived/*: game voice audio, transcripts, fine-tune and distillation
splits, derived views; personal/private data) to the PRIVATE Hugging Face
DATASET repo (default: illeniumx/mita), preserving the remote layout under
data/ inside that repo.

Without --yes the script only validates local inputs and prints the exact
upload commands that would run. Pass --yes to verify auth, verify the target
exists as a PRIVATE dataset repo, and upload.

This script NEVER uploads to the model repo illeniumx/omnivoice-mita-lora.

Arguments:
  REPO_ID    Target dataset repository id (namespace/name). Default:
             $HF_DATASET_REPO_ID if set, otherwise illeniumx/mita.

Options:
  --yes      Perform the upload. Without it, dry-run only.
  -h, --help Show this help.

Upload layout (local -> remote, one upload per subtree):
  artifacts/inputs/raw        -> data/raw
  artifacts/inputs/dataset    -> data/dataset
  artifacts/inputs/expressive -> data/expressive
  artifacts/inputs/distil     -> data/distil
  artifacts/inputs/eval       -> data/eval
  artifacts/derived/omni      -> data/omni
  artifacts/derived/omni_v2   -> data/omni_v2
  artifacts/derived/piper     -> data/piper

Never uploaded: artifacts/runs/, artifacts/models/, artifacts/cache/,
artifacts/scratch/, artifacts/logs/, artifacts/releases/, scripts/, eval/,
vendor/, .venv/.

Safety:
  - Refuses to upload if any .env or .env.* file exists under the local sources.
  - Always excludes '.env' and '**/.env' via hf upload --exclude.
  - Refuses if the target dataset repo does not exist or is public.
  - Always uses --repo-type dataset; model repos are never touched.
  - Passing illeniumx/omnivoice-mita-lora is rejected.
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

REPO_ID="${HF_DATASET_REPO_ID:-$DEFAULT_REPO_ID}"
if [ -n "$REPO_ARG" ]; then
  REPO_ID="$REPO_ARG"
fi
if [ -z "$REPO_ID" ]; then
  echo "ERROR: empty repository id" >&2
  exit 2
fi
if [[ ! "$REPO_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "ERROR: invalid repo id '$REPO_ID' (expected namespace/name)" >&2
  exit 2
fi
REPO_ID_LC="$(printf '%s' "$REPO_ID" | tr '[:upper:]' '[:lower:]')"
if [ "$REPO_ID_LC" = "$MODEL_REPO_ID" ]; then
  echo "ERROR: '$REPO_ID' is the model repo id; refusing." >&2
  echo "This script only publishes dataset inputs/views to the private DATASET repo (default: $DEFAULT_REPO_ID)." >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

# --- Local input validation -------------------------------------------------

MISSING=0
for mapping in "${MAPPINGS[@]}"; do
  src="${mapping%%:*}"
  if [ ! -d "$src" ]; then
    echo "ERROR: missing directory: $src/ (expected under $ROOT)" >&2
    MISSING=1
    continue
  fi
  first_file="$(find "$src" -type f -print -quit 2>/dev/null || true)"
  if [ -z "$first_file" ]; then
    echo "ERROR: $src/ contains no files; refusing to upload." >&2
    MISSING=1
  fi
done
if [ "$MISSING" -ne 0 ]; then
  echo "ERROR: required dataset inputs are missing or empty; nothing was uploaded." >&2
  exit 1
fi

for mapping in "${MAPPINGS[@]}"; do
  src="${mapping%%:*}"
  env_files="$(find "$src" \( -iname '.env' -o -iname '.env.*' \) -print 2>/dev/null | sort)"
  if [ -n "$env_files" ]; then
    echo "ERROR: refusing to upload: env file(s) found under $src/:" >&2
    printf '%s\n' "$env_files" | sed 's/^/  /' >&2
    echo "Move secrets out of the dataset folders (e.g. keep .env in the repo root) and re-run." >&2
    echo "Nothing was uploaded." >&2
    exit 1
  fi
done

if [ ! -f artifacts/inputs/raw/manifest.jsonl ]; then
  echo "WARN: expected entry not found: artifacts/inputs/raw/manifest.jsonl (continuing)" >&2
fi

# Warn about artifact subtrees that are intentionally not uploaded.
for base in artifacts/inputs artifacts/derived; do
  [ -d "$base" ] || continue
  for entry in "$base"/*; do
    [ -e "$entry" ] || continue
    entry="${entry%/}"
    case "$entry" in
      artifacts/inputs/raw|artifacts/inputs/dataset|artifacts/inputs/expressive|artifacts/inputs/distil|artifacts/inputs/eval|artifacts/derived/omni|artifacts/derived/omni_v2|artifacts/derived/piper) ;;
      *) echo "WARN: not in upload map, skipped: $entry" >&2 ;;
    esac
  done
done

# --- Locate Python and the Hugging Face CLI --------------------------------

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

# Prefer the project venv's hf executable (Windows or POSIX), then hf on PATH,
# then fall back to `python -m huggingface_hub.cli.hf` (works in 2.4.0).
HF_BIN=""
for candidate in "$ROOT/.venv/Scripts/hf.exe" "$ROOT/.venv/bin/hf"; do
  if [ -x "$candidate" ]; then
    HF_BIN="$candidate"
    break
  fi
done
if [ -z "$HF_BIN" ]; then
  if command -v hf >/dev/null 2>&1; then
    HF_BIN="$(command -v hf)"
  elif command -v hf.exe >/dev/null 2>&1; then
    HF_BIN="$(command -v hf.exe)"
  fi
fi
if [ -n "$HF_BIN" ]; then
  HF_BACKEND="bin"
else
  HF_BACKEND="module"
fi

run_hf() {
  if [ "$HF_BACKEND" = "bin" ]; then
    "$HF_BIN" "$@"
  else
    "$PY" -m huggingface_hub.cli.hf "$@"
  fi
}

print_upload_cmd() {
  local src="$1"
  local dst="$2"
  if [ "$HF_BACKEND" = "bin" ]; then
    printf '  "%s" upload "%s" "%s" "%s" --repo-type %s --private --commit-message "%s" --exclude "%s" --exclude "%s"\n' \
      "$HF_BIN" "$REPO_ID" "$src" "$dst" "$REPO_TYPE" "$COMMIT_MESSAGE" ".env" "**/.env"
  else
    printf '  "%s" -m huggingface_hub.cli.hf upload "%s" "%s" "%s" --repo-type %s --private --commit-message "%s" --exclude "%s" --exclude "%s"\n' \
      "$PY" "$REPO_ID" "$src" "$dst" "$REPO_TYPE" "$COMMIT_MESSAGE" ".env" "**/.env"
  fi
}

print_repo_create_cmd() {
  if [ "$HF_BACKEND" = "bin" ]; then
    printf '  "%s" repos create "%s" --repo-type %s --private\n' "$HF_BIN" "$REPO_ID" "$REPO_TYPE"
  else
    printf '  "%s" -m huggingface_hub.cli.hf repos create "%s" --repo-type %s --private\n' "$PY" "$REPO_ID" "$REPO_TYPE"
  fi
}

print_repo_private_cmd() {
  if [ "$HF_BACKEND" = "bin" ]; then
    printf '  "%s" repos settings "%s" --repo-type %s --private\n' "$HF_BIN" "$REPO_ID" "$REPO_TYPE"
  else
    printf '  "%s" -m huggingface_hub.cli.hf repos settings "%s" --repo-type %s --private\n' "$PY" "$REPO_ID" "$REPO_TYPE"
  fi
}

TOTAL_FILES=0
for mapping in "${MAPPINGS[@]}"; do
  src="${mapping%%:*}"
  n="$(find "$src" -type f | wc -l | tr -d '[:space:]')"
  TOTAL_FILES=$((TOTAL_FILES + n))
done

echo "Python : $PY (huggingface_hub $HUB_VERSION)"
if [ "$HF_BACKEND" = "bin" ]; then
  echo "CLI    : $HF_BIN"
else
  echo "CLI    : $PY -m huggingface_hub.cli.hf"
fi
echo "Repo   : $REPO_ID [type: $REPO_TYPE, must be PRIVATE]"
echo "Sources: ${#MAPPINGS[@]} subtrees, $TOTAL_FILES files -> $REPO_TYPE repo data/*"
for mapping in "${MAPPINGS[@]}"; do
  src="${mapping%%:*}"
  dst="${mapping#*:}"
  n="$(find "$src" -type f | wc -l | tr -d '[:space:]')"
  sz="$(du -sh "$src" 2>/dev/null | awk '{print $1}' || true)"
  sz="${sz:-?}"
  echo "  $src/ ($n files, $sz) -> $dst/"
done
echo

if [ "$YES" -ne 1 ]; then
  echo "Mode   : DRY RUN - no upload. Pass --yes to upload."
  echo
  echo "Run from: $ROOT"
  echo "Upload commands:"
  for mapping in "${MAPPINGS[@]}"; do
    print_upload_cmd "${mapping%%:*}" "${mapping#*:}"
  done
  echo
  echo "With --yes the script first verifies auth and that $REPO_ID exists as a PRIVATE dataset repo."
  echo "Safety : no .env under the local sources; CLI excludes .env and **/.env; refuses missing/public repos; --repo-type dataset only."
  echo "Private: dataset inputs/views are game voice audio/transcripts - personal/private only."
  echo "         NEVER upload to model repo $MODEL_REPO_ID (see scripts/publish_hf.sh)."
  echo "Dry run complete. Nothing was uploaded."
  exit 0
fi

# --- Preflight (only with --yes) -------------------------------------------

echo "Checking Hugging Face authentication..."
if ! run_hf auth whoami; then
  echo "ERROR: Hugging Face authentication failed." >&2
  echo "Run once: \"$PY\" -c \"from huggingface_hub import login; login()\"" >&2
  echo "Or set HF_TOKEN in the environment, then re-run with --yes." >&2
  exit 1
fi
echo

echo "Checking target dataset repo exists and is PRIVATE: $REPO_ID"
if REPO_CHECK_OUT="$("$PY" - "$REPO_ID" <<'PY' 2>&1
import sys

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

repo_id = sys.argv[1]
api = HfApi()
try:
    info = api.repo_info(repo_id=repo_id, repo_type="dataset")
except RepositoryNotFoundError:
    print(f"MISSING {repo_id}")
    sys.exit(3)
except HfHubHTTPError as exc:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 404:
        print(f"MISSING {repo_id}")
        sys.exit(3)
    print(f"ERROR {type(exc).__name__}: {exc}")
    sys.exit(5)
except Exception as exc:
    print(f"ERROR {type(exc).__name__}: {exc}")
    sys.exit(5)

print(f"FOUND {info.id} private={bool(info.private)}")
sys.exit(0 if info.private else 4)
PY
)"; then
  REPO_CHECK_RC=0
else
  REPO_CHECK_RC=$?
fi

case "$REPO_CHECK_RC" in
  0)
    echo "OK: dataset repo '$REPO_ID' exists and is private."
    ;;
  4)
    echo "ERROR: dataset repo '$REPO_ID' is PUBLIC. Refusing to upload game voice audio/transcripts." >&2
    echo "Make it private first (or via https://huggingface.co/datasets/$REPO_ID/settings):" >&2
    print_repo_private_cmd >&2
    echo "Then re-run: scripts/publish_data_hf.sh --yes" >&2
    exit 1
    ;;
  3)
    echo "ERROR: dataset repo '$REPO_ID' does not exist as a dataset repo (or is not accessible)." >&2
    echo "Create the PRIVATE dataset repo first (never create or use a public repo for this data):" >&2
    print_repo_create_cmd >&2
    echo "Then re-run: scripts/publish_data_hf.sh --yes" >&2
    exit 1
    ;;
  *)
    echo "ERROR: could not verify target dataset repo '$REPO_ID':" >&2
    printf '%s\n' "$REPO_CHECK_OUT" >&2
    exit 1
    ;;
esac
echo

# --- Upload ----------------------------------------------------------------

TOTAL="${#MAPPINGS[@]}"
INDEX=0
for mapping in "${MAPPINGS[@]}"; do
  SRC="${mapping%%:*}"
  DST="${mapping#*:}"
  INDEX=$((INDEX + 1))
  echo "[$INDEX/$TOTAL] upload $SRC/ -> $REPO_ID:$DST/ ..."
  print_upload_cmd "$SRC" "$DST"
  if ! run_hf upload "$REPO_ID" "$SRC" "$DST" \
      --repo-type "$REPO_TYPE" \
      --private \
      --commit-message "$COMMIT_MESSAGE" \
      --exclude ".env" \
      --exclude "**/.env"; then
    echo "ERROR: upload failed for $SRC/ -> $REPO_ID:$DST/." >&2
    echo "Re-run with --yes to resume (folder uploads are resumable and idempotent)." >&2
    exit 1
  fi
  echo
done
echo "DONE: uploaded dataset subtrees to private dataset repo $REPO_ID (under data/)"
