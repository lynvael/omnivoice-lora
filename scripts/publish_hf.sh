#!/usr/bin/env bash
# Publish OmniVoice Mita release artifacts to Hugging Face Hub via the
# huggingface_hub CLI (python -m huggingface_hub.cli.hf upload).
#
# Source is one build directory under artifacts/models/<build-id>/ (the exact
# HF publish layout plus a private build.json). The build id is resolved from
# the release pointer artifacts/releases/current.json by default; --build
# selects a build id directly and --release resolves one through
# artifacts/releases/<release-id>.json.
#
# Usage:
#   scripts/publish_hf.sh [--yes] [--build BUILD_ID | --release RELEASE_ID] [REPO_ID]
#
# Safe by default: without --yes the script validates local inputs and prints
# the exact CLI commands that would run; nothing is uploaded. With --yes it
# checks auth via `hf auth whoami`, then uploads the 5 allowlisted items in
# order and aborts on the first failure.
#
# Both modes require the private build manifest artifacts/models/<build-id>/
# build.json to validate against the public payload via:
#   python -m mita.model.build_manifest validate --build-dir <build-dir>
# (structural checks plus full file hashes; provenance status verified, partial
# or unknown is accepted; no eval gate). Any failure aborts before dry-run
# commands are printed or any upload starts. build.json is never uploaded.
# Finalize a new build before publishing with:
#   python -m mita.model.build_manifest finalize --build-dir artifacts/models/<build-id> --yes
#
# REPO_ID defaults to $HF_REPO_ID if set, otherwise illeniumx/omnivoice-mita-lora.
# REPO_ID can also be passed as the optional positional argument (with or
# without --yes).
#
# Allowlist (nothing else in the build directory is ever uploaded):
#   artifacts/models/<build-id>/models/                -> models/
#   artifacts/models/<build-id>/models_compact_pruned/ -> models_compact_pruned/
#   artifacts/models/<build-id>/models_gguf/           -> models_gguf/
#   artifacts/models/<build-id>/build/                 -> build/
#   artifacts/models/<build-id>/README.md              -> README.md
# Never uploaded: build.json (private build manifest), any other file in the
# build directory, scripts/, eval/, docs/, artifacts/, tmp/, vendor/, .venv/,
# logs/.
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
Usage: scripts/publish_hf.sh [--yes] [--build BUILD_ID | --release RELEASE_ID] [REPO_ID]

Upload the allowlisted OmniVoice Mita artifacts from
artifacts/models/<build-id>/ to Hugging Face Hub using the huggingface_hub
CLI (python -m huggingface_hub.cli.hf upload).

Without --yes the script only validates local inputs and prints the upload
commands that would run. Pass --yes to check auth via `auth whoami` and upload.

Both modes require the private manifest artifacts/models/<build-id>/build.json
to validate against the public payload (structural checks, full file hashes,
and binary package checksums; provenance status verified/partial/unknown is
accepted; no eval gate). Validation failure aborts before any upload commands
are printed or any upload starts. build.json itself is never uploaded.

Finalize a new build before publishing:
  python -m mita.model.build_manifest finalize --build-dir artifacts/models/<build-id> --yes

Arguments:
  REPO_ID            Target repository id. Default: $HF_REPO_ID if set,
                     otherwise illeniumx/omnivoice-mita-lora

Options:
  --build BUILD_ID   Publish artifacts/models/BUILD_ID directly.
  --release ID       Resolve build_id from artifacts/releases/ID.json.
                     Mutually exclusive with --build.
  --yes              Perform the upload. Without it, dry-run only.
  -h, --help         Show this help.

Default source: build_id from artifacts/releases/current.json.

Selector rules: explicit empty values (--build=, --build "", --release=),
repeated --build/--release options, and --build combined with --release are
all rejected. Build and release ids must be valid build-id path components.

Upload allowlist (source under artifacts/models/<build-id>/ -> remote path):
  models/                 -> models/
  models_compact_pruned/  -> models_compact_pruned/
  models_gguf/            -> models_gguf/
  build/                  -> build/
  README.md               -> README.md

Never uploaded: build.json (private build manifest), any other file in the
build directory, scripts/, eval/, docs/, artifacts/, tmp/, vendor/, .venv/,
logs/.
EOF
}

require_selector_value() {
  local opt="$1"
  local value="$2"
  if [ -z "$value" ]; then
    echo "ERROR: $opt requires a non-empty value (explicit empty selector rejected)" >&2
    exit 2
  fi
}

YES=0
REPO_ARG=""
BUILD_ARG=""
RELEASE_ARG=""
BUILD_SET=0
RELEASE_SET=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --yes)
      YES=1
      ;;
    --build)
      if [ "$BUILD_SET" -ne 0 ]; then
        echo "ERROR: --build specified more than once" >&2
        exit 2
      fi
      if [ "$#" -lt 2 ]; then
        echo "ERROR: --build requires a BUILD_ID argument" >&2
        usage >&2
        exit 2
      fi
      BUILD_SET=1
      BUILD_ARG="$2"
      require_selector_value "--build" "$BUILD_ARG"
      shift
      ;;
    --build=*)
      if [ "$BUILD_SET" -ne 0 ]; then
        echo "ERROR: --build specified more than once" >&2
        exit 2
      fi
      BUILD_SET=1
      BUILD_ARG="${1#--build=}"
      require_selector_value "--build" "$BUILD_ARG"
      ;;
    --release)
      if [ "$RELEASE_SET" -ne 0 ]; then
        echo "ERROR: --release specified more than once" >&2
        exit 2
      fi
      if [ "$#" -lt 2 ]; then
        echo "ERROR: --release requires a RELEASE_ID argument" >&2
        usage >&2
        exit 2
      fi
      RELEASE_SET=1
      RELEASE_ARG="$2"
      require_selector_value "--release" "$RELEASE_ARG"
      shift
      ;;
    --release=*)
      if [ "$RELEASE_SET" -ne 0 ]; then
        echo "ERROR: --release specified more than once" >&2
        exit 2
      fi
      RELEASE_SET=1
      RELEASE_ARG="${1#--release=}"
      require_selector_value "--release" "$RELEASE_ARG"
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

if [ "$BUILD_SET" -ne 0 ] && [ "$RELEASE_SET" -ne 0 ]; then
  echo "ERROR: --build and --release are mutually exclusive" >&2
  exit 2
fi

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

validate_id() {
  local kind="$1"
  local value="$2"
  local rc=0
  VALIDATE_ID_KIND="$kind" VALIDATE_ID_VALUE="$value" "$PY" - <<'PY' || rc=$?
import os
import sys

from mita.paths import validate_build_id

kind = os.environ["VALIDATE_ID_KIND"]
value = os.environ["VALIDATE_ID_VALUE"]
try:
    validate_build_id(value)
except ValueError as exc:
    print(f"ERROR: invalid {kind} {value!r}: {exc}", file=sys.stderr)
    sys.exit(2)
PY
  if [ "$rc" -ne 0 ]; then
    exit "$rc"
  fi
}

if [ "$BUILD_SET" -ne 0 ]; then
  validate_id "build id" "$BUILD_ARG"
fi
if [ "$RELEASE_SET" -ne 0 ]; then
  validate_id "release id" "$RELEASE_ARG"
fi

if ! "$PY" -c "import huggingface_hub" >/dev/null 2>&1; then
  echo "ERROR: huggingface_hub is not importable with $PY" >&2
  exit 1
fi
HUB_VERSION="$("$PY" -c "import huggingface_hub; print(huggingface_hub.__version__)")"

# Read and validate build_id from a release JSON document.
read_build_id() {
  local file="$1"
  local label="$2"
  local out=""
  if [ ! -f "$file" ]; then
    echo "ERROR: $label not found: $file" >&2
    exit 1
  fi
  if ! out="$("$PY" - "$file" "$label" <<'PY'
import json
import sys

from mita.paths import validate_build_id

path, label = sys.argv[1], sys.argv[2]
try:
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
except Exception as exc:
    print(f"ERROR: {label} invalid: {path}: {exc}", file=sys.stderr)
    sys.exit(1)
if not isinstance(doc, dict):
    print(f"ERROR: {label} invalid: {path}: expected a JSON object", file=sys.stderr)
    sys.exit(1)
if doc.get("schema_version") != 1:
    print(f"ERROR: {label} invalid: {path}: unsupported schema_version {doc.get('schema_version')!r}", file=sys.stderr)
    sys.exit(1)
build_id = doc.get("build_id")
try:
    validate_build_id(build_id)
except ValueError:
    print(f"ERROR: {label} invalid: {path}: unacceptable build_id {build_id!r}", file=sys.stderr)
    sys.exit(1)
print(build_id)
PY
)"; then
    exit 1
  fi
  printf '%s\n' "$out"
}

if [ "$BUILD_SET" -ne 0 ]; then
  BUILD_ID="$BUILD_ARG"
  BUILD_SOURCE="--build"
elif [ "$RELEASE_SET" -ne 0 ]; then
  BUILD_SOURCE="--release $RELEASE_ARG"
  BUILD_ID="$(read_build_id "artifacts/releases/$RELEASE_ARG.json" "release record")"
else
  BUILD_SOURCE="artifacts/releases/current.json"
  BUILD_ID="$(read_build_id "artifacts/releases/current.json" "release pointer")"
fi

BUILD_DIR="artifacts/models/$BUILD_ID"
if [ ! -d "$BUILD_DIR" ]; then
  echo "ERROR: build directory not found: $BUILD_DIR/ (build id '$BUILD_ID' from $BUILD_SOURCE)" >&2
  exit 1
fi

MISSING=0
for d in models models_compact_pruned models_gguf build; do
  if [ ! -d "$BUILD_DIR/$d" ]; then
    echo "ERROR: missing directory: $BUILD_DIR/$d/" >&2
    MISSING=1
  fi
done
for f in README.md build/README.md; do
  if [ ! -f "$BUILD_DIR/$f" ]; then
    echo "ERROR: missing required file: $BUILD_DIR/$f" >&2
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
  print_cmd "$BUILD_DIR/models" models
  print_cmd "$BUILD_DIR/models_compact_pruned" models_compact_pruned
  print_cmd "$BUILD_DIR/models_gguf" models_gguf
  print_cmd "$BUILD_DIR/build" build
  print_cmd "$BUILD_DIR/README.md" README.md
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
echo "Build  : $BUILD_ID ($BUILD_SOURCE)"
echo "Source : $BUILD_DIR/"
echo "Private: $BUILD_DIR/build.json (required; validated against payload; never uploaded)"
echo

echo "Validating private build manifest against public payload (full hash verification)..."
if ! "$PY" -m mita.model.build_manifest validate --build-dir "$BUILD_DIR"; then
  echo "ERROR: private build manifest validation failed for $BUILD_DIR/build.json; nothing was uploaded." >&2
  exit 1
fi
echo "Manifest validation passed."
echo

if [ "$YES" -ne 1 ]; then
  echo "Mode   : DRY RUN - no upload. Pass --yes to upload."
  echo
  echo "Run from: $ROOT"
  print_all_cmds
  echo
  echo "Scope  : allowlisted items only; private build.json validated against payload and never uploaded; no other files uploaded."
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

upload_item "$BUILD_DIR/models" models 1
upload_item "$BUILD_DIR/models_compact_pruned" models_compact_pruned 2
upload_item "$BUILD_DIR/models_gguf" models_gguf 3
upload_item "$BUILD_DIR/build" build 4
upload_item "$BUILD_DIR/README.md" README.md 5

echo "DONE: uploaded allowlisted artifacts from $BUILD_DIR/ to $REPO_ID"
