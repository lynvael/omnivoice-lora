#!/usr/bin/env bash
# cmake_omivoice_lora.bash — rebuild the lynvael/omnivoice.cpp fork checkout (branch mita).
#
# Release + Ninja + Vulkan (MSYS2 ucrt64). Runnable from any cwd: resolves
# vendor/omnivoice.cpp relative to the repo root ($0-based, so it also works
# under busybox/ash shells that lack BASH_SOURCE).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENDOR_DIR="$ROOT/vendor/omnivoice.cpp"

if [ ! -f "$VENDOR_DIR/CMakeLists.txt" ]; then
    echo "cmake_omivoice_lora.bash: missing $VENDOR_DIR/CMakeLists.txt" >&2
    exit 1
fi

cd "$VENDOR_DIR"

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON \
  -DCMAKE_C_COMPILER=C:/msys64/ucrt64/bin/gcc.exe \
  -DCMAKE_CXX_COMPILER=C:/msys64/ucrt64/bin/g++.exe \
  -DCMAKE_PREFIX_PATH=C:/msys64/ucrt64
cmake --build build -j 16
