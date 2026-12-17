#!/usr/bin/env bash
# cmake_omivoice_lora.bash — rebuild the patched omnivoice.cpp fork.
#
# Release + Ninja + Vulkan (MSYS2 ucrt64). Runnable from any cwd: resolves
# vendor/omnivoice.cpp relative to this script's location ($0-based, so it
# also works under busybox/ash shells that lack BASH_SOURCE). Also works
# when copied into vendor/omnivoice.cpp itself (builds that checkout).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ -f "$SCRIPT_DIR/vendor/omnivoice.cpp/CMakeLists.txt" ]; then
    VENDOR_DIR="$SCRIPT_DIR/vendor/omnivoice.cpp"
elif [ -f "$SCRIPT_DIR/CMakeLists.txt" ]; then
    VENDOR_DIR="$SCRIPT_DIR"
else
    echo "cmake_omivoice_lora.bash: no omnivoice.cpp CMakeLists.txt found next to this script" >&2
    exit 1
fi

cd "$VENDOR_DIR"

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON \
  -DCMAKE_C_COMPILER=C:/msys64/ucrt64/bin/gcc.exe \
  -DCMAKE_CXX_COMPILER=C:/msys64/ucrt64/bin/g++.exe \
  -DCMAKE_PREFIX_PATH=C:/msys64/ucrt64
cmake --build build -j 16
