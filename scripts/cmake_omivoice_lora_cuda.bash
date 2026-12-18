#!/usr/bin/env bash
# cmake_omivoice_lora_cuda.bash — rebuild the pinned lynvael/omnivoice.cpp checkout
# (branch mita) with the CUDA backend.
#
# Works on Windows (Git Bash / MSYS2 or a bash shell with cmd.exe: loads vcvars64.bat
# for MSVC cl.exe and builds with Ninja + nvcc) and on Linux (gcc/g++ host compiler +
# nvcc). Assumes vendor/omnivoice.cpp is already cloned at the pinned fork commit
# (no clone here, no patches). Runnable from any cwd.
#
# Release + Ninja + GGML_CUDA=ON into vendor/omnivoice.cpp/build-cuda; the Vulkan
# build/ tree is never touched. CUDA_ARCH env override (default 86 = RTX 3060 Ti
# sm_86). BUILD_JOBS env override. On Windows VCVARS64 can point at vcvars64.bat.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENDOR_DIR="$ROOT/vendor/omnivoice.cpp"
CUDA_ARCH="${CUDA_ARCH:-86}"
CUDA_ARCH="$(printf '%s' "$CUDA_ARCH" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')"
CUDA_ARCH_RE='^(native|all|all-major|[0-9]+[af]?(-real|-virtual)?(;[0-9]+[af]?(-real|-virtual)?)*)$'

if ! printf '%s\n' "$CUDA_ARCH" | grep -Eq "$CUDA_ARCH_RE"; then
    echo "cmake_omivoice_lora_cuda.bash: invalid CUDA_ARCH='$CUDA_ARCH' (expected 'native', 'all', 'all-major', or a CMake architecture list like '86', '86-real', or '75-virtual;86-real')." >&2
    exit 1
fi

is_positive_int() {
    case "$1" in
        ''|*[!0-9]*) return 1 ;;
    esac
    [ "$1" -gt 0 ] 2>/dev/null
}

if [ -n "${BUILD_JOBS:-}" ] && ! is_positive_int "$BUILD_JOBS"; then
    echo "cmake_omivoice_lora_cuda.bash: invalid BUILD_JOBS='$BUILD_JOBS' (positive integer required)." >&2
    exit 1
fi

if [ ! -f "$VENDOR_DIR/CMakeLists.txt" ]; then
    echo "cmake_omivoice_lora_cuda.bash: missing $VENDOR_DIR/CMakeLists.txt (clone the fork at the pinned commit first)" >&2
    exit 1
fi

if [ -f "$VENDOR_DIR/build-cuda/CMakeCache.txt" ] && ! grep -q '^GGML_CUDA:BOOL=ON' "$VENDOR_DIR/build-cuda/CMakeCache.txt"; then
    echo "cmake_omivoice_lora_cuda.bash: build-cuda/CMakeCache.txt is not a CUDA cache; refusing to reuse it. Remove/rename it or use the Python helper with --fresh." >&2
    exit 1
fi

to_win_path() {
    if command -v cygpath >/dev/null 2>&1; then
        cygpath -w "$1"
    else
        printf '%s' "$1" | sed 's|/|\\|g'
    fi
}

to_local_path() {
    if command -v cygpath >/dev/null 2>&1; then
        cygpath -u "$1"
    else
        printf '%s' "$1" | sed 's|\\|/|g'
    fi
}

to_cmake_path() {
    printf '%s' "$1" | sed 's|\\|/|g'
}

quote_for_cmd() {
    # Quoted value expanded by cmd.exe through an environment variable; keeps the
    # command string passed to cmd.exe free of embedded quote-escaping problems.
    printf '"%s"' "$1"
}

run_cmd() {
    if command -v cygpath >/dev/null 2>&1; then
        MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' cmd.exe /d /s /c "$1"
    else
        cmd.exe /d /s /c "$1"
    fi
}

require_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "cmake_omivoice_lora_cuda.bash: $1 not found on PATH. $2" >&2
        exit 1
    fi
}

version_gt() {
    # True when dotted numeric version $1 > $2 (e.g. 13.10 > 13.2).
    a="$1"
    b="$2"
    while [ -n "$a" ] || [ -n "$b" ]; do
        case "$a" in
            *.*) a1="${a%%.*}"; a="${a#*.}" ;;
            '') a1=0 ;;
            *) a1="$a"; a="" ;;
        esac
        case "$b" in
            *.*) b1="${b%%.*}"; b="${b#*.}" ;;
            '') b1=0 ;;
            *) b1="$b"; b="" ;;
        esac
        if [ "$a1" -gt "$b1" ] 2>/dev/null; then return 0; fi
        if [ "$a1" -lt "$b1" ] 2>/dev/null; then return 1; fi
    done
    return 1
}

OS_NAME="$(uname -s)"
case "$OS_NAME" in
    Linux*)
        require_cmd cmake "Install cmake (Ubuntu/Debian: sudo apt-get install -y cmake)."
        require_cmd ninja "Install ninja-build (Ubuntu/Debian: sudo apt-get install -y ninja-build)."

        CC_BIN="${CC:-}"
        CXX_BIN="${CXX:-}"
        if [ -z "$CC_BIN" ]; then CC_BIN="$(command -v gcc || true)"; fi
        if [ -z "$CXX_BIN" ]; then CXX_BIN="$(command -v g++ || true)"; fi
        if [ -z "$CC_BIN" ] || [ -z "$CXX_BIN" ]; then
            echo "cmake_omivoice_lora_cuda.bash: gcc/g++ host compilers not found. Install build-essential or set CC/CXX." >&2
            exit 1
        fi

        NVCC=""
        if [ -n "${CUDA_PATH:-}" ] && [ -x "$CUDA_PATH/bin/nvcc" ]; then
            NVCC="$CUDA_PATH/bin/nvcc"
        elif command -v nvcc >/dev/null 2>&1; then
            NVCC="$(command -v nvcc)"
        elif [ -x /usr/local/cuda/bin/nvcc ]; then
            NVCC=/usr/local/cuda/bin/nvcc
        fi
        if [ -z "$NVCC" ]; then
            echo "cmake_omivoice_lora_cuda.bash: nvcc not found. Install the NVIDIA CUDA Toolkit (Ubuntu/Debian: sudo apt-get install -y nvidia-cuda-toolkit, or NVIDIA's CUDA repo/.run installer) and ensure nvcc is on PATH or at /usr/local/cuda/bin/nvcc." >&2
            exit 1
        fi
        CUDA_ROOT="$(cd "$(dirname "$NVCC")/.." && pwd)"

        BUILD_JOBS="${BUILD_JOBS:-$(nproc 2>/dev/null || echo 16)}"
        if ! is_positive_int "$BUILD_JOBS"; then
            echo "cmake_omivoice_lora_cuda.bash: invalid BUILD_JOBS='$BUILD_JOBS' (positive integer required)." >&2
            exit 1
        fi

        cd "$VENDOR_DIR"
        echo "[..] CUDA arch: $CUDA_ARCH (override with CUDA_ARCH env)"
        cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
          -DCMAKE_C_COMPILER="$CC_BIN" -DCMAKE_CXX_COMPILER="$CXX_BIN" \
          -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
          -DCUDAToolkit_ROOT="$CUDA_ROOT"
        cmake --build build-cuda -j "$BUILD_JOBS"
        ;;
    Windows_NT*|MINGW*|MSYS*|CYGWIN*)
        require_cmd cmake "Install CMake (or MSYS2 package mingw-w64-ucrt-x86_64-cmake) and retry."
        require_cmd ninja "Install Ninja (or MSYS2 package mingw-w64-ucrt-x86_64-ninja) and retry."
        require_cmd cmd.exe "Run from Windows with cmd.exe available."

        PF_WIN="$(printenv 'ProgramFiles' 2>/dev/null || true)"
        PF86_WIN="$(printenv 'ProgramFiles(x86)' 2>/dev/null || true)"
        if [ -z "$PF_WIN" ]; then PF_WIN='C:\Program Files'; fi
        if [ -z "$PF86_WIN" ]; then PF86_WIN='C:\Program Files (x86)'; fi
        PF_LOCAL="$(to_local_path "$PF_WIN")"
        PF86_LOCAL="$(to_local_path "$PF86_WIN")"

        # Locate vcvars64.bat: VCVARS64/VS env override, vswhere, common VS layouts.
        VCVARS_LOCAL=""
        if [ -n "${VCVARS64:-}" ]; then
            CAND_LOCAL="$(to_local_path "$VCVARS64")"
            if [ -f "$CAND_LOCAL" ]; then
                VCVARS_LOCAL="$CAND_LOCAL"
            elif [ -f "$VCVARS64" ]; then
                VCVARS_LOCAL="$VCVARS64"
            else
                echo "cmake_omivoice_lora_cuda.bash: VCVARS64=$VCVARS64 does not exist." >&2
                exit 1
            fi
        fi
        if [ -z "$VCVARS_LOCAL" ] && [ -n "${VSINSTALLDIR:-}" ]; then
            CAND_LOCAL="$(to_local_path "$VSINSTALLDIR")/VC/Auxiliary/Build/vcvars64.bat"
            if [ -f "$CAND_LOCAL" ]; then VCVARS_LOCAL="$CAND_LOCAL"; fi
        fi
        if [ -z "$VCVARS_LOCAL" ] && [ -n "${VCINSTALLDIR:-}" ]; then
            CAND_LOCAL="$(to_local_path "$VCINSTALLDIR")/Auxiliary/Build/vcvars64.bat"
            if [ -f "$CAND_LOCAL" ]; then VCVARS_LOCAL="$CAND_LOCAL"; fi
        fi
        if [ -z "$VCVARS_LOCAL" ]; then
            VSWHERE="$PF86_LOCAL/Microsoft Visual Studio/Installer/vswhere.exe"
            if [ ! -f "$VSWHERE" ]; then
                VSWHERE="$PF_LOCAL/Microsoft Visual Studio/Installer/vswhere.exe"
            fi
            if [ -f "$VSWHERE" ]; then
                VSWHERE_OUT="$("$VSWHERE" -latest -products '*' \
                    -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 \
                    -find 'VC\Auxiliary\Build\vcvars64.bat' 2>/dev/null | tr -d '\r' || true)"
                if [ -n "$VSWHERE_OUT" ]; then
                    VSWHERE_LINE="$(printf '%s\n' "$VSWHERE_OUT" | head -n 1)"
                    CAND_LOCAL="$(to_local_path "$VSWHERE_LINE")"
                    if [ -f "$CAND_LOCAL" ]; then VCVARS_LOCAL="$CAND_LOCAL"; fi
                fi
            fi
        fi
        if [ -z "$VCVARS_LOCAL" ]; then
            for YEAR in 18 2022 2019; do
                for BASE in "$PF_LOCAL/Microsoft Visual Studio/$YEAR" "$PF86_LOCAL/Microsoft Visual Studio/$YEAR"; do
                    for CAND_LOCAL in "$BASE"/*/VC/Auxiliary/Build/vcvars64.bat; do
                        if [ -f "$CAND_LOCAL" ]; then VCVARS_LOCAL="$CAND_LOCAL"; break; fi
                    done
                    if [ -n "$VCVARS_LOCAL" ]; then break; fi
                done
                if [ -n "$VCVARS_LOCAL" ]; then break; fi
            done
        fi
        if [ -z "$VCVARS_LOCAL" ] && [ -f "$PF_LOCAL/BuildTools/VC/Auxiliary/Build/vcvars64.bat" ]; then
            VCVARS_LOCAL="$PF_LOCAL/BuildTools/VC/Auxiliary/Build/vcvars64.bat"
        fi
        if [ -z "$VCVARS_LOCAL" ]; then
            echo "cmake_omivoice_lora_cuda.bash: vcvars64.bat not found. Install Visual Studio Build Tools with the \"Desktop development with C++\" workload (MSVC v143+ x64), or set VCVARS64 to the full path of vcvars64.bat." >&2
            exit 1
        fi

        # Locate nvcc.exe: CUDA_PATH, newest default CUDA install dir, then PATH.
        NVCC_LOCAL=""
        if [ -n "${CUDA_PATH:-}" ]; then
            CAND_ROOT="$(to_local_path "$CUDA_PATH")"
            if [ -x "$CAND_ROOT/bin/nvcc.exe" ]; then
                NVCC_LOCAL="$CAND_ROOT/bin/nvcc.exe"
            fi
        fi
        if [ -z "$NVCC_LOCAL" ]; then
            CUDA_BASE="$PF_LOCAL/NVIDIA GPU Computing Toolkit/CUDA"
            BEST_CUDA_VERSION=""
            for CAND_ROOT in "$CUDA_BASE"/v*; do
                if [ -x "$CAND_ROOT/bin/nvcc.exe" ]; then
                    CAND_VERSION="${CAND_ROOT##*/v}"
                    if [ -z "$NVCC_LOCAL" ] || version_gt "$CAND_VERSION" "$BEST_CUDA_VERSION"; then
                        NVCC_LOCAL="$CAND_ROOT/bin/nvcc.exe"
                        BEST_CUDA_VERSION="$CAND_VERSION"
                    fi
                fi
            done
        fi
        if [ -z "$NVCC_LOCAL" ] && command -v nvcc.exe >/dev/null 2>&1; then
            NVCC_LOCAL="$(command -v nvcc.exe)"
        fi
        if [ -z "$NVCC_LOCAL" ] && command -v nvcc >/dev/null 2>&1; then
            NVCC_LOCAL="$(command -v nvcc)"
        fi
        if [ -z "$NVCC_LOCAL" ]; then
            echo "cmake_omivoice_lora_cuda.bash: nvcc.exe not found. Install the NVIDIA CUDA Toolkit matching the GPU driver and ensure nvcc.exe is on PATH or set CUDA_PATH (default: C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v*)." >&2
            exit 1
        fi
        CUDA_ROOT_LOCAL="$(cd "$(dirname "$NVCC_LOCAL")/.." && pwd)"

        VENDOR_Q="$(quote_for_cmd "$(to_win_path "$VENDOR_DIR")")"
        VCVARS64_Q="$(quote_for_cmd "$(to_win_path "$VCVARS_LOCAL")")"
        CMAKE_Q="$(quote_for_cmd "$(to_win_path "$(command -v cmake)")")"
        export VENDOR_Q VCVARS64_Q CMAKE_Q

        CL_WIN=""
        VCVARS_PATH_LINE="$(run_cmd "call %VCVARS64_Q% >nul && set PATH" 2>/dev/null | tr -d '\r' | grep -i '^PATH=' | head -n 1 || true)"
        if [ -n "$VCVARS_PATH_LINE" ]; then
            OLD_IFS="$IFS"
            IFS=';'
            for DIR_WIN in ${VCVARS_PATH_LINE#*=}; do
                DIR_LOCAL="$(to_local_path "$DIR_WIN")"
                if [ -f "$DIR_LOCAL/cl.exe" ]; then
                    CL_WIN="$DIR_WIN/cl.exe"
                    break
                fi
            done
            IFS="$OLD_IFS"
        fi
        if [ -z "$CL_WIN" ]; then
            echo "cmake_omivoice_lora_cuda.bash: failed to initialize MSVC cl.exe from $VCVARS_LOCAL. Repair Visual Studio Build Tools (Desktop development with C++) or set VCVARS64." >&2
            exit 1
        fi
        CL_OPT_Q="$(quote_for_cmd "$(to_cmake_path "$CL_WIN")")"
        NVCC_OPT_Q="$(quote_for_cmd "$(to_cmake_path "$(to_win_path "$NVCC_LOCAL")")")"
        CUDA_ROOT_OPT_Q="$(quote_for_cmd "$(to_cmake_path "$(to_win_path "$CUDA_ROOT_LOCAL")")")"
        export CL_OPT_Q NVCC_OPT_Q CUDA_ROOT_OPT_Q

        BUILD_JOBS="${BUILD_JOBS:-${NUMBER_OF_PROCESSORS:-16}}"
        if ! is_positive_int "$BUILD_JOBS"; then
            echo "cmake_omivoice_lora_cuda.bash: invalid BUILD_JOBS='$BUILD_JOBS' (positive integer required)." >&2
            exit 1
        fi
        echo "[..] CUDA arch: $CUDA_ARCH (override with CUDA_ARCH env)"
        BUILD_CMD="call %VCVARS64_Q% >nul && cd /d %VENDOR_Q% && %CMAKE_Q% -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_C_COMPILER=%CL_OPT_Q% -DCMAKE_CXX_COMPILER=%CL_OPT_Q% -DCMAKE_CUDA_COMPILER=%NVCC_OPT_Q% -DCMAKE_CUDA_HOST_COMPILER=%CL_OPT_Q% -DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH -DCUDAToolkit_ROOT=%CUDA_ROOT_OPT_Q% && %CMAKE_Q% --build build-cuda -j $BUILD_JOBS"
        if ! run_cmd "$BUILD_CMD"; then
            echo "cmake_omivoice_lora_cuda.bash: CUDA configure/build failed (see output above)." >&2
            exit 1
        fi
        echo "[ok] CUDA build finished: $VENDOR_DIR/build-cuda"
        ;;
    *)
        echo "cmake_omivoice_lora_cuda.bash: unsupported OS '$OS_NAME' (expected Linux or Windows Git Bash/MSYS2)." >&2
        exit 1
        ;;
esac
