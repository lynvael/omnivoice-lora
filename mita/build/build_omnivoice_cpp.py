#!/usr/bin/env python3
"""Reproducible build of the lynvael/omnivoice.cpp fork (branch mita).

Usage: python -m mita.build.build_omnivoice_cpp [--vendor-dir DIR] [--build-dir DIR]
       [--package DIR] [--cpu | --cuda [--cuda-arch ARCH]] [--fresh]
       [--install-deps] [--jobs N] [--skip-verify]

Clones vendor/omnivoice.cpp from the fork at a pinned commit (no patch is applied),
builds with Ninja Release and verifies usage banners. The default backend stays Vulkan
(-DGGML_VULKAN=ON, MSYS2 ucrt64 gcc/g++ on Windows / system gcc/g++ on Linux); --cpu
builds GGML_VULKAN=OFF.

--cuda builds -DGGML_CUDA=ON. On Windows it uses MSVC cl.exe loaded from vcvars64.bat
(never the MSYS2 gcc/g++ toolchain) plus CUDA Toolkit nvcc; on Linux it keeps the
gcc/g++ host compiler and adds nvcc. CUDA builds use <vendor-dir>/build-cuda by default
so the Vulkan build tree in <vendor-dir>/build is never reconfigured or clobbered.

CUDA architecture: default 86 (sm_86, RTX 3060 Ti) passed as
-DCMAKE_CUDA_ARCHITECTURES=86; override with --cuda-arch (e.g. native, 89-real, or
"75-virtual;86-real"). This is deliberate: vendor/omnivoice.cpp/CMakeLists.txt otherwise
defaults CMAKE_CUDA_ARCHITECTURES to a multi-arch fat binary (75-virtual;80-virtual;
86-real;89-real;120a-real;121a-real on CUDA >= 12.8), and ggml-cuda's GGML_NATIVE/native
path only applies when CMAKE_CUDA_ARCHITECTURES is unset. An explicit value makes the
build deterministic and faster on the target GPU; --cuda-arch native detects GPUs at
configure time.

Release packaging never writes implicitly: --package DIR requires an explicit leaf package
directory, e.g. artifacts/models/<new-build-id>/build/<platform>-<arch>/<backend>
(vulkan/cpu/cuda). Packaging refuses destinations overlapping a promoted build referenced
by artifacts/releases/*.json (including artifacts/models/<build-id>); package into a new,
unpromoted build ID instead and never modify a promoted build in place.
Windows CUDA packages bundle the CUDA runtime DLLs (cudart/cublas/cublasLt) and use the
MSVC runtime instead of the MSYS2 DLLs. Never runs `git commit`; the pinned tree is
expected to be clean (local edits are warned about).
"""

import argparse
import datetime
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mita import paths  # noqa: E402

REPO_URL = "https://github.com/lynvael/omnivoice.cpp.git"
FORK_SLUG = "lynvael/omnivoice.cpp"
FORK_BRANCH = "mita"
PINNED_SHA = "bb78480212d88ba88463d3445109caacb5be68ea"
# Provenance only: upstream project and base commit the fork is derived from.
UPSTREAM_URL = "https://github.com/ServeurpersoCom/omnivoice.cpp.git"
UPSTREAM_SLUG = "ServeurpersoCom/omnivoice.cpp"
UPSTREAM_SHA = "c86095415d1b5d7983f8892799e0992a9dbce5e9"
# Recorded ggml submodule commit at PINNED_SHA; only needed for shallow-fetch fallback
GGML_SHA = "9b044a1dabb929ba14444fab3fdff5ddebe067ee"

IS_WINDOWS = sys.platform == "win32"
EXE_SUFFIX = ".exe" if IS_WINDOWS else ""

ROOT = paths.repo_root()

BINARIES = ["omnivoice-tts", "tts-server", "quantize", "omnivoice-codec"]
BACKENDS = ("vulkan", "cpu", "cuda")
# Chosen for this project's RTX 3060 Ti (compute capability 8.6); override via --cuda-arch.
DEFAULT_CUDA_ARCH = "86"

PACMAN = r"C:/msys64/usr/bin/pacman.exe"
PACMAN_PKGS = [
    "mingw-w64-ucrt-x86_64-cmake",
    "mingw-w64-ucrt-x86_64-gcc",
    "mingw-w64-ucrt-x86_64-ninja",
    "mingw-w64-ucrt-x86_64-shaderc",
    "mingw-w64-ucrt-x86_64-spirv-headers",
    "mingw-w64-ucrt-x86_64-vulkan-headers",
    "mingw-w64-ucrt-x86_64-vulkan-loader",
]

LINUX_APT_PKGS = ["build-essential", "cmake", "ninja-build", "git", "libvulkan-dev", "glslc", "spirv-headers"]

MSYS2_RUNTIME_DLLS = ["libgcc_s_seh-1.dll", "libgomp-1.dll", "libstdc++-6.dll", "libwinpthread-1.dll"]
CUDA_RUNTIME_DLL_PATTERNS = ("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll")

_CUDA_ARCH_TOKEN = r"\d+[af]?(?:-(?:real|virtual))?"
CUDA_ARCH_RE = re.compile(rf"^(?:native|all|all-major|{_CUDA_ARCH_TOKEN}(?:;{_CUDA_ARCH_TOKEN})*)$")


@dataclass
class ToolchainInfo:
    backend: str
    cc: str
    cxx: str
    prefix: str | None = None
    sysroot: Path | None = None
    cuda_nvcc: str | None = None
    cuda_root: Path | None = None
    cuda_bin: Path | None = None
    cuda_arch: str | None = None
    env: dict[str, str] | None = None


def run(cmd, **kw):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], **kw)


def normalize_exit(code):
    # clamp negative/odd subprocess codes into the valid sys.exit range 1..125
    if not isinstance(code, int) or code <= 0 or code > 125:
        return 1
    return code


def die(msg, code=2) -> NoReturn:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(normalize_exit(code))


def git(vendor, *args, **kw):
    return run(["git", "-C", str(vendor), *args], **kw)


def sha256_file(path: Path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_backend(cpu: bool, cuda: bool) -> str:
    """Resolve the backend from the CLI flags; default stays Vulkan."""
    if cpu and cuda:
        raise ValueError("--cpu and --cuda are mutually exclusive")
    if cuda:
        return "cuda"
    if cpu:
        return "cpu"
    return "vulkan"


def validate_cuda_arch(value: str) -> str:
    """Validate a CMAKE_CUDA_ARCHITECTURES value (single arch, real/virtual, or list)."""
    value = value.strip()
    if not value:
        raise ValueError("empty CUDA architecture")
    if not CUDA_ARCH_RE.match(value):
        raise ValueError(
            "expected 'native', 'all', 'all-major', or a CMake architecture list like "
            "'86', '86-real', or '75-virtual;86-real'"
        )
    return value


def default_build_dir(vendor: Path, backend: str) -> Path:
    """CUDA gets a separate tree so the Vulkan build cache is never clobbered."""
    return vendor / ("build-cuda" if backend == "cuda" else "build")


def resolve_build_dir(vendor: Path, backend: str, build_dir: str | None) -> Path:
    if build_dir:
        return Path(build_dir).resolve()
    return default_build_dir(vendor, backend).resolve()


def default_pkg_name():
    plat = {"win32": "windows", "linux": "linux", "darwin": "macos"}.get(sys.platform, sys.platform)
    machine = platform.machine().lower()
    arch = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(machine, machine)
    return f"{plat}-{arch}"


def parse_cmake_cache_backend(cache_text: str) -> str | None:
    """Read the ggml backend selection from CMakeCache.txt text."""
    values: dict[str, bool] = {}
    for line in cache_text.splitlines():
        match = re.match(r"^(GGML_CUDA|GGML_VULKAN):[A-Z]+=(.*)$", line.strip())
        if match:
            values[match.group(1)] = match.group(2).strip().upper() in {"ON", "1", "TRUE", "YES"}
    if "GGML_CUDA" not in values and "GGML_VULKAN" not in values:
        return None
    if values.get("GGML_CUDA"):
        return "cuda"
    if values.get("GGML_VULKAN"):
        return "vulkan"
    return "cpu"


def cache_backend_conflict(cache_text: str, backend: str) -> tuple[str, str] | None:
    """Return ('error' | 'warn', message) if the cache belongs to another backend."""
    cache_backend = parse_cmake_cache_backend(cache_text)
    if cache_backend is None or cache_backend == backend:
        return None
    if "cuda" in (cache_backend, backend):
        message = (
            f"build directory contains a {cache_backend} CMake cache "
            f"(GGML_CUDA={'ON' if cache_backend == 'cuda' else 'OFF'}, "
            f"GGML_VULKAN={'ON' if cache_backend == 'vulkan' else 'OFF'}), "
            f"refusing to reconfigure it for {backend}; use a separate --build-dir "
            "(the --cuda default is <vendor-dir>/build-cuda)"
        )
        return ("error", message)
    message = (
        f"build directory contains a {cache_backend} CMake cache; reconfiguring it "
        f"for {backend} (use --fresh or a separate --build-dir to avoid stale objects)"
    )
    return ("warn", message)


def check_build_cache(build: Path, backend: str) -> None:
    cache = build / "CMakeCache.txt"
    if not cache.is_file():
        return
    text = cache.read_text(encoding="utf-8", errors="replace")
    conflict = cache_backend_conflict(text, backend)
    if conflict is None:
        return
    severity, message = conflict
    if severity == "error":
        die(f"{build}: {message}")
    print(f"[warn] {build}: {message}")


def env_get(env: Mapping[str, str], key: str) -> str | None:
    """Case-insensitive env lookup (Windows environment keys are case-insensitive)."""
    if key in env:
        return env[key]
    lower = key.lower()
    for k, v in env.items():
        if k.lower() == lower:
            return v
    return None


def merge_env(base: Mapping[str, str], overrides: Mapping[str, str]) -> dict[str, str]:
    """Merge env overriding case-insensitively (keeps a single Path/PATH entry)."""
    merged = dict(base)
    upper_to_key = {k.upper(): k for k in merged}
    for k, v in overrides.items():
        old = upper_to_key.pop(k.upper(), None)
        if old is not None and old != k:
            merged.pop(old, None)
        merged[k] = v
        upper_to_key[k.upper()] = k
    return merged


def prepend_env_path(env: Mapping[str, str], name: str, dirs: list[str]) -> dict[str, str]:
    current = env_get(env, name) or ""
    parts = [str(d) for d in dirs if str(d)]
    if current:
        parts.append(current)
    return merge_env(env, {name: os.pathsep.join(parts)})


def parse_cmd_set_output(output: str) -> dict[str, str]:
    """Parse `cmd /c set` output into an env dict (skips `=C:=...` pseudo-vars)."""
    parsed: dict[str, str] = {}
    for raw in output.splitlines():
        line = raw.rstrip("\r")
        if "=" not in line or line.startswith("="):
            continue
        key, value = line.split("=", 1)
        if not key or any(ch.isspace() for ch in key):
            continue
        parsed[key] = value
    return parsed


def find_vcvars64(env: Mapping[str, str] | None = None) -> Path | None:
    """Locate vcvars64.bat via VCVARS64/VS env overrides, vswhere, or common paths."""
    env = os.environ if env is None else env
    override = env_get(env, "VCVARS64")
    if override:
        path = Path(override).expanduser()
        if path.is_file():
            return path
        raise FileNotFoundError(f"VCVARS64={override!r} does not point to a file")
    if not IS_WINDOWS:
        return None
    for var, rel in (
        ("VSINSTALLDIR", Path("VC") / "Auxiliary" / "Build" / "vcvars64.bat"),
        ("VCINSTALLDIR", Path("Auxiliary") / "Build" / "vcvars64.bat"),
    ):
        base = env_get(env, var)
        if base:
            candidate = Path(base) / rel
            if candidate.is_file():
                return candidate
    for pf_var, default in (("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                            ("ProgramFiles", r"C:\Program Files")):
        pf = env_get(env, pf_var) or default
        vswhere = Path(pf) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        if not vswhere.is_file():
            continue
        try:
            proc = subprocess.run(
                [str(vswhere), "-latest", "-products", "*",
                 "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                 "-find", r"VC\Auxiliary\Build\vcvars64.bat"],
                capture_output=True, text=True, timeout=15,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        for line in proc.stdout.splitlines():
            candidate = Path(line.strip())
            if line.strip() and candidate.is_file():
                return candidate
    roots = []
    for pf_var, default in (("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                            ("ProgramFiles", r"C:\Program Files")):
        pf = env_get(env, pf_var) or default
        roots.append(Path(pf) / "Microsoft Visual Studio")
    patterns = (
        "18/*/VC/Auxiliary/Build/vcvars64.bat",
        "2022/*/VC/Auxiliary/Build/vcvars64.bat",
        "2019/*/VC/Auxiliary/Build/vcvars64.bat",
        "*/*/VC/Auxiliary/Build/vcvars64.bat",
    )
    for base in roots:
        if not base.is_dir():
            continue
        for pattern in patterns:
            matches = sorted(p for p in base.glob(pattern) if p.is_file())
            if matches:
                return matches[-1]
    extra = Path(r"C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat")
    if extra.is_file():
        return extra
    return None


def vcvars_environment(vcvars: Path, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Run vcvars64.bat once and return the resulting process environment."""
    base = dict(os.environ if base_env is None else base_env)
    # Raw command line: list2cmdline would escape the nested quotes cmd.exe needs.
    cmdline = f'cmd.exe /d /s /c "call "{vcvars}" >nul && set"'
    try:
        proc = subprocess.run(cmdline, capture_output=True, text=True, env=base, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"could not run {vcvars}: {exc}") from exc
    if proc.returncode != 0:
        detail = [ln.strip() for ln in (proc.stderr or proc.stdout or "").splitlines() if ln.strip()]
        tail = detail[-1] if detail else f"exit {proc.returncode}"
        raise RuntimeError(f"vcvars64.bat failed ({vcvars}): {tail}")
    parsed = parse_cmd_set_output(proc.stdout)
    if not any(k.upper() == "PATH" for k in parsed):
        raise RuntimeError(f"vcvars64.bat did not set PATH ({vcvars})")
    return merge_env(base, parsed)


def find_nvcc_in_root(root: Path) -> Path | None:
    candidates = (
        root / "bin" / "nvcc.exe",
        root / "bin" / "nvcc",
        root / "bin" / "x64" / "nvcc.exe",
        root / "bin" / "x64" / "nvcc",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def toolkit_root_from_nvcc(nvcc: Path) -> Path:
    parent = nvcc.parent
    if parent.name.lower() == "x64" and parent.parent.name.lower() == "bin":
        return parent.parent.parent
    if parent.name.lower() == "bin":
        return parent.parent
    return parent.parent


def _version_key(path: Path) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", path.name))


def find_cuda_toolkit(env: Mapping[str, str] | None = None) -> tuple[Path, Path] | None:
    """Return (nvcc path, toolkit root) from env overrides, default dirs, or PATH."""
    env = os.environ if env is None else env
    for var in ("CUDA_PATH", "CUDAToolkit_ROOT", "CUDA_HOME"):
        value = env_get(env, var)
        if value:
            root = Path(value).expanduser()
            nvcc = find_nvcc_in_root(root)
            if nvcc is not None:
                return nvcc, toolkit_root_from_nvcc(nvcc)
    if IS_WINDOWS:
        pf = env_get(env, "ProgramFiles") or r"C:\Program Files"
        cuda_base = Path(pf) / "NVIDIA GPU Computing Toolkit" / "CUDA"
        if cuda_base.is_dir():
            dirs = sorted((d for d in cuda_base.iterdir() if d.is_dir()),
                          key=_version_key, reverse=True)
            for root in dirs:
                nvcc = find_nvcc_in_root(root)
                if nvcc is not None:
                    return nvcc, toolkit_root_from_nvcc(nvcc)
    path_env = env_get(env, "PATH")
    if path_env:
        nvcc_which = shutil.which("nvcc", path=path_env) or shutil.which("nvcc.exe", path=path_env)
        if nvcc_which:
            nvcc = Path(nvcc_which)
            return nvcc, toolkit_root_from_nvcc(nvcc)
    if not IS_WINDOWS:
        nvcc = Path("/usr/local/cuda/bin/nvcc")
        if nvcc.is_file():
            return nvcc, toolkit_root_from_nvcc(nvcc)
    return None


def cuda_bin_dirs(root: Path | None, nvcc: str | None) -> list[Path]:
    """Directories that may hold CUDA runtime DLLs (Windows) or toolkit tools."""
    dirs: list[Path] = []
    if nvcc:
        dirs.append(Path(nvcc).parent)
    if root is not None:
        dirs.extend([root / "bin", root / "bin" / "x64"])
    unique: list[Path] = []
    seen: set[str] = set()
    for directory in dirs:
        key = str(directory).lower() if IS_WINDOWS else str(directory)
        if key not in seen:
            seen.add(key)
            unique.append(directory)
    return unique


_CUDA_DLL_VERSION_RE = re.compile(r"_(\d+)\.dll$", re.IGNORECASE)


def cuda_toolkit_major(cuda_root: Path | None) -> int | None:
    """Best-effort toolkit major from a directory name (e.g. .../CUDA/v13.5 -> 13)."""
    if cuda_root is None:
        return None
    match = re.search(r"v?(\d+)(?:\.\d+)*$", cuda_root.name)
    return int(match.group(1)) if match else None


def _cuda_dll_major(name: str) -> int | None:
    match = _CUDA_DLL_VERSION_RE.search(name)
    if not match:
        return None
    value = int(match.group(1))
    # CUDA 11 used cudart64_110.dll-style names (major+minor); 12/13 use _12/_13.
    return value // 10 if value >= 100 else value


def find_cuda_runtime_dlls(cuda_dirs: list[Path], major: int | None = None) -> list[Path]:
    """Locate the dynamic CUDA runtime DLLs required by a non-static ggml-cuda build.

    Selects one toolkit major version deterministically: the caller-supplied major
    (normally from the detected toolkit root), otherwise the single detected major,
    otherwise the highest detected major with a clear warning.
    """
    matches_by_pattern: dict[str, dict[str, Path]] = {}
    for pattern in CUDA_RUNTIME_DLL_PATTERNS:
        matches: dict[str, Path] = {}
        for directory in cuda_dirs:
            if directory.is_dir():
                for path in sorted(directory.glob(pattern)):
                    if path.is_file():
                        matches[path.name] = path
        if not matches:
            raise FileNotFoundError(
                f"CUDA runtime DLL {pattern} not found in: "
                + (", ".join(str(d) for d in cuda_dirs) or "(no CUDA bin dirs)")
            )
        matches_by_pattern[pattern] = matches

    found_majors = {
        dll_major
        for matches in matches_by_pattern.values()
        for name in matches
        if (dll_major := _cuda_dll_major(name)) is not None
    }
    if major is None and len(found_majors) > 1:
        major = max(found_majors)
        print("[warn] multiple CUDA runtime DLL versions found in "
              + ", ".join(str(d) for d in cuda_dirs)
              + f": selecting major version {major}")
    elif major is None and len(found_majors) == 1:
        major = next(iter(found_majors))

    found: dict[str, Path] = {}
    for pattern, matches in matches_by_pattern.items():
        candidates = sorted(matches.items())
        if major is not None:
            selected = [(name, path) for name, path in candidates if _cuda_dll_major(name) == major]
            if not selected:
                raise FileNotFoundError(
                    f"CUDA runtime DLL {pattern} for toolkit major version {major} not found in: "
                    + ", ".join(str(d) for d in cuda_dirs)
                    + f" (found: {', '.join(name for name, _ in candidates)})"
                )
            candidates = selected
        if len(candidates) > 1:
            print(f"[warn] multiple {pattern} candidates for CUDA major {major}: "
                  + ", ".join(name for name, _ in candidates)
                  + f"; using {candidates[0][0]}")
            candidates = candidates[:1]
        for name, path in candidates:
            found[name] = path
    return [found[name] for name in sorted(found)]


def msvc_redist_dirs(env: Mapping[str, str]) -> list[Path]:
    """Best-effort VS redistributable DLL dirs (used for verification PATH only)."""
    redist = env_get(env, "VCToolsRedistDir")
    if not redist:
        return []
    base = Path(redist) / "x64"
    if not base.is_dir():
        return []
    dirs: list[Path] = []
    for pattern in ("Microsoft.VC*.CRT", "Microsoft.VC*.OpenMP"):
        matches = sorted(p for p in base.glob(pattern) if p.is_dir())
        if matches:
            dirs.append(matches[-1])
    return dirs


def cuda_install_help(windows: bool | None = None) -> str:
    win = IS_WINDOWS if windows is None else windows
    if win:
        return "\n".join([
            "--install-deps with --cuda does not run pacman/apt: MSVC and the CUDA Toolkit",
            "are installed manually.",
            '  1) Visual Studio Build Tools with the "Desktop development with C++" workload',
            "     (MSVC v143+ x64, cl.exe): https://visualstudio.microsoft.com/visual-cpp-build-tools/",
            "     Installed elsewhere? Set VCVARS64=<full path to vcvars64.bat>.",
            "  2) NVIDIA CUDA Toolkit matching the GPU driver (RTX 3060 Ti = sm_86; driver",
            "     supports CUDA 13.4): https://developer.nvidia.com/cuda-downloads",
            "     Ensure nvcc.exe is on PATH or set CUDA_PATH.",
            "  Generic tools (cmake, ninja, git) must already be on PATH; this mode installs",
            "  nothing automatically and does not pull Vulkan packages. MSYS2 packages",
            "  mingw-w64-ucrt-x86_64-cmake and -ninja are fine for cmake/ninja.",
        ])
    return "\n".join([
        "--install-deps with --cuda does not run apt-get: the CUDA Toolkit and host",
        "toolchain are installed manually.",
        "  1) NVIDIA CUDA Toolkit (nvcc): distro package (Ubuntu/Debian:",
        "     sudo apt-get install -y nvidia-cuda-toolkit) or NVIDIA's CUDA repo/.run installer;",
        "     ensure nvcc is on PATH or at /usr/local/cuda/bin/nvcc.",
        "  2) Host tools: gcc/g++ (build-essential), cmake, ninja-build, git.",
    ])


def cuda_missing_tool_hint(backend: str, tool: str) -> str:
    if backend == "cuda":
        if IS_WINDOWS:
            if tool == "cmake":
                return ("cmake not on PATH: install CMake (https://cmake.org/download/) or "
                        "MSYS2 package mingw-w64-ucrt-x86_64-cmake")
            if tool == "ninja":
                return ("ninja not on PATH: install Ninja (https://ninja-build.org/) or "
                        "MSYS2 package mingw-w64-ucrt-x86_64-ninja")
            if tool == "git":
                return "git not on PATH: install Git for Windows (https://git-scm.com/download/win)"
        else:
            if tool == "cmake":
                return "cmake not on PATH: install cmake (Ubuntu/Debian: sudo apt-get install -y cmake)"
            if tool == "ninja":
                return ("ninja not on PATH: install ninja-build "
                        "(Ubuntu/Debian: sudo apt-get install -y ninja-build)")
            if tool == "git":
                return "git not on PATH: install git (Ubuntu/Debian: sudo apt-get install -y git)"
    return f"{tool} not on PATH"


def resolve_cuda_toolchain(cuda_arch: str) -> tuple[ToolchainInfo | None, list[str]]:
    """Discover CUDA prerequisites without exiting; returns (info, missing hints)."""
    missing: list[str] = []
    if shutil.which("cmake") is None:
        missing.append(cuda_missing_tool_hint("cuda", "cmake"))
    if shutil.which("ninja") is None:
        missing.append(cuda_missing_tool_hint("cuda", "ninja"))
    if IS_WINDOWS:
        vcvars: Path | None = None
        vcvars_error: str | None = None
        env: dict[str, str] | None = None
        cl: str | None = None
        try:
            vcvars = find_vcvars64()
        except FileNotFoundError as exc:
            vcvars_error = str(exc)
        if vcvars is None:
            reason = f" ({vcvars_error})" if vcvars_error else ""
            missing.append(
                f"MSVC x64 toolchain (vcvars64.bat/cl.exe) not found{reason}: "
                'install Visual Studio Build Tools with the "Desktop development with C++" '
                "workload (MSVC v143+ x64), or set VCVARS64 to the full path of vcvars64.bat"
            )
            env_for_cuda = os.environ
        else:
            try:
                env = vcvars_environment(vcvars)
            except RuntimeError as exc:
                missing.append(
                    f"MSVC x64 environment failed: {exc}. Repair Visual Studio Build Tools "
                    '(Desktop development with C++) or point VCVARS64 at the right vcvars64.bat'
                )
                env_for_cuda = os.environ
            else:
                path_value = env_get(env, "PATH") or ""
                cl = shutil.which("cl.exe", path=path_value) or shutil.which("cl", path=path_value)
                if cl is None:
                    missing.append(
                        f"cl.exe not found after loading {vcvars}: repair the MSVC x64 Build Tools "
                        '(Desktop development with C++ workload) or fix VCVARS64'
                    )
                env_for_cuda = env
        found = find_cuda_toolkit(env_for_cuda)
        if found is None:
            missing.append(
                "nvcc (CUDA Toolkit) not found: install the NVIDIA CUDA Toolkit matching the GPU "
                "driver (RTX 3060 Ti = sm_86; driver supports CUDA 13.4), then ensure nvcc.exe is "
                "on PATH or set CUDA_PATH; default location is "
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*"
            )
        if missing:
            return None, missing
        assert cl is not None and found is not None
        nvcc, cuda_root = found
        return (
            ToolchainInfo(
                backend="cuda",
                cc=cl,
                cxx=cl,
                cuda_nvcc=str(nvcc),
                cuda_root=cuda_root,
                cuda_bin=nvcc.parent,
                cuda_arch=cuda_arch,
                env=env,
            ),
            [],
        )
    cc = os.environ.get("CC")
    cxx = os.environ.get("CXX")
    if not cc:
        cc = shutil.which("gcc")
    if not cxx:
        cxx = shutil.which("g++")
    if not (cc and cxx):
        missing.append("host C/C++ compiler (gcc/g++) not found: install build-essential or set CC/CXX")
    found = find_cuda_toolkit(os.environ)
    if found is None:
        missing.append(
            "nvcc (CUDA Toolkit) not found: install the NVIDIA CUDA Toolkit "
            "(Ubuntu/Debian: sudo apt-get install -y nvidia-cuda-toolkit, or NVIDIA's CUDA repo/"
            ".run installer), then ensure nvcc is on PATH or at /usr/local/cuda/bin/nvcc"
        )
    if missing:
        return None, missing
    assert cc is not None and cxx is not None and found is not None
    nvcc, cuda_root = found
    return (
        ToolchainInfo(
            backend="cuda",
            cc=cc,
            cxx=cxx,
            cuda_nvcc=str(nvcc),
            cuda_root=cuda_root,
            cuda_bin=nvcc.parent,
            cuda_arch=cuda_arch,
        ),
        [],
    )


def cuda_toolchain(cuda_arch: str) -> ToolchainInfo:
    arch = validate_cuda_arch(cuda_arch)
    info, missing = resolve_cuda_toolchain(arch)
    if missing:
        die("CUDA backend prerequisites missing:\n  - " + "\n  - ".join(missing))
    assert info is not None
    return info


def install_deps(backend: str = "vulkan"):
    if backend == "cuda":
        print(cuda_install_help())
        print("[..] --install-deps with --cuda: automatic package installation skipped; "
              "continuing to the CUDA prerequisite check/build.")
        return
    if IS_WINDOWS:
        if not Path(PACMAN).exists():
            die(f"pacman not found at {PACMAN}; install MSYS2 ucrt64 manually")
        rc = run([PACMAN, "-S", "--needed", "--noconfirm", *PACMAN_PKGS])
        if rc.returncode != 0:
            die("pacman install failed", rc.returncode)
        return
    # Linux: never auto-install. Root may pass --install-deps explicitly.
    printable = "sudo apt-get update && sudo apt-get install -y " + " ".join(LINUX_APT_PKGS)
    if shutil.which("apt-get") is None:
        die("apt-get not found: this Linux --install-deps path supports Debian/Ubuntu only.\n"
            "  Install the toolchain with your distro's package manager instead:\n" + printable)
    geteuid = getattr(os, "geteuid", None)
    if geteuid is not None and geteuid() == 0:
        rc = run(["apt-get", "update"])
        if rc.returncode != 0:
            die("apt-get update failed", rc.returncode)
        rc = run(["apt-get", "install", "-y", *LINUX_APT_PKGS])
        if rc.returncode != 0:
            die("apt-get install failed", rc.returncode)
        return
    print("--install-deps on Linux requires root. Run manually:\n  " + printable)
    die("not installing dependencies as a non-root user", 2)


def which_or_die(name, hint, install_hint: str | None = None) -> str:
    path = shutil.which(name)
    if not path:
        if install_hint is not None:
            die(f"{name} not on PATH ({hint}). Install with:\n  {install_hint}")
        if IS_WINDOWS:
            die(f"{name} not on PATH ({hint}). Install with:\n  "
                f'"{PACMAN}" -S --needed --noconfirm ' + " ".join(PACMAN_PKGS))
        die(f"{name} not on PATH ({hint}). Install with:\n  "
            "sudo apt-get install -y " + " ".join(LINUX_APT_PKGS))
    return path


def filtered_vendor_status(status_text: str, vendor: Path, ignore: Path | None = None) -> list[str]:
    """Drop untracked generated build trees (build/, build-cuda/, active build dir)."""
    ignored = {"build", "build-cuda"}
    if ignore is not None:
        try:
            rel = ignore.resolve().relative_to(vendor.resolve()).as_posix().rstrip("/")
        except ValueError:
            rel = ""
        if rel:
            ignored.add(rel)
    filtered: list[str] = []
    for line in status_text.splitlines():
        if not line.strip():
            continue
        if line.startswith("?? "):
            path = line[3:].strip().strip('"').rstrip("/")
            if any(path == ig or path.startswith(ig + "/") for ig in ignored):
                continue
        filtered.append(line)
    return filtered


def tree_warnings(vendor: Path, ignore: Path | None = None):
    """Warn if vendor checkout/ggml submodule drifted from the verified state."""
    ggml = vendor / "ggml"
    if not (ggml / ".git").exists():
        print(f"[warn] ggml submodule missing at {ggml}; run: "
              f"git -C {vendor} submodule update --init --recursive")
    else:
        head = subprocess.run(["git", "-C", str(ggml), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        if head != GGML_SHA:
            print(f"[warn] ggml submodule at {head or '?'}, expected {GGML_SHA} "
                  "(pinned commit expects this submodule commit); consider:\n"
                  f"       git -C {vendor} submodule update --init --recursive")
    status = subprocess.run(["git", "-C", str(vendor), "status", "--porcelain"],
                            capture_output=True, text=True).stdout
    dirty = filtered_vendor_status(status, vendor, ignore)
    if dirty:
        print("[warn] fork working tree has local modifications/untracked files that "
              f"diverge from pinned commit {PINNED_SHA[:12]}:\n  "
              + "\n  ".join(dirty)
              + "\n       (the build will include these local edits; commit them to the "
                "fork if they should be part of the pinned state)")


def ensure_clone(vendor: Path, ignore: Path | None = None):
    if vendor.exists() and any(vendor.iterdir()):
        if not (vendor / ".git").exists():
            die(f"{vendor} exists but is not a git checkout; remove it or point --vendor-dir elsewhere")
        head = git(vendor, "rev-parse", "HEAD", capture_output=True, text=True).stdout.strip()
        if head != PINNED_SHA:
            die(f"{vendor} HEAD is {head or '?'} but builds are pinned to {PINNED_SHA}.\n"
                f"  To move deliberately (origin should be {REPO_URL}):\n"
                f"    git -C {vendor} fetch --depth 1 origin {PINNED_SHA} "
                f"&& git -C {vendor} checkout --detach {PINNED_SHA}")
        print(f"[ok] {vendor} at pinned {PINNED_SHA[:12]}")
        tree_warnings(vendor, ignore)
        return

    vendor.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "clone", "--recurse-submodules", "--shallow-submodules", REPO_URL, str(vendor)])
    head = git(vendor, "rev-parse", "HEAD", capture_output=True, text=True).stdout.strip()
    if head != PINNED_SHA:
        # Default-branch tip moved since pinning: fetch the pinned commit directly.
        print(f"[..] default-branch tip {head[:12] or '?'} != pinned {PINNED_SHA[:12]}; "
              "fetching pinned commit")
        rc = git(vendor, "fetch", "--depth", "1", "origin", PINNED_SHA)
        if rc.returncode != 0:
            die(f"cannot fetch pinned SHA {PINNED_SHA} from origin")
        rc = git(vendor, "checkout", "--detach", PINNED_SHA)
        if rc.returncode != 0:
            die(f"cannot checkout pinned SHA {PINNED_SHA}")
    git(vendor, "submodule", "update", "--init", "--recursive")
    ggml = vendor / "ggml"
    if ggml.exists() and git(ggml, "rev-parse", "HEAD", capture_output=True, text=True).stdout.strip() != GGML_SHA:
        # Shallow submodule clone may not contain the recorded commit.
        if git(ggml, "fetch", "--depth", "1", "origin", GGML_SHA).returncode != 0 or \
           git(ggml, "checkout", "--detach", GGML_SHA).returncode != 0:
            die(f"cannot resolve ggml submodule at {GGML_SHA}")
    head = git(vendor, "rev-parse", "HEAD", capture_output=True, text=True).stdout.strip()
    if head != PINNED_SHA:
        die(f"post-clone HEAD {head} != pinned {PINNED_SHA}")
    print(f"[ok] cloned {REPO_URL} @ {PINNED_SHA[:12]}")


def toolchain(backend: str, cuda_arch: str | None = None) -> ToolchainInfo:
    """Discover the backend toolchain; Vulkan/CPU keep the MSYS2/Linux path."""
    if backend == "cuda":
        return cuda_toolchain(cuda_arch or DEFAULT_CUDA_ARCH)
    vulkan = backend == "vulkan"
    cmake = which_or_die("cmake", "MSYS2 cmake package" if IS_WINDOWS else "cmake package")
    which_or_die("ninja", "MSYS2 ninja package" if IS_WINDOWS else "ninja-build package")
    if vulkan:
        which_or_die("glslc", "MSYS2 shaderc package" if IS_WINDOWS else "glslc package")

    cc = os.environ.get("CC")
    cxx = os.environ.get("CXX")
    prefix = None
    sysroot: Path | None = None
    if IS_WINDOWS and not (cc and cxx):
        # Prefer the compilers shipped with the same MSYS2 sysroot as cmake.
        sysroot = Path(cmake).parent.parent  # .../ucrt64/bin/cmake.exe -> .../ucrt64
        cand_c, cand_cxx = sysroot / "bin" / "gcc.exe", sysroot / "bin" / "g++.exe"
        if cand_c.exists() and cand_cxx.exists():
            cc = cc or str(cand_c)
            cxx = cxx or str(cand_cxx)
            prefix = str(sysroot)
    if not cc:
        cc = shutil.which("gcc")
    if not cxx:
        cxx = shutil.which("g++")
    if not (cc and cxx):
        die("no C/C++ compiler found (set CC/CXX, or install "
            + ("MSYS2 gcc" if IS_WINDOWS else "build-essential") + ")")
    return ToolchainInfo(backend=backend, cc=cc, cxx=cxx, prefix=prefix, sysroot=sysroot)


def find_runtime_dlls(cxx: str, sysroot, names):
    """Locate MSYS2 runtime DLLs: sysroot/bin first, then PATH."""
    found = []
    for name in names:
        cand = []
        if sysroot:
            cand.append(Path(sysroot) / "bin" / name)
        on_path = shutil.which(name)
        if on_path:
            cand.append(Path(on_path))
        hit = next((c for c in cand if c.exists()), None)
        if hit is None:
            die(f"runtime DLL {name} not found next to {cxx} or on PATH")
        found.append(hit)
    return found


def _cmake_path(value: str | Path) -> str:
    text = str(value)
    return text.replace("\\", "/") if IS_WINDOWS else text


def cmake_configure_command(
    vendor: Path,
    build: Path,
    backend: str,
    tc: ToolchainInfo,
    cuda_arch: str | None = None,
    *,
    windows: bool | None = None,
) -> list[str]:
    use_windows = IS_WINDOWS if windows is None else windows
    cmd = [
        "cmake", "-S", str(vendor), "-B", str(build), "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    if backend == "cuda":
        arch = validate_cuda_arch(cuda_arch or DEFAULT_CUDA_ARCH)
        if tc.cuda_nvcc is None:
            raise ValueError("CUDA toolchain is missing nvcc")
        cmd.extend([
            "-DGGML_CUDA=ON",
            f"-DCMAKE_C_COMPILER={_cmake_path(tc.cc)}",
            f"-DCMAKE_CXX_COMPILER={_cmake_path(tc.cxx)}",
            f"-DCMAKE_CUDA_COMPILER={_cmake_path(tc.cuda_nvcc)}",
            f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
        ])
        if use_windows:
            cmd.append(f"-DCMAKE_CUDA_HOST_COMPILER={_cmake_path(tc.cc)}")
        if tc.cuda_root is not None:
            cmd.append(f"-DCUDAToolkit_ROOT={_cmake_path(tc.cuda_root)}")
    else:
        cmd.extend([
            f"-DGGML_VULKAN={'ON' if backend == 'vulkan' else 'OFF'}",
            f"-DCMAKE_C_COMPILER={tc.cc}",
            f"-DCMAKE_CXX_COMPILER={tc.cxx}",
        ])
        if tc.prefix:
            cmd.append(f"-DCMAKE_PREFIX_PATH={tc.prefix}")
    return cmd


_PROTECTED_TRACKED_DIRS = ("mita", "docs", "scripts", "requirements", ".git")
_CMAKE_BUILD_MARKERS = ("CMakeCache.txt", "CMakeFiles", "build.ninja")


def _paths_overlap(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _protected_project_areas(root_abs: Path) -> tuple[Path, ...]:
    return (
        paths.eval_root(),
        paths.configs_root(),
        paths.venv_root(),
        *(root_abs / name for name in _PROTECTED_TRACKED_DIRS),
    )


def _protected_artifact_areas() -> tuple[Path, ...]:
    return (
        paths.artifacts_root(),
        paths.inputs_root(),
        paths.derived_root(),
        paths.runs_root(),
        paths.releases_root(),
        paths.builds_root(),
        paths.cache_root(),
        paths.logs_root(),
        paths.scratch_root(),
    )


def fresh_refusal_reason(build: Path, vendor: Path) -> str | None:
    """Return why --fresh must not delete build, or None if it is safe.

    Refuses the repo/vendor roots and their ancestors, tracked or frozen project
    areas (eval, configs, mita, docs, scripts, requirements, .git, .venv), the
    artifacts tree and its accessors, release markers, and nested git repos.
    Otherwise build must be a disposable CMake build directory: missing or empty,
    a build/build-* direct child of the vendor clone (so fresh/partial builds
    work before CMakeCache.txt exists), or containing CMakeCache.txt, CMakeFiles,
    or build.ninja.
    """
    build_abs = build.resolve()
    vendor_abs = vendor.resolve()
    root_abs = paths.repo_root().resolve()
    if build_abs == root_abs or build_abs == vendor_abs:
        return f"--fresh refuses to delete {build} (project root / vendor root)"
    if root_abs.is_relative_to(build_abs) or vendor_abs.is_relative_to(build_abs):
        return f"--fresh refuses to delete {build}: it contains the project or the vendor tree"
    release_root = paths.builds_root().resolve()
    if build_abs == release_root or build_abs.is_relative_to(release_root):
        return f"--fresh refuses to delete {build}: it is under the release tree {release_root}"
    for area in _protected_project_areas(root_abs):
        area_abs = area.resolve()
        if _paths_overlap(build_abs, area_abs):
            return (f"--fresh refuses to delete {build}: it overlaps protected project area "
                    f"{area_abs}")
    for area in _protected_artifact_areas():
        area_abs = area.resolve()
        if _paths_overlap(build_abs, area_abs):
            return (f"--fresh refuses to delete {build}: it overlaps protected artifact area "
                    f"{area_abs}")
    if (build_abs / "VERSION.txt").exists() or (build_abs / "SHA256SUMS.txt").exists():
        return (f"--fresh refuses to delete {build}: it contains release markers "
                "(VERSION.txt/SHA256SUMS.txt)")
    if (build_abs / ".git").exists():
        return f"--fresh refuses to delete {build}: it contains a .git directory"
    if not build_abs.exists():
        return None
    if not build_abs.is_dir():
        return f"--fresh refuses to delete {build}: not a directory"
    if build_abs.parent == vendor_abs and (
        build_abs.name == "build" or build_abs.name.startswith("build-")
    ):
        return None
    if any((build_abs / name).exists() for name in _CMAKE_BUILD_MARKERS):
        return None
    if not any(build_abs.iterdir()):
        return None
    return (f"--fresh refuses to delete {build}: not a recognized CMake build directory "
            "(expected an empty dir, a build/build-* dir under the vendor clone, "
            "or CMakeCache.txt/CMakeFiles/build.ninja)")


def guard_fresh(build: Path, vendor: Path):
    """--fresh deletes a directory; refuse anything that is not a safe build dir."""
    reason = fresh_refusal_reason(build, vendor)
    if reason:
        die(reason)


def package_refusal_reason(pkg: Path, vendor: Path | None = None) -> str | None:
    """Return why --package must not write to pkg, or None if it is safe.

    Refuses repo root, vendor tree, tracked/frozen project areas, the artifacts tree
    (except unpromoted build dirs under artifacts/models), and any path that overlaps
    a promoted build referenced by artifacts/releases/*.json (equal, inside, or
    ancestor). Package into a new/unpromoted build dir instead.
    """
    pkg_abs = pkg.resolve()
    root_abs = paths.repo_root().resolve()
    if pkg_abs == root_abs or root_abs.is_relative_to(pkg_abs):
        return f"--package refuses to write to {pkg}: it is or contains the project root"
    vendor_roots = [paths.vendor_root().resolve()]
    if vendor is not None:
        vendor_roots.append(vendor.resolve())
    for vendor_abs in vendor_roots:
        if _paths_overlap(pkg_abs, vendor_abs):
            return f"--package refuses to write to {pkg}: it overlaps the vendor tree {vendor_abs}"
    artifacts_abs = paths.artifacts_root().resolve()
    if pkg_abs == artifacts_abs or artifacts_abs.is_relative_to(pkg_abs):
        return (f"--package refuses to write to {pkg}: it is or contains the artifacts root "
                f"{artifacts_abs}")
    builds_abs = paths.builds_root().resolve()
    if pkg_abs == builds_abs:
        return f"--package refuses to write to {pkg}: it is the builds root {builds_abs}"
    for area in _protected_project_areas(root_abs):
        area_abs = area.resolve()
        if _paths_overlap(pkg_abs, area_abs):
            return (f"--package refuses to write to {pkg}: it overlaps protected project area "
                    f"{area_abs}")
    for area in _protected_artifact_areas():
        area_abs = area.resolve()
        if area_abs in (artifacts_abs, builds_abs):
            continue
        if _paths_overlap(pkg_abs, area_abs):
            return (f"--package refuses to write to {pkg}: it overlaps protected artifact area "
                    f"{area_abs}")
    for build_id in sorted(paths.promoted_build_ids()):
        build_dir = (builds_abs / build_id).resolve()
        if _paths_overlap(pkg_abs, build_dir):
            return (
                f"--package refuses to write to {pkg}: it overlaps promoted build {build_id!r} "
                f"({build_dir}); package into a new/unpromoted build directory and never "
                "modify a promoted build in place; use a new build ID instead"
            )
    shared_reason = paths.protected_write_reason(pkg_abs)
    if shared_reason:
        return f"--package refuses to write to {pkg}: {shared_reason}"
    return None


def guard_package(pkg: Path, vendor: Path | None = None) -> None:
    reason = package_refusal_reason(pkg, vendor)
    if reason:
        die(reason)


def backend_label(backend: str) -> str:
    return {
        "vulkan": "Vulkan (GGML_VULKAN=ON)",
        "cpu": "CPU (GGML_VULKAN=OFF)",
        "cuda": "CUDA (GGML_CUDA=ON)",
    }[backend]


def runtime_note(backend: str, windows: bool) -> str:
    if backend == "cuda":
        if windows:
            return (
                "ggml DLLs and CUDA runtime DLLs (cudart64_*.dll, cublas64_*.dll, "
                "cublasLt64_*.dll) included in this directory; MSVC C++ runtime "
                "(Visual C++ Redistributable x64) and the NVIDIA driver (nvcuda.dll) are required"
            )
        return (
            "system libstdc++/glibc; CUDA runtime shared libraries "
            "(libcudart/libcublas/libcublasLt, same major version) must be on the library path; "
            "libcuda.so.1 comes from the NVIDIA driver"
        )
    if backend == "vulkan":
        if windows:
            return "MSYS2 ucrt64 DLLs included in this directory; vulkan-1.dll comes from the GPU driver"
        return "system libstdc++/glibc; Vulkan loader via system libvulkan"
    if windows:
        return "MSYS2 ucrt64 DLLs included in this directory; CPU-only build (no GPU runtime required)"
    return "system libstdc++/glibc; CPU-only build (no Vulkan loader required)"


def version_txt_lines(
    backend: str,
    compiler: str,
    cmake_ver: str,
    built: str,
    *,
    cuda_arch: str | None = None,
    nvcc_ver: str | None = None,
    platform_name: str | None = None,
    windows: bool | None = None,
) -> list[str]:
    use_windows = IS_WINDOWS if windows is None else windows
    plat = default_pkg_name() if platform_name is None else platform_name
    pkg_hint = f"artifacts/models/<new-build-id>/build/{plat}/{backend}"
    rebuild_flags = {
        "vulkan": f"--package {pkg_hint}",
        "cpu": f"--cpu --package {pkg_hint}",
        "cuda": f"--cuda --package {pkg_hint}",
    }[backend]
    lines = [
        f"omnivoice.cpp fork ({FORK_SLUG}, branch {FORK_BRANCH})",
        f"fork:       {REPO_URL.removesuffix('.git')}",
        f"commit:     {PINNED_SHA}",
        f"upstream:   {UPSTREAM_SLUG} @ {UPSTREAM_SHA}",
        f"ggml:       {GGML_SHA}",
        f"backend:    {backend_label(backend)}",
        f"compiler:   {compiler}",
        f"cmake:      {cmake_ver}",
    ]
    if backend == "cuda":
        if nvcc_ver:
            lines.append(f"nvcc:       {nvcc_ver}")
        lines.append(f"cuda arch:  {cuda_arch or DEFAULT_CUDA_ARCH}")
    lines.extend([
        f"built:      {built}",
        f"platform:   {plat}",
        f"runtime:    {runtime_note(backend, use_windows)}",
        f"rebuild:    python -m mita.build.build_omnivoice_cpp {rebuild_flags} "
        "(clones the fork at the pinned commit; no patch needed)",
    ])
    return lines


def _first_nonempty_line(
    cmd: list[str],
    env: dict[str, str] | None = None,
    *,
    prefer_stderr: bool = False,
) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, env=env)
    except OSError:
        return "?"
    stream = (out.stderr or out.stdout) if prefer_stderr else (out.stdout or out.stderr)
    lines = [ln.strip() for ln in stream.splitlines() if ln.strip()]
    return lines[0] if lines else "?"


def compiler_version(cxx: str, env: dict[str, str] | None = None) -> str:
    name = Path(cxx).name.lower()
    if name in {"cl", "cl.exe"}:
        # cl with no arguments prints the version banner on stderr and usage on stdout.
        return _first_nonempty_line([cxx], env=env, prefer_stderr=True)
    return _first_nonempty_line([cxx, "--version"], env=env)


def nvcc_version(nvcc: str, env: dict[str, str] | None = None) -> str:
    try:
        out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, env=env)
    except OSError:
        return "?"
    lines = [ln.strip() for ln in (out.stdout or out.stderr).splitlines() if ln.strip()]
    for line in lines:
        if "release" in line.lower():
            return line
    return lines[0] if lines else "?"


def write_version_txt(pkg: Path, backend: str, tc: ToolchainInfo, cuda_arch: str | None = None):
    compiler = compiler_version(tc.cxx, env=tc.env) or "?"
    cmake_ver = _first_nonempty_line(["cmake", "--version"], env=tc.env) or "?"
    nvcc_ver = None
    if backend == "cuda" and tc.cuda_nvcc:
        nvcc_ver = nvcc_version(tc.cuda_nvcc, env=tc.env) or None
    lines = version_txt_lines(
        backend,
        compiler,
        cmake_ver,
        datetime.date.today().isoformat(),
        cuda_arch=cuda_arch,
        nvcc_ver=nvcc_ver,
    )
    (pkg / "VERSION.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_sums(pkg: Path, expected):
    # sorted order; skip SHA256SUMS.txt itself and unexpected extras (warned by package())
    lines = []
    for f in sorted(pkg.iterdir()):
        if f.name == "SHA256SUMS.txt" or not f.is_file():
            continue
        if f.name not in expected:
            continue
        lines.append(f"{sha256_file(f)}  {f.name}")
    (pkg / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_runtime_dlls(build: Path) -> list[Path]:
    """Top-level shared libraries produced next to the binaries (ggml*.dll with MSVC)."""
    return sorted(p for p in build.glob("*.dll") if p.is_file())


def package_extras(pkg: Path, expected: set[str]) -> list[str]:
    """Unexpected files inside this leaf package dir; sibling dirs are never scanned."""
    return sorted(p.name for p in pkg.iterdir() if p.is_file() and p.name not in expected)


def package(build: Path, pkg: Path, backend: str, tc: ToolchainInfo, cuda_arch: str | None = None):
    guard_package(pkg)
    pkg.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in BINARIES:
        src = build / (name + EXE_SUFFIX)
        if not src.exists():
            die(f"cannot package: missing {src}")
        shutil.copy2(src, pkg / src.name)
        copied.append(src.name)
    if IS_WINDOWS:
        for dll in build_runtime_dlls(build):
            shutil.copy2(dll, pkg / dll.name)
            copied.append(dll.name)
        if backend == "cuda":
            try:
                dlls = find_cuda_runtime_dlls(
                    cuda_bin_dirs(tc.cuda_root, tc.cuda_nvcc),
                    major=cuda_toolkit_major(tc.cuda_root),
                )
            except FileNotFoundError as exc:
                die(f"cannot package CUDA build: {exc}")
            for dll in dlls:
                shutil.copy2(dll, pkg / dll.name)
                copied.append(dll.name)
        else:
            for dll in find_runtime_dlls(tc.cxx, tc.sysroot, MSYS2_RUNTIME_DLLS):
                shutil.copy2(dll, pkg / dll.name)
                copied.append(dll.name)
    expected = set(copied) | {"VERSION.txt", "SHA256SUMS.txt"}
    # Only files inside this backend's own package dir are considered; sibling backend dirs
    # (e.g. ../vulkan, ../cuda) are never scanned or reported as extras.
    extras = package_extras(pkg, expected)
    if extras:
        print("[warn] unexpected files in package dir (kept on disk, excluded from SHA256SUMS):\n  "
              + "\n  ".join(extras))
    write_version_txt(pkg, backend, tc, cuda_arch)
    write_sums(pkg, expected)

    print(f"\n[ok] packaged {len(copied)} binaries/libs + VERSION.txt + SHA256SUMS.txt -> {pkg}")
    for f in sorted(pkg.iterdir()):
        print(f"  {f.name}  ({f.stat().st_size:,} bytes)")


def cuda_runtime_env(tc: ToolchainInfo) -> dict[str, str] | None:
    """Environment for running built binaries (adds CUDA runtime/toolkit dirs to PATH)."""
    if tc.backend != "cuda":
        return tc.env
    env = dict(tc.env if tc.env is not None else os.environ)
    if IS_WINDOWS:
        dirs = [str(d) for d in cuda_bin_dirs(tc.cuda_root, tc.cuda_nvcc) if d.is_dir()]
        dirs.extend(str(d) for d in msvc_redist_dirs(env))
        if dirs:
            env = prepend_env_path(env, "PATH", dirs)
    elif tc.cuda_root is not None:
        libs = [str(d) for d in (tc.cuda_root / "lib64", tc.cuda_root / "lib") if d.is_dir()]
        if libs:
            env = prepend_env_path(env, "LD_LIBRARY_PATH", libs)
    return env


def main():
    assert __doc__ is not None
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Backends: default Vulkan (-DGGML_VULKAN=ON); --cpu (GGML_VULKAN=OFF); "
            "--cuda (GGML_CUDA=ON, Windows MSVC cl.exe + nvcc, Linux gcc/g++ + nvcc).\n"
            "Default build dirs: <vendor-dir>/build (Vulkan/CPU), <vendor-dir>/build-cuda (CUDA).\n"
            "Default build dirs as above; package destinations are never defaulted into a build.\n"
            "CUDA arch defaults to 86 (RTX 3060 Ti = sm_86); override with --cuda-arch "
            "(e.g. native). Vendor CMake otherwise builds a multi-arch fat binary, and "
            "GGML_NATIVE does not override an explicit CMAKE_CUDA_ARCHITECTURES.\n"
            "--package DIR requires an explicit leaf destination DIR (e.g. "
            "artifacts/models/<new-build-id>/build/<platform>-<arch>/<backend>); there is no "
            "implicit default and promoted builds referenced by release records are never modified.\n"
            "CUDA prerequisites (manual): Windows: Visual Studio Build Tools 'Desktop development "
            "with C++' (MSVC v143+ x64) + NVIDIA CUDA Toolkit matching the driver; Linux: "
            "gcc/g++ + CUDA Toolkit (nvcc)."
        ),
    )
    ap.add_argument("--vendor-dir", default=str(paths.vendor_root() / "omnivoice.cpp"))
    ap.add_argument("--build-dir", default=None,
                    help="default: <vendor-dir>/build (<vendor-dir>/build-cuda with --cuda)")
    backend_group = ap.add_mutually_exclusive_group()
    backend_group.add_argument("--cpu", action="store_true",
                               help="build without the Vulkan backend (GGML_VULKAN=OFF)")
    backend_group.add_argument("--cuda", action="store_true",
                               help="build with the CUDA backend (GGML_CUDA=ON); Windows uses MSVC "
                                    "cl.exe via vcvars64.bat + nvcc, Linux gcc/g++ + nvcc; "
                                    "default build dir <vendor-dir>/build-cuda")
    ap.add_argument("--cuda-arch", default=None, metavar="ARCH",
                    help="CMAKE_CUDA_ARCHITECTURES for --cuda (default: 86 = RTX 3060 Ti sm_86; "
                         "'native' detects GPUs at configure time, or a list like "
                         "'75-virtual;86-real')")
    ap.add_argument("--fresh", action="store_true",
                    help="delete the build directory before configuring (refuses protected project/artifact "
                         "trees and unrecognized directories)")
    ap.add_argument("--install-deps", action="store_true",
                    help="install toolchain packages (Windows: pacman; Linux: apt, root only); "
                         "with --cuda prints manual MSVC/CUDA Toolkit instructions instead")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--skip-verify", action="store_true", help="do not run the usage-banner check at the end")
    ap.add_argument("--package", nargs="?", const="", default=None, metavar="DIR",
                    help="assemble a release into explicit leaf destination DIR (required; no "
                         "default; refuses promoted builds and protected areas; e.g. "
                         "artifacts/models/<new-build-id>/build/<platform>-<arch>/<backend>); "
                         "never deletes unrelated files like build/README.md")
    args = ap.parse_args()

    try:
        backend = select_backend(args.cpu, args.cuda)
    except ValueError as exc:
        ap.error(str(exc))
    if args.cuda_arch is not None and backend != "cuda":
        ap.error("--cuda-arch is only valid with --cuda")
    cuda_arch = None
    if backend == "cuda":
        try:
            cuda_arch = validate_cuda_arch(args.cuda_arch or DEFAULT_CUDA_ARCH)
        except ValueError as exc:
            ap.error(f"invalid --cuda-arch {args.cuda_arch!r}: {exc}")

    vendor = Path(args.vendor_dir).resolve()
    pkg: Path | None = None
    if args.package is not None:
        if not args.package:
            ap.error("--package requires an explicit destination directory "
                     "(e.g. --package artifacts/models/<new-build-id>/build/<platform>-<arch>/<backend>)")
        pkg = Path(args.package).resolve()
        reason = package_refusal_reason(pkg, vendor)
        if reason:
            ap.error(reason)
    build = resolve_build_dir(vendor, backend, args.build_dir)
    check_build_cache(build, backend)
    if args.fresh:
        guard_fresh(build, vendor)

    if args.install_deps:
        install_deps(backend)

    if backend == "cuda":
        which_or_die(
            "git", "Git for Windows" if IS_WINDOWS else "git package",
            install_hint=("install Git for Windows from https://git-scm.com/download/win"
                          if IS_WINDOWS else "sudo apt-get install -y git"),
        )
        tc = cuda_toolchain(cuda_arch or DEFAULT_CUDA_ARCH)
        ensure_clone(vendor, ignore=build)
    else:
        which_or_die("git", "Git for Windows" if IS_WINDOWS else "git package")
        ensure_clone(vendor, ignore=build)
        tc = toolchain(backend)

    if args.fresh and build.exists():
        print(f"[..] --fresh: removing {build}")
        shutil.rmtree(build)
    build.mkdir(parents=True, exist_ok=True)

    cfg = cmake_configure_command(vendor, build, backend, tc, cuda_arch)
    if run(cfg, env=tc.env).returncode != 0:
        if backend == "cuda":
            die("cmake configure failed for the CUDA backend\n"
                "  (check CUDA Toolkit/nvcc and MSVC x64 Build Tools; see --help)")
        die("cmake configure failed" +
            ("\n  (Vulkan backend needs shaderc/glslc + spirv-headers + Vulkan headers; "
             "retry with --cpu for a CPU-only build)" if backend == "vulkan" else ""))

    if run(["cmake", "--build", str(build), "-j", str(args.jobs)], env=tc.env).returncode != 0:
        die("build failed")

    print("\n[ok] build finished. Binaries:")
    for name in BINARIES:
        exe = build / (name + EXE_SUFFIX)
        if exe.exists():
            print(f"  {exe}  ({exe.stat().st_size:,} bytes)")
        else:
            print(f"  MISSING: {exe}")

    # no --help flag upstream: unknown arg prints usage and exits 1; require "Usage" text
    if not args.skip_verify:
        print("\n[ok] startup verification (usage banner):")
        verify_env = cuda_runtime_env(tc) if backend == "cuda" else None
        for name in BINARIES:
            exe = build / (name + EXE_SUFFIX)
            if not exe.exists():
                continue
            rc = subprocess.run([str(exe), "--help"], capture_output=True, text=True, env=verify_env)
            out = rc.stdout + rc.stderr
            first = next((ln for ln in out.splitlines() if ln.strip()), "(no output)")
            ok = rc.returncode in (0, 1) and "Usage" in out
            print(f"  {name}: exit={rc.returncode} ok={ok} | {first[:100]}")
            if not ok:
                die(f"{name} --help did not print a usage banner (exit {rc.returncode}):\n{out}",
                    rc.returncode)

    if pkg is not None:
        package(build, pkg, backend, tc, cuda_arch)

    print(f"\nDone. Built {REPO_URL} at pinned {PINNED_SHA[:12]}; no patch applied and no "
          "git commits were made. The vendor tree is expected to be clean (local edits, if any, "
          "were warned about above).")


if __name__ == "__main__":
    main()
