#!/usr/bin/env python3
"""Reproducible build of the lynvael/omnivoice.cpp fork (branch mita).

Usage: python -m mita.build.build_omnivoice_cpp [--vendor-dir DIR] [--build-dir DIR]
       [--package [DIR]] [--cpu] [--fresh] [--install-deps] [--jobs N] [--skip-verify]

Clones vendor/omnivoice.cpp from the fork at a pinned commit (no patch is applied),
builds with Ninja Release (Vulkan by default), and verifies usage banners. Never runs
`git commit`; the pinned tree is expected to be clean (local edits are warned about).
"""

import argparse
import datetime
import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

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

ROOT = Path(__file__).resolve().parents[2]

BINARIES = ["omnivoice-tts", "tts-server", "quantize", "omnivoice-codec"]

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


def run(cmd, **kw):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], **kw)


def normalize_exit(code):
    # clamp negative/odd subprocess codes into the valid sys.exit range 1..125
    if not isinstance(code, int) or code <= 0 or code > 125:
        return 1
    return code


def die(msg, code=2):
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


def install_deps():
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


def which_or_die(name, hint):
    path = shutil.which(name)
    if not path:
        if IS_WINDOWS:
            die(f"{name} not on PATH ({hint}). Install with:\n  "
                f'"{PACMAN}" -S --needed --noconfirm ' + " ".join(PACMAN_PKGS))
        die(f"{name} not on PATH ({hint}). Install with:\n  "
            "sudo apt-get install -y " + " ".join(LINUX_APT_PKGS))
    return path


def tree_warnings(vendor: Path):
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
    dirty = [line for line in status.splitlines() if line.strip()]
    if dirty:
        print("[warn] fork working tree has local modifications/untracked files that "
              f"diverge from pinned commit {PINNED_SHA[:12]}:\n  "
              + "\n  ".join(dirty)
              + "\n       (the build will include these local edits; commit them to the "
                "fork if they should be part of the pinned state)")


def ensure_clone(vendor: Path):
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
        tree_warnings(vendor)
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


def toolchain(vulkan: bool):
    """Return (cc, cxx, prefix, sysroot); prefix -> CMAKE_PREFIX_PATH, sysroot for Windows DLLs."""
    cmake = which_or_die("cmake", "MSYS2 cmake package" if IS_WINDOWS else "cmake package")
    which_or_die("ninja", "MSYS2 ninja package" if IS_WINDOWS else "ninja-build package")
    if vulkan:
        which_or_die("glslc", "MSYS2 shaderc package" if IS_WINDOWS else "glslc package")

    cc = os.environ.get("CC")
    cxx = os.environ.get("CXX")
    prefix = None
    sysroot = None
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
    return cc, cxx, prefix, sysroot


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


def guard_fresh(build: Path, vendor: Path):
    """--fresh deletes a directory; refuse anything that is not a safe build dir."""
    if build == ROOT or build == vendor:
        die(f"--fresh refuses to delete {build} (project root / vendor root)")
    if ROOT.is_relative_to(build) or vendor.is_relative_to(build):
        die(f"--fresh refuses to delete {build}: it contains the project or the vendor tree")
    if (build / ".git").exists():
        die(f"--fresh refuses to delete {build}: it contains a .git directory")


def default_pkg_name():
    plat = {"win32": "windows", "linux": "linux", "darwin": "macos"}.get(sys.platform, sys.platform)
    machine = platform.machine().lower()
    arch = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(machine, machine)
    return f"{plat}-{arch}"


def write_version_txt(pkg: Path, vulkan: bool, cxx: str):
    def first_line(cmd):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True)
            line = (out.stdout or out.stderr).splitlines()
            return line[0].strip() if line else "?"
        except OSError:
            return "?"

    tool = first_line([cxx, "--version"]) or "?"
    cmake_ver = first_line(["cmake", "--version"]) or "?"
    lines = [
        f"omnivoice.cpp fork ({FORK_SLUG}, branch {FORK_BRANCH})",
        f"fork:       {REPO_URL.removesuffix('.git')}",
        f"commit:     {PINNED_SHA}",
        f"upstream:   {UPSTREAM_SLUG} @ {UPSTREAM_SHA}",
        f"ggml:       {GGML_SHA}",
        f"backend:    {'Vulkan (GGML_VULKAN=ON)' if vulkan else 'CPU (GGML_VULKAN=OFF)'}",
        f"compiler:   {tool}",
        f"cmake:      {cmake_ver}",
        f"built:      {datetime.date.today().isoformat()}",
        f"platform:   {pkg.name}",
    ]
    if IS_WINDOWS:
        lines.append("runtime:    MSYS2 ucrt64 DLLs included in this directory; "
                     "vulkan-1.dll comes from the GPU driver")
    else:
        lines.append("runtime:    system libstdc++/glibc; Vulkan loader via system libvulkan")
    lines.append("rebuild:    python -m mita.build.build_omnivoice_cpp --package "
                 "(clones the fork at the pinned commit; no patch needed)")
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


def package(build: Path, pkg: Path, vulkan: bool, cxx: str, sysroot):
    pkg.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in BINARIES:
        src = build / (name + EXE_SUFFIX)
        if not src.exists():
            die(f"cannot package: missing {src}")
        shutil.copy2(src, pkg / src.name)
        copied.append(src.name)
    if IS_WINDOWS:
        for dll in find_runtime_dlls(cxx, sysroot, MSYS2_RUNTIME_DLLS):
            shutil.copy2(dll, pkg / dll.name)
            copied.append(dll.name)
    expected = set(copied) | {"VERSION.txt", "SHA256SUMS.txt"}
    extras = sorted(p.name for p in pkg.iterdir() if p.name not in expected)
    if extras:
        print("[warn] unexpected files in package dir (kept on disk, excluded from SHA256SUMS):\n  "
              + "\n  ".join(extras))
    write_version_txt(pkg, vulkan, cxx)
    write_sums(pkg, expected)

    print(f"\n[ok] packaged {len(copied)} binaries/libs + VERSION.txt + SHA256SUMS.txt -> {pkg}")
    for f in sorted(pkg.iterdir()):
        print(f"  {f.name}  ({f.stat().st_size:,} bytes)")


def main():
    assert __doc__ is not None
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--vendor-dir", default=str(ROOT / "vendor" / "omnivoice.cpp"))
    ap.add_argument("--build-dir", default=None, help="default: <vendor-dir>/build")
    ap.add_argument("--cpu", action="store_true", help="build without the Vulkan backend (GGML_VULKAN=OFF)")
    ap.add_argument("--fresh", action="store_true", help="delete the build directory before configuring")
    ap.add_argument("--install-deps", action="store_true",
                    help="install toolchain packages (Windows: pacman; Linux: apt, root only)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--skip-verify", action="store_true", help="do not run the usage-banner check at the end")
    ap.add_argument("--package", nargs="?", const="", default=None, metavar="DIR",
                    help="assemble a release dir (default: build/<platform>-<arch>); never deletes "
                         "unrelated files like build/README.md")
    args = ap.parse_args()

    vendor = Path(args.vendor_dir).resolve()
    build = Path(args.build_dir).resolve() if args.build_dir else vendor / "build"
    vulkan = not args.cpu

    if args.install_deps:
        install_deps()

    which_or_die("git", "Git for Windows" if IS_WINDOWS else "git package")
    ensure_clone(vendor)

    cc, cxx, prefix, sysroot = toolchain(vulkan)
    if args.fresh:
        if build.exists():
            guard_fresh(build, vendor)
            print(f"[..] --fresh: removing {build}")
            shutil.rmtree(build)
    build.mkdir(parents=True, exist_ok=True)

    cfg = [
        "cmake", "-S", str(vendor), "-B", str(build), "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DGGML_VULKAN={'ON' if vulkan else 'OFF'}",
        f"-DCMAKE_C_COMPILER={cc}",
        f"-DCMAKE_CXX_COMPILER={cxx}",
    ]
    if prefix:
        cfg.append(f"-DCMAKE_PREFIX_PATH={prefix}")
    if run(cfg).returncode != 0:
        die("cmake configure failed" +
            ("\n  (Vulkan backend needs shaderc/glslc + spirv-headers + Vulkan headers; "
             "retry with --cpu for a CPU-only build)" if vulkan else ""))

    if run(["cmake", "--build", str(build), "-j", str(args.jobs)]).returncode != 0:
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
        for name in BINARIES:
            exe = build / (name + EXE_SUFFIX)
            if not exe.exists():
                continue
            rc = subprocess.run([str(exe), "--help"], capture_output=True, text=True)
            out = rc.stdout + rc.stderr
            first = next((ln for ln in out.splitlines() if ln.strip()), "(no output)")
            ok = rc.returncode in (0, 1) and "Usage" in out
            print(f"  {name}: exit={rc.returncode} ok={ok} | {first[:100]}")
            if not ok:
                die(f"{name} --help did not print a usage banner (exit {rc.returncode}):\n{out}",
                    rc.returncode)

    if args.package is not None:
        assert cxx is not None
        pkg = Path(args.package).resolve() if args.package else (ROOT / "build" / default_pkg_name()).resolve()
        package(build, pkg, vulkan, cxx, sysroot)

    print(f"\nDone. Built {REPO_URL} at pinned {PINNED_SHA[:12]}; no patch applied and no "
          "git commits were made. The vendor tree is expected to be clean (local edits, if any, "
          "were warned about above).")


if __name__ == "__main__":
    main()
