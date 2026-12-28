"""Unit tests for mita/build/build_omnivoice_cpp.py (stdlib unittest).

Run from the repo root:  python tests/test_build_omnivoice_cpp.py
No CUDA/MSVC toolchain is required: only pure helpers and temp-dir fixtures.
"""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from mita.build import build_omnivoice_cpp as b  # noqa: E402


class TestBackendSelection(unittest.TestCase):
    def test_default_is_vulkan(self):
        self.assertEqual(b.select_backend(False, False), "vulkan")

    def test_cpu(self):
        self.assertEqual(b.select_backend(True, False), "cpu")

    def test_cuda(self):
        self.assertEqual(b.select_backend(False, True), "cuda")

    def test_mutually_exclusive(self):
        with self.assertRaises(ValueError):
            b.select_backend(True, True)


class TestCudaArch(unittest.TestCase):
    def test_valid_values(self):
        for value in ("86", "86-real", "86-virtual", "75-virtual;86-real",
                      "native", "all", "all-major", "120a-real", " 86 "):
            with self.subTest(value=value):
                self.assertEqual(b.validate_cuda_arch(value), value.strip())

    def test_invalid_values(self):
        for value in ("", "foo", "86;", ";86", "86 -real", "86-real;", "sm_86"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    b.validate_cuda_arch(value)


class TestDirectories(unittest.TestCase):
    def test_default_build_dir_cuda_is_separate(self):
        vendor = Path("vendor-tree")
        self.assertEqual(b.default_build_dir(vendor, "cuda"), vendor / "build-cuda")
        self.assertEqual(b.default_build_dir(vendor, "vulkan"), vendor / "build")
        self.assertEqual(b.default_build_dir(vendor, "cpu"), vendor / "build")

    def test_explicit_build_dir_wins(self):
        with tempfile.TemporaryDirectory() as td:
            expected = Path(td).resolve() / "custom"
            self.assertEqual(b.resolve_build_dir(Path(td), "cuda", str(expected)), expected)


class TestCacheBackend(unittest.TestCase):
    CUDA_CACHE = "GGML_CUDA:BOOL=ON\nGGML_VULKAN:BOOL=OFF\n"
    VULKAN_CACHE = "GGML_CUDA:BOOL=OFF\nGGML_VULKAN:BOOL=ON\n"
    CPU_CACHE = "GGML_CUDA:BOOL=OFF\nGGML_VULKAN:BOOL=OFF\n"

    def test_parse(self):
        self.assertEqual(b.parse_cmake_cache_backend(self.CUDA_CACHE), "cuda")
        self.assertEqual(b.parse_cmake_cache_backend(self.VULKAN_CACHE), "vulkan")
        self.assertEqual(b.parse_cmake_cache_backend(self.CPU_CACHE), "cpu")
        self.assertIsNone(b.parse_cmake_cache_backend("CMAKE_BUILD_TYPE:STRING=Release\n"))

    def test_cuda_mismatch_is_error(self):
        conflict = b.cache_backend_conflict(self.VULKAN_CACHE, "cuda")
        self.assertIsNotNone(conflict)
        assert conflict is not None
        self.assertEqual(conflict[0], "error")
        self.assertIn("vulkan", conflict[1].lower())
        self.assertIn("build-cuda", conflict[1])
        conflict = b.cache_backend_conflict(self.CUDA_CACHE, "vulkan")
        assert conflict is not None
        self.assertEqual(conflict[0], "error")

    def test_matching_cache_is_ok(self):
        self.assertIsNone(b.cache_backend_conflict(self.CUDA_CACHE, "cuda"))
        self.assertIsNone(b.cache_backend_conflict(self.VULKAN_CACHE, "vulkan"))
        self.assertIsNone(b.cache_backend_conflict(self.CPU_CACHE, "cpu"))
        self.assertIsNone(b.cache_backend_conflict("", "cuda"))

    def test_non_cuda_mismatch_warns(self):
        conflict = b.cache_backend_conflict(self.VULKAN_CACHE, "cpu")
        assert conflict is not None
        self.assertEqual(conflict[0], "warn")


class TestCudaRuntimeDlls(unittest.TestCase):
    def test_finds_dynamic_runtime_dlls(self):
        with tempfile.TemporaryDirectory() as td:
            bindir = Path(td) / "bin"
            bindir.mkdir()
            expected = ["cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"]
            for name in expected:
                (bindir / name).write_bytes(b"x")
            found = b.find_cuda_runtime_dlls([bindir])
            self.assertEqual(sorted(p.name for p in found), sorted(expected))

    def test_missing_dll_raises(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                b.find_cuda_runtime_dlls([Path(td)])

    @staticmethod
    def _write_runtime_dlls(bindir: Path, majors: tuple[str, ...]) -> None:
        for major in majors:
            for stem in ("cudart", "cublas", "cublasLt"):
                (bindir / f"{stem}64_{major}.dll").write_bytes(b"x")

    def test_selects_only_requested_toolkit_major(self):
        with tempfile.TemporaryDirectory() as td:
            bindir = Path(td)
            self._write_runtime_dlls(bindir, ("12", "13"))
            found12 = b.find_cuda_runtime_dlls([bindir], major=12)
            self.assertEqual(sorted(p.name for p in found12),
                             ["cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll"])
            found13 = b.find_cuda_runtime_dlls([bindir], major=13)
            self.assertEqual(sorted(p.name for p in found13),
                             ["cublas64_13.dll", "cublasLt64_13.dll", "cudart64_13.dll"])

    def test_multiple_versions_without_major_warns_and_picks_highest(self):
        with tempfile.TemporaryDirectory() as td:
            bindir = Path(td)
            self._write_runtime_dlls(bindir, ("12", "13"))
            with redirect_stdout(io.StringIO()) as out:
                found = b.find_cuda_runtime_dlls([bindir])
            self.assertIn("multiple CUDA runtime DLL versions", out.getvalue())
            self.assertEqual(sorted(p.name for p in found),
                             ["cublas64_13.dll", "cublasLt64_13.dll", "cudart64_13.dll"])

    def test_requested_major_missing_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as td:
            bindir = Path(td)
            self._write_runtime_dlls(bindir, ("12",))
            with self.assertRaisesRegex(FileNotFoundError, "toolkit major version 13"):
                b.find_cuda_runtime_dlls([bindir], major=13)

    def test_cuda_toolkit_major_from_root_name(self):
        self.assertEqual(b.cuda_toolkit_major(Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5")), 13)
        self.assertEqual(b.cuda_toolkit_major(Path("/opt/cuda/13.10")), 13)
        self.assertIsNone(b.cuda_toolkit_major(Path("/usr/local/cuda")))
        self.assertIsNone(b.cuda_toolkit_major(None))

    def test_cuda_bin_dirs_include_cuda13_bin_x64(self):
        root = Path("C:/CUDA/v13")
        dirs = b.cuda_bin_dirs(root, str(root / "bin" / "nvcc.exe"))
        self.assertIn(root / "bin" / "x64", dirs)

    def test_build_runtime_dlls(self):
        with tempfile.TemporaryDirectory() as td:
            build = Path(td)
            for name in ("ggml.dll", "ggml-base.dll", "ggml-cuda.dll", "notes.txt"):
                (build / name).write_bytes(b"x")
            self.assertEqual(
                [p.name for p in b.build_runtime_dlls(build)],
                ["ggml-base.dll", "ggml-cuda.dll", "ggml.dll"],
            )

    def test_find_toolkit_from_env_override(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "CUDA" / "v13.0"
            bindir = root / "bin"
            bindir.mkdir(parents=True)
            nvcc = bindir / ("nvcc.exe" if b.IS_WINDOWS else "nvcc")
            nvcc.write_bytes(b"")
            found = b.find_cuda_toolkit({"CUDA_PATH": str(root), "PATH": ""})
            self.assertIsNotNone(found)
            assert found is not None
            self.assertEqual(found[0], nvcc)
            self.assertEqual(found[1], root)


class TestCudaPreflightMissing(unittest.TestCase):
    def test_lists_actionable_missing_prerequisites(self):
        with (
            mock.patch.object(b, "IS_WINDOWS", True),
            mock.patch.object(b.shutil, "which", return_value=None),
            mock.patch.object(b, "find_vcvars64",
                              side_effect=FileNotFoundError("VCVARS64='C:/x/vcvars64.bat' is missing")),
            mock.patch.object(b, "find_cuda_toolkit", return_value=None),
        ):
            info, missing = b.resolve_cuda_toolchain("86")
        self.assertIsNone(info)
        text = "\n".join(missing)
        for needle in ("cmake", "ninja", "vcvars64.bat", "Desktop development with C++",
                       "nvcc", "CUDA Toolkit", "VCVARS64"):
            self.assertIn(needle, text)


class TestFreshGuard(unittest.TestCase):
    def test_safe_build_dir_allowed(self):
        with tempfile.TemporaryDirectory() as td:
            vendor = Path(td) / "vendor"
            vendor.mkdir()
            self.assertIsNone(b.fresh_refusal_reason(vendor / "build-cuda", vendor))

    def test_release_tree_refused(self):
        vendor = b.ROOT / "vendor" / "omnivoice.cpp"
        release_root = b.paths.builds_root()
        for path in (
            release_root,
            release_root / "20261226T000208Z-r16-s2400" / "build",
            release_root / "20261226T000208Z-r16-s2400" / "build" / "windows-x64" / "cuda",
        ):
            with self.subTest(path=path):
                reason = b.fresh_refusal_reason(path, vendor)
                self.assertIsNotNone(reason)
                self.assertIn("release tree", reason or "")
        self.assertIsNone(
            b.fresh_refusal_reason(b.ROOT / "build-other", vendor),
        )

    def test_release_markers_refused(self):
        with tempfile.TemporaryDirectory() as td:
            vendor = Path(td) / "vendor"
            vendor.mkdir()
            for index, marker in enumerate(("VERSION.txt", "SHA256SUMS.txt")):
                build = Path(td) / f"pkg{index}"
                build.mkdir()
                (build / marker).write_text("x", encoding="utf-8")
                with self.subTest(marker=marker):
                    reason = b.fresh_refusal_reason(build, vendor)
                    self.assertIsNotNone(reason)
                    self.assertIn("release markers", reason or "")

    def test_existing_guards_retained(self):
        with tempfile.TemporaryDirectory() as td:
            vendor = Path(td) / "vendor"
            vendor.mkdir()
            git_build = Path(td) / "build-with-git"
            (git_build / ".git").mkdir(parents=True)
            reason = b.fresh_refusal_reason(git_build, vendor)
            self.assertIsNotNone(reason)
            self.assertIn(".git", reason or "")
            reason = b.fresh_refusal_reason(vendor, vendor)
            self.assertIsNotNone(reason)
            reason = b.fresh_refusal_reason(b.ROOT.parent, vendor)
            self.assertIsNotNone(reason)

    def test_protected_artifact_areas_refused(self):
        vendor = b.ROOT / "vendor" / "omnivoice.cpp"
        artifact_paths = (
            b.paths.artifacts_root(),
            b.paths.inputs_root(),
            b.paths.inputs_root() / "raw" / "nested",
            b.paths.derived_root(),
            b.paths.runs_root(),
            b.paths.releases_root(),
            b.paths.cache_root(),
            b.paths.logs_root(),
            b.paths.scratch_root(),
            b.paths.artifacts_root() / "unlisted",
        )
        for path in artifact_paths:
            with self.subTest(path=path):
                reason = b.fresh_refusal_reason(path, vendor)
                self.assertIsNotNone(reason)
                self.assertIn("protected artifact area", reason or "")

    def test_protected_project_areas_refused(self):
        vendor = b.ROOT / "vendor" / "omnivoice.cpp"
        for name in ("eval", "configs", "mita", "docs", "scripts", "requirements", ".git", ".venv"):
            for path in (b.ROOT / name, b.ROOT / name / "nested"):
                with self.subTest(path=path):
                    reason = b.fresh_refusal_reason(path, vendor)
                    self.assertIsNotNone(reason)
                    self.assertIn("protected project area", reason or "")

    def test_default_vendor_build_dirs_allowed_even_partial(self):
        with tempfile.TemporaryDirectory() as td:
            vendor = Path(td) / "vendor"
            vendor.mkdir()
            for name in ("build", "build-cuda", "build-custom"):
                build = vendor / name
                build.mkdir()
                (build / "partial.txt").write_text("x", encoding="utf-8")
                with self.subTest(name=name):
                    self.assertIsNone(b.fresh_refusal_reason(build, vendor))

    def test_cmake_build_dir_allowed(self):
        with tempfile.TemporaryDirectory() as td:
            vendor = Path(td) / "vendor"
            vendor.mkdir()
            for marker in ("CMakeCache.txt", "CMakeFiles", "build.ninja"):
                build = Path(td) / f"build-{marker}"
                build.mkdir()
                if marker == "CMakeFiles":
                    (build / marker).mkdir()
                else:
                    (build / marker).write_text("x", encoding="utf-8")
                with self.subTest(marker=marker):
                    self.assertIsNone(b.fresh_refusal_reason(build, vendor))

    def test_unrecognized_directory_refused(self):
        with tempfile.TemporaryDirectory() as td:
            vendor = Path(td) / "vendor"
            vendor.mkdir()
            build = Path(td) / "not-a-build"
            build.mkdir()
            (build / "important.txt").write_text("data", encoding="utf-8")
            reason = b.fresh_refusal_reason(build, vendor)
            self.assertIsNotNone(reason)
            self.assertIn("not a recognized CMake build directory", reason or "")


class TestPackageTarget(unittest.TestCase):
    def _make_repo(self, td, *build_ids):
        repo = Path(td)
        releases = repo / "artifacts" / "releases"
        releases.mkdir(parents=True)
        for index, build_id in enumerate(build_ids):
            name = "current.json" if index == 0 else f"20261226T000000Z-r{index}.json"
            (releases / name).write_text(
                json.dumps({"schema_version": 1, "release_id": f"r{index}", "build_id": build_id}),
                encoding="utf-8",
            )
        return repo

    def test_promoted_build_targets_refused(self):
        with tempfile.TemporaryDirectory() as td:
            repo = self._make_repo(td, "promoted-1", "promoted-old")
            with mock.patch.object(b.paths, "REPO_ROOT", repo):
                for build_id in ("promoted-1", "promoted-old"):
                    base = repo / "artifacts" / "models" / build_id
                    for target in (base, base / "build", base / "build" / "windows-x64" / "cuda"):
                        with self.subTest(target=target):
                            reason = b.package_refusal_reason(target)
                            self.assertIsNotNone(reason)
                            self.assertIn("promoted build", reason or "")
                            self.assertIn(build_id, reason or "")
                reason = b.package_refusal_reason(repo / "artifacts" / "models")
                self.assertIsNotNone(reason)
                self.assertIn("builds root", reason or "")

    def test_tests_tree_and_tracked_root_files_refused(self):
        with tempfile.TemporaryDirectory() as td:
            repo = self._make_repo(td, "promoted-1")
            with mock.patch.object(b.paths, "REPO_ROOT", repo):
                for target in (
                    repo / "tests",
                    repo / "tests" / "foo",
                    repo / "README.md",
                    repo / "pyproject.toml",
                    repo / "MEMORY.md",
                ):
                    with self.subTest(target=target):
                        reason = b.package_refusal_reason(target)
                        self.assertIsNotNone(reason)

    def test_unpromoted_targets_allowed(self):
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as outside:
            repo = self._make_repo(td, "promoted-1")
            with mock.patch.object(b.paths, "REPO_ROOT", repo):
                new_target = (
                    repo / "artifacts" / "models" / "new-build" / "build" / "windows-x64" / "cuda"
                )
                self.assertIsNone(b.package_refusal_reason(new_target))
                self.assertIsNone(b.package_refusal_reason(new_target.parent))
                self.assertIsNone(b.package_refusal_reason(Path(outside) / "pkg"))

    def test_nonsensical_targets_refused(self):
        with tempfile.TemporaryDirectory() as td:
            repo = self._make_repo(td, "promoted-1")
            vendor = repo / "vendor" / "omnivoice.cpp"
            with mock.patch.object(b.paths, "REPO_ROOT", repo):
                for target in (
                    repo,
                    repo / "vendor",
                    vendor,
                    vendor / "sub",
                    repo / "artifacts",
                    repo / "artifacts" / "inputs",
                    repo / "artifacts" / "logs" / "nested",
                    repo / "eval",
                    repo / "mita" / "build",
                ):
                    with self.subTest(target=target):
                        self.assertIsNotNone(b.package_refusal_reason(target, vendor))

    def test_package_refuses_promoted_target_even_directly(self):
        with tempfile.TemporaryDirectory() as td:
            repo = self._make_repo(td, "promoted-1")
            target = repo / "artifacts" / "models" / "promoted-1" / "build" / "windows-x64" / "cuda"
            tc = b.ToolchainInfo(backend="cuda", cc="cl", cxx="cl")
            with (
                mock.patch.object(b.paths, "REPO_ROOT", repo),
                mock.patch.object(b, "IS_WINDOWS", False),
                redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit) as ctx,
            ):
                b.package(repo / "build", target, "cuda", tc, "86")
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("promoted build", err.getvalue())
            self.assertFalse(target.exists())

    def test_bare_package_flag_fails_before_build(self):
        with (
            mock.patch.object(sys, "argv", ["build_omnivoice_cpp", "--package"]),
            mock.patch.object(b, "which_or_die") as which,
            mock.patch.object(b, "ensure_clone") as clone,
            redirect_stderr(io.StringIO()) as err,
            self.assertRaises(SystemExit) as ctx,
        ):
            b.main()
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("--package requires an explicit destination", err.getvalue())
        which.assert_not_called()
        clone.assert_not_called()

    def test_cli_package_into_promoted_build_refused_before_build(self):
        with tempfile.TemporaryDirectory() as td:
            repo = self._make_repo(td, "promoted-1")
            target = repo / "artifacts" / "models" / "promoted-1" / "build" / "windows-x64" / "cuda"
            with (
                mock.patch.object(b.paths, "REPO_ROOT", repo),
                mock.patch.object(
                    sys, "argv",
                    ["build_omnivoice_cpp", "--cuda", "--package", str(target)],
                ),
                mock.patch.object(b, "which_or_die") as which,
                mock.patch.object(b, "ensure_clone") as clone,
                redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit) as ctx,
            ):
                b.main()
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("promoted build", err.getvalue())
            self.assertIn("promoted-1", err.getvalue())
            which.assert_not_called()
            clone.assert_not_called()

    def test_cli_package_to_unpromoted_target_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            repo = self._make_repo(td, "promoted-1")
            target = repo / "artifacts" / "models" / "new-build" / "build" / "windows-x64" / "cpu"
            tc = b.ToolchainInfo(backend="cpu", cc="gcc", cxx="g++")
            with (
                mock.patch.object(b.paths, "REPO_ROOT", repo),
                mock.patch.object(
                    sys, "argv",
                    ["build_omnivoice_cpp", "--cpu", "--skip-verify", "--package", str(target)],
                ),
                mock.patch.object(b, "which_or_die"),
                mock.patch.object(b, "ensure_clone"),
                mock.patch.object(b, "toolchain", return_value=tc),
                mock.patch.object(b, "run", return_value=mock.Mock(returncode=0)),
                mock.patch.object(b, "package") as pkg_call,
                redirect_stdout(io.StringIO()),
            ):
                b.main()
            pkg_call.assert_called_once()
            self.assertEqual(pkg_call.call_args.args[1], target.resolve())


class TestVendorStatusFilter(unittest.TestCase):
    def test_ignores_both_generated_backend_build_dirs(self):
        vendor = Path("V")
        status = (
            "?? build-cuda/\n"
            "?? build/\n"
            " M src/voice-design.h\n"
            "?? src/new.cpp\n"
        )
        self.assertEqual(
            b.filtered_vendor_status(status, vendor, ignore=vendor / "build"),
            [" M src/voice-design.h", "?? src/new.cpp"],
        )

    def test_ignores_custom_active_build_dir_only(self):
        vendor = Path("V")
        status = (
            "?? build-cuda/\n"
            "?? custom-build/\n"
            "?? custom-build/file.txt\n"
            "?? src/x.cpp\n"
        )
        self.assertEqual(
            b.filtered_vendor_status(status, vendor, ignore=vendor / "custom-build"),
            ["?? src/x.cpp"],
        )


class TestPackageLayout(unittest.TestCase):
    def test_package_extras_only_leaf_files(self):
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "cuda"
            pkg.mkdir()
            (pkg.parent / "vulkan").mkdir()
            (pkg.parent / "vulkan" / "VERSION.txt").write_text("sibling", encoding="utf-8")
            (pkg / "a.exe").write_bytes(b"x")
            (pkg / "stray.txt").write_text("extra", encoding="utf-8")
            (pkg / "subdir").mkdir()
            self.assertEqual(b.package_extras(pkg, {"a.exe"}), ["stray.txt"])

    def test_package_ignores_sibling_backend_dirs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build = root / "build"
            build.mkdir()
            for name in b.BINARIES:
                (build / (name + b.EXE_SUFFIX)).write_bytes(b"bin")
            pkg = root / "release" / "windows-x64" / "cuda"
            sibling = pkg.parent / "vulkan"
            sibling.mkdir(parents=True)
            (sibling / "VERSION.txt").write_text("keep", encoding="utf-8")
            tc = b.ToolchainInfo(backend="cuda", cc="cl", cxx="cl")
            with (
                mock.patch.object(b, "IS_WINDOWS", False),
                mock.patch.object(b, "write_version_txt"),
                mock.patch.object(b, "write_sums"),
            ):
                with redirect_stdout(io.StringIO()) as out:
                    b.package(build, pkg, "cuda", tc, "86")
                text = out.getvalue()
                self.assertNotIn("unexpected files", text)
                self.assertNotIn("vulkan", text.lower())
                self.assertEqual((sibling / "VERSION.txt").read_text(encoding="utf-8"), "keep")
                for name in b.BINARIES:
                    self.assertTrue((pkg / (name + b.EXE_SUFFIX)).is_file())
                (pkg / "stray.txt").write_text("extra", encoding="utf-8")
                with redirect_stdout(io.StringIO()) as out2:
                    b.package(build, pkg, "cuda", tc, "86")
            text2 = out2.getvalue()
            self.assertIn("stray.txt", text2)
            self.assertNotIn("vulkan", text2.lower())


class TestCmdEnvHelpers(unittest.TestCase):
    def test_parse_set_output(self):
        text = "A=1\r\nPath=C:\\x;C:\\y\r\n=ignored=C:\\\r\nbad line\r\nB=x=y\r\n"
        self.assertEqual(
            b.parse_cmd_set_output(text),
            {"A": "1", "Path": "C:\\x;C:\\y", "B": "x=y"},
        )

    def test_merge_env_is_case_insensitive(self):
        merged = b.merge_env({"PATH": "old", "OTHER": "1"}, {"Path": "new", "X": "2"})
        self.assertEqual(b.env_get(merged, "PATH"), "new")
        self.assertNotIn("PATH", merged)
        self.assertEqual(merged["OTHER"], "1")

    def test_vcvars_override(self):
        with tempfile.TemporaryDirectory() as td:
            bat = Path(td) / "vcvars64.bat"
            bat.write_text("@echo off\n", encoding="ascii")
            self.assertEqual(b.find_vcvars64({"VCVARS64": str(bat)}), bat)
            with self.assertRaises(FileNotFoundError):
                b.find_vcvars64({"VCVARS64": str(Path(td) / "missing.bat")})


class TestVersionTxt(unittest.TestCase):
    def test_cuda_version_lines(self):
        lines = b.version_txt_lines(
            "cuda", "cl.exe 19.52", "cmake version 4.4.2", "2026-12-18",
            cuda_arch="86", nvcc_ver="nvcc: release 13.5", platform_name="windows-x64",
            windows=True,
        )
        self.assertIn("backend:    CUDA (GGML_CUDA=ON)", lines)
        self.assertIn("platform:   windows-x64", lines)
        self.assertIn("cuda arch:  86", lines)
        self.assertIn("nvcc:       nvcc: release 13.5", lines)
        text = "\n".join(lines)
        self.assertIn("--cuda --package artifacts/models/<new-build-id>/build/windows-x64/cuda", text)
        self.assertIn("cudart64", text)
        self.assertIn("cublas64", text)
        self.assertNotIn("MSYS2", text)
        self.assertNotIn("GGML_VULKAN=ON", text)

    def test_vulkan_version_lines_unchanged(self):
        lines = b.version_txt_lines(
            "vulkan", "g++.exe 16.2.0", "cmake version 4.4.2", "2026-12-18",
            platform_name="windows-x64", windows=True,
        )
        self.assertIn("backend:    Vulkan (GGML_VULKAN=ON)", lines)
        self.assertIn(
            "runtime:    MSYS2 ucrt64 DLLs included in this directory; "
            "vulkan-1.dll comes from the GPU driver",
            lines,
        )
        self.assertIn("platform:   windows-x64", lines)

    def test_cpu_and_linux_notes(self):
        lines = b.version_txt_lines(
            "cpu", "gcc 14", "cmake", "2026-12-18", platform_name="linux-x64", windows=False,
        )
        self.assertIn("backend:    CPU (GGML_VULKAN=OFF)", lines)
        self.assertIn(
            "--cpu --package artifacts/models/<new-build-id>/build/linux-x64/cpu",
            "\n".join(lines),
        )
        note = b.runtime_note("cuda", False)
        self.assertIn("libcudart", note)
        self.assertIn("libcuda.so.1", note)


class TestCudaInstallHelp(unittest.TestCase):
    def test_windows_help(self):
        text = b.cuda_install_help(windows=True)
        for needle in ("Visual Studio Build Tools", "Desktop development with C++",
                       "CUDA Toolkit", "VCVARS64", "nvcc"):
            self.assertIn(needle, text)

    def test_linux_help(self):
        text = b.cuda_install_help(windows=False)
        self.assertIn("nvidia-cuda-toolkit", text)
        self.assertIn("nvcc", text)


class TestCmakeCommand(unittest.TestCase):
    def test_cuda_command_uses_msvc_and_cuda_flags_without_gcc(self):
        tc = b.ToolchainInfo(
            backend="cuda",
            cc=r"C:\VS\cl.exe",
            cxx=r"C:\VS\cl.exe",
            cuda_nvcc=r"C:\CUDA\bin\nvcc.exe",
            cuda_root=Path(r"C:\CUDA"),
            cuda_bin=Path(r"C:\CUDA\bin"),
            cuda_arch="86",
        )
        cmd = b.cmake_configure_command(Path("V"), Path("B"), "cuda", tc, "86", windows=True)
        self.assertEqual(cmd[cmd.index("-G") + 1], "Ninja")
        self.assertIn("-DCMAKE_BUILD_TYPE=Release", cmd)
        self.assertIn("-DGGML_CUDA=ON", cmd)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86", cmd)
        self.assertIn("-DCMAKE_CUDA_HOST_COMPILER=" + b._cmake_path(r"C:\VS\cl.exe"), cmd)
        self.assertFalse(any("gcc" in arg or "g++" in arg for arg in cmd))
        self.assertNotIn("-DGGML_VULKAN=ON", cmd)

    def test_cuda_linux_keeps_gcc_host_compiler(self):
        tc = b.ToolchainInfo(
            backend="cuda",
            cc="/usr/bin/gcc",
            cxx="/usr/bin/g++",
            cuda_nvcc="/usr/local/cuda/bin/nvcc",
            cuda_root=Path("/usr/local/cuda"),
            cuda_bin=Path("/usr/local/cuda/bin"),
            cuda_arch="86",
        )
        cmd = b.cmake_configure_command(Path("V"), Path("B"), "cuda", tc, "86", windows=False)
        self.assertIn("-DCMAKE_C_COMPILER=/usr/bin/gcc", cmd)
        self.assertIn("-DCMAKE_CXX_COMPILER=/usr/bin/g++", cmd)
        self.assertIn("-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc", cmd)
        self.assertFalse(any(arg.startswith("-DCMAKE_CUDA_HOST_COMPILER=") for arg in cmd))

    def test_vulkan_command_shape_unchanged(self):
        tc = b.ToolchainInfo(
            backend="vulkan",
            cc=r"C:\msys64\ucrt64\bin\gcc.exe",
            cxx=r"C:\msys64\ucrt64\bin\g++.exe",
            prefix=r"C:\msys64\ucrt64",
            sysroot=Path(r"C:\msys64\ucrt64"),
        )
        cmd = b.cmake_configure_command(Path("V"), Path("B"), "vulkan", tc, None, windows=True)
        self.assertIn("-DGGML_VULKAN=ON", cmd)
        self.assertIn(r"-DCMAKE_PREFIX_PATH=C:\msys64\ucrt64", cmd)
        self.assertFalse(any("GGML_CUDA" in arg for arg in cmd))


if __name__ == "__main__":
    unittest.main(verbosity=2)
