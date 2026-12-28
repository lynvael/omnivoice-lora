r"""Rebuild every deployable model artifact from one LoRA checkpoint or LoRA soup.

    python -m mita.model.rebuild_models \
        --checkpoint artifacts\runs\train\mita_clean_run1\checkpoint-2400
    python -m mita.model.rebuild_models \
        --soup artifacts\runs\train\mita_v1\soup-345 --build-id 20261226T000208Z-soup-345 --yes --force

Dry-run by default (prints plan, writes nothing). --yes executes:
  models/ -> models_compact/ -> models_compact_pruned/ -> models_gguf/
with models_compact/ removed after the prune. It then copies the HF card
(docs/hf/README.md -> <output_root>/README.md) and writes the private build.json with
status "incomplete" (finalize it after packaging binaries; see mita.model.build_manifest).
The default output root is artifacts/models/<build-id> (build id defaults to
<UTC timestamp>-<source label>); --output-root overrides it. Existing outputs are only replaced
with --force and are backed up + restored on failure. Promoted builds (referenced by a release
record under artifacts/releases/) are refused even with --force: use a new build ID instead.
Default logs go to artifacts/logs/model_builds/. Local only: base resolution is offline
(local dir or HF cache via snapshot_download(local_files_only=True)).
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from mita import paths
from mita.model import build_manifest
from mita.model.build_manifest import GGUF_FILES, MODELS_REQUIRED, PRUNED_REQUIRED
from mita.train.merge_lora import base_refs_equivalent

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # pyright: ignore[reportAttributeAccessIssue]

ROOT = paths.repo_root()
VENDOR_PY = paths.vendor_root() / "OmniVoice" / ".venv" / "Scripts" / "python.exe"
DEFAULT_PYTHON = VENDOR_PY if VENDOR_PY.is_file() else Path(sys.executable)
DEFAULT_BASE = "k2-fsa/OmniVoice"

MODELS = "models"
COMPACT = "models_compact"
PRUNED = "models_compact_pruned"
GGUF = "models_gguf"
LEFTOVER_SUFFIXES = (".partial", ".old")
BACKUP_PREFIX = ".rebuild_backup_"
CARD_SOURCE_REL = Path("docs") / "hf" / "README.md"

BASE_FILES = ("model.safetensors", "config.json", "audio_tokenizer/model.safetensors")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
QUANTIZE_CANDIDATES = (
    paths.vendor_root() / "omnivoice.cpp" / "build" / "quantize.exe",
    paths.vendor_root() / "omnivoice.cpp" / "build" / "quantize",
    paths.vendor_root() / "omnivoice.cpp" / "build" / "Release" / "quantize.exe",
    paths.vendor_root() / "omnivoice.cpp" / "build" / "cuda" / "quantize.exe",
)


class RebuildError(RuntimeError):
    """Expected rebuild failure; main prints ABORT and exits 1."""


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_file_size(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def overlaps(a: Path, b: Path) -> bool:
    return a == b or b in a.parents or a in b.parents


def sibling_leftover_paths(path: Path) -> list[Path]:
    """Tool temp siblings for an output dir (build_compact_model / prune_text_vocab convention)."""
    return [Path(str(path) + suf) for suf in LEFTOVER_SUFFIXES]


def managed_top_level_names() -> set[str]:
    names = {MODELS, COMPACT, PRUNED, GGUF, "README.md", build_manifest.MANIFEST_FILENAME}
    for base in (COMPACT, PRUNED, GGUF):
        names.update(f"{base}{suffix}" for suffix in LEFTOVER_SUFFIXES)
    return names


def is_managed_top_level(name: str) -> bool:
    return name in managed_top_level_names() or name.startswith(BACKUP_PREFIX)


def entry_is_nonempty(entry: Path) -> bool:
    return (not entry.is_dir()) or any(entry.iterdir())


def existing_sibling_leftovers(path: Path) -> list[Path]:
    return [p for p in sibling_leftover_paths(path) if p.exists()]


def gguf_internal_temp_files(d: Path) -> list[Path]:
    """convert_mita_gguf stages <name>.gguf.partial INSIDE models_gguf/."""
    if not d.is_dir():
        return []
    return sorted(p for p in d.rglob("*") if p.is_file() and p.name.endswith(".partial"))


def existing_backup_dirs(output_root: Path) -> list[Path]:
    if not output_root.is_dir():
        return []
    return sorted(p for p in output_root.iterdir() if p.is_dir() and p.name.startswith(BACKUP_PREFIX))


def write_report_file(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def manifest(d: Path) -> dict[str, tuple[int, int]]:
    return {p.relative_to(d).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns) for p in d.rglob("*") if p.is_file()}


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "model"


# ---------------------------------------------------------------- source / base
def detect_source(path: Path) -> str:
    """Return 'checkpoint' or 'soup' from the source contents; RebuildError otherwise."""
    if not path.is_dir():
        raise RebuildError(f"source dir does not exist: {path}")
    has_soup = (path / "soup_meta.json").is_file()
    missing = [name for name in ADAPTER_FILES if not (path / name).is_file()]
    if has_soup:
        if missing:
            raise RebuildError(f"soup {path} is missing adapter files: {missing}")
        return "soup"
    if missing:
        raise RebuildError(
            f"{path} is not a LoRA checkpoint/soup dir: missing {missing} "
            "(expected adapter_config.json + adapter_model.safetensors)"
        )
    return "checkpoint"


def resolve_source(args) -> tuple[str, Path]:
    if args.checkpoint is not None:
        path = Path(args.checkpoint).resolve()
        if path.is_dir() and (path / "soup_meta.json").is_file():
            raise RebuildError(
                f"--checkpoint {path} contains soup_meta.json (it is a LoRA soup); pass it with --soup instead"
            )
        return detect_source(path), path
    path = Path(args.soup).resolve()
    if (
        path.is_dir()
        and not (path / "soup_meta.json").is_file()
        and all((path / name).is_file() for name in ADAPTER_FILES)
    ):
        raise RebuildError(f"--soup {path} has no soup_meta.json (plain adapter checkpoint); pass it with --checkpoint")
    kind = detect_source(path)
    if kind != "soup":
        raise RebuildError(f"--soup {path} is not a LoRA soup dir (missing soup_meta.json)")
    return kind, path


def load_adapter_config(source: Path) -> dict:
    cfg_path = source / "adapter_config.json"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as e:
        raise RebuildError(f"cannot parse {cfg_path}: {type(e).__name__}: {e}") from e
    if not isinstance(cfg, dict):
        raise RebuildError(f"{cfg_path}: expected a JSON object")
    missing = [k for k in ("r", "lora_alpha") if k not in cfg]
    if missing:
        raise RebuildError(f"{cfg_path}: missing keys {missing}")
    return cfg


def load_soup_meta(source: Path) -> dict | None:
    p = source / "soup_meta.json"
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        raise RebuildError(f"cannot parse {p}: {type(e).__name__}: {e}") from e
    if not isinstance(doc, dict):
        raise RebuildError(f"{p}: expected a JSON object")
    return doc


def resolve_base(ref: str) -> Path:
    """Resolve a local base dir as-is, else the local HF cache only (no network)."""
    if os.path.isdir(ref):
        return Path(ref).resolve()
    try:
        from huggingface_hub import snapshot_download

        snap = snapshot_download(ref, local_files_only=True)
    except Exception as e:
        raise RebuildError(
            f"base model {ref!r} is not a local dir and not available in the local HF cache "
            f"({type(e).__name__}: {e}); pass --base-model <local dir> or populate the cache once online"
        ) from e
    return Path(snap).resolve()


# ---------------------------------------------------------------- probes
def _run_probe(code: str, python: Path, env_extra: dict[str, str] | None = None) -> tuple[int, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    if env_extra:
        env.update(env_extra)
    try:
        proc = subprocess.run(
            [str(python), "-c", code],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
    except Exception as e:
        return 1, f"{type(e).__name__}: {e}"
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    detail = out if proc.returncode == 0 else (err.splitlines()[-1] if err else out)
    return proc.returncode, detail


def probe_runtime(python: Path) -> str:
    code = (
        "import torch, safetensors, omnivoice, tokenizers, transformers\n"
        "print(f'torch {torch.__version__} safetensors {safetensors.__version__} "
        "tokenizers {tokenizers.__version__} transformers {transformers.__version__}')"
    )
    rc, detail = _run_probe(code, python)
    if rc != 0:
        raise RebuildError(
            f"--python {python} cannot import torch/safetensors/tokenizers/transformers/omnivoice: "
            f"{detail}; use the vendor venv {VENDOR_PY} or pass --python"
        )
    return detail


def _prepend_pythonpath(pythonpath: Path, base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(base_env or {})
    existing = env.get("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    env["PYTHONPATH"] = str(pythonpath) + (os.pathsep + existing if existing else "")
    return env


def probe_gguf(python: Path, pythonpath: Path) -> str:
    code = (
        "import importlib.metadata as md, gguf, numpy\nprint(f'gguf {md.version(\"gguf\")} numpy {numpy.__version__}')"
    )
    rc, detail = _run_probe(code, python, _prepend_pythonpath(pythonpath))
    if rc != 0:
        raise RebuildError(
            f"--python {python} cannot import gguf+numpy with PYTHONPATH={pythonpath}: {detail}; "
            "extract/install the gguf package locally or pass --gguf-pythonpath DIR"
        )
    return detail


def discover_gguf_pythonpaths() -> list[Path]:
    """Local extracted gguf packages in uv cache archives (gguf/__init__.py + dist-info)."""
    roots = [
        Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "uv" / "cache" / "archive-v0",
        Path.home() / ".cache" / "uv" / "archive-v0",
    ]
    found: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for entry in sorted(root.iterdir()):
            if entry in seen or not entry.is_dir():
                continue
            if (entry / "gguf" / "__init__.py").is_file() and any(entry.glob("gguf-*.dist-info")):
                seen.add(entry)
                found.append(entry)
    return found


def resolve_gguf_pythonpath(explicit: str | None, python: Path) -> tuple[Path, str]:
    if explicit:
        cand = Path(explicit).resolve()
        if not (cand / "gguf" / "__init__.py").is_file():
            raise RebuildError(f"--gguf-pythonpath {cand} does not contain gguf/__init__.py")
        return cand, probe_gguf(python, cand)
    candidates = discover_gguf_pythonpaths()
    if not candidates:
        raise RebuildError(
            "gguf package not found locally: no uv cache archive has gguf/__init__.py + gguf-*.dist-info; "
            "install/extract gguf locally and pass --gguf-pythonpath DIR "
            "(numpy/yaml/tqdm must be importable by --python)"
        )
    errors = []
    for cand in candidates:
        try:
            return cand, probe_gguf(python, cand)
        except RebuildError as e:
            errors.append(f"{cand}: {e}")
    raise RebuildError(
        "gguf+numpy unavailable with discovered gguf package(s): "
        + "; ".join(errors[:3])
        + "; pass --gguf-pythonpath DIR or install gguf/numpy"
    )


def find_quantize_binary() -> Path:
    for cand in QUANTIZE_CANDIDATES:
        if cand.is_file():
            return cand
    raise RebuildError("quantize binary not found; expected one of: " + ", ".join(str(p) for p in QUANTIZE_CANDIDATES))


def resolve_python(path_arg: str) -> Path:
    p = Path(path_arg).resolve()
    if not p.is_file():
        raise RebuildError(f"--python {p} does not exist; use the vendor venv {VENDOR_PY} or pass --python PATH")
    return p


# ---------------------------------------------------------------- commands / preflight
def step_commands(ctx: dict) -> list[dict]:
    py = str(ctx["python"])
    return [
        {
            "name": "merge_lora",
            "command": [
                py,
                "-m",
                "mita.train.merge_lora",
                "--checkpoint",
                str(ctx["source"]),
                "--base-model",
                str(ctx["base_path"]),
                "--out-dir",
                str(ctx["models"]),
                "--yes",
            ],
            "log": "01_merge_lora.log",
        },
        {
            "name": "build_compact_model",
            "command": [
                py,
                "-m",
                "mita.model.build_compact_model",
                "--src",
                str(ctx["models"]),
                "--dst",
                str(ctx["compact"]),
            ],
            "log": "02_build_compact_model.log",
        },
        {
            "name": "prune_text_vocab",
            "command": [
                py,
                "-m",
                "mita.model.prune_text_vocab",
                "--src",
                str(ctx["compact"]),
                "--dst",
                str(ctx["pruned"]),
                "--force",
            ],
            "log": "03_prune_text_vocab.log",
        },
        {
            "name": "remove_compact",
            "command": None,
            "log": None,
        },
        {
            "name": "convert_mita_gguf",
            "command": [
                py,
                "-m",
                "mita.gguf.convert_mita_gguf",
                "--model-dir",
                str(ctx["pruned"]),
                "--out-dir",
                str(ctx["gguf"]),
                "--force",
            ],
            "log": "04_convert_mita_gguf.log",
            "pythonpath": str(ctx["gguf_pythonpath"]),
        },
    ]


def preflight(args) -> dict:
    """Validate inputs/tools/output state before any writing. Raises RebuildError on first FAIL."""

    def check(name: str, ok: bool, detail: str) -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<44} {detail}")
        if not ok:
            raise RebuildError(f"{name}: {detail}")

    try:
        kind, source = resolve_source(args)
        src_ok, src_detail = True, f"{kind}: {source}"
    except RebuildError as e:
        kind, source, src_ok, src_detail = "", Path("."), False, str(e)
    check("source is a valid checkpoint/soup", src_ok, src_detail)
    assert source is not None

    try:
        cfg = load_adapter_config(source)
        cfg_ok = True
        cfg_detail = (
            f"r={cfg.get('r')} lora_alpha={cfg.get('lora_alpha')} "
            f"targets={len(cfg.get('target_modules') or [])} "
            f"base={cfg.get('base_model_name_or_path')!r}"
        )
    except RebuildError as e:
        cfg, cfg_ok, cfg_detail = {}, False, str(e)
    check("adapter_config.json valid", cfg_ok, cfg_detail)

    soup_meta: dict | None = None
    if kind == "soup":
        try:
            soup_meta = load_soup_meta(source)
            soup_ok = isinstance(soup_meta, dict)
            soup_detail = (
                f"name={soup_meta.get('name')!r} steps={soup_meta.get('steps')}"
                if soup_ok and soup_meta is not None
                else "missing soup_meta.json"
            )
        except RebuildError as e:
            soup_meta, soup_ok, soup_detail = None, False, str(e)
        check("soup_meta.json valid", soup_ok, soup_detail)

    adapter_sha, adapter_bytes = sha256_file_size(source / "adapter_model.safetensors")
    cfg_sha, cfg_bytes = sha256_file_size(source / "adapter_config.json")
    check("adapter weights sha256 (record)", True, f"{adapter_sha[:16]}… {adapter_bytes:,} B")
    check("adapter config sha256 (record)", True, f"{cfg_sha[:16]}… {cfg_bytes:,} B")
    if isinstance(soup_meta, dict) and soup_meta.get("soup_sha256"):
        check(
            "soup_meta.json soup_sha256 matches adapter",
            soup_meta["soup_sha256"] == adapter_sha,
            f"meta {str(soup_meta['soup_sha256'])[:16]}… actual {adapter_sha[:16]}…",
        )

    try:
        base = resolve_base(args.base_model)
        base_ok, base_detail = True, f"{args.base_model} -> {base}"
    except RebuildError as e:
        base, base_ok, base_detail = Path("."), False, str(e)
    check("base model resolves (local/cache)", base_ok, base_detail)

    missing_base = [rel for rel in BASE_FILES if not (base / rel).is_file()]
    check(
        "base files present",
        not missing_base,
        f"{base} ({len(BASE_FILES)} required)" + (f"; MISSING {missing_base}" if missing_base else ""),
    )

    trained_from = cfg.get("base_model_name_or_path")
    match = base_refs_equivalent(trained_from, base)
    detail = "match" if match else f"adapter says {trained_from!r} but base is {str(base)!r}"
    if not match and trained_from:
        detail += f" (or pass --base-model {trained_from!r})"
    check("base match (trained-from == base)", match, detail)

    try:
        python = resolve_python(args.python)
        py_ok, py_detail = True, str(python)
    except RebuildError as e:
        python, py_ok, py_detail = Path(args.python), False, str(e)
    check("--python exists", py_ok, py_detail)

    try:
        rt_detail = probe_runtime(python)
        rt_ok = True
    except RebuildError as e:
        rt_detail, rt_ok = str(e), False
    check("--python has torch+safetensors+omnivoice", rt_ok, rt_detail)

    gguf_pythonpath: Path | None = None
    gguf_detail = ""
    try:
        gguf_pythonpath, gguf_detail = resolve_gguf_pythonpath(args.gguf_pythonpath, python)
        gguf_ok, gguf_msg = True, f"{gguf_pythonpath} ({gguf_detail})"
    except RebuildError as e:
        gguf_ok, gguf_msg = False, str(e)
    check("gguf capability (gguf+numpy)", gguf_ok, gguf_msg)
    assert gguf_pythonpath is not None

    quantize: Path | None = None
    try:
        quantize = find_quantize_binary()
        q_ok, q_msg = True, str(quantize)
    except RebuildError as e:
        q_ok, q_msg = False, str(e)
    check("quantize binary present", q_ok, q_msg)
    assert quantize is not None

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    label = _slug(source.name)
    build_id_arg = getattr(args, "build_id", None)
    if build_id_arg is not None:
        try:
            build_id = paths.validate_build_id(build_id_arg)
        except ValueError as e:
            check("build_id is a safe slug", False, str(e))
            raise RebuildError(f"build_id is a safe slug: {e}") from e
        check("build_id is a safe slug", True, build_id)
    else:
        build_id = f"{stamp}-{label}"
    if args.output_root:
        output_root = Path(args.output_root).resolve()
    else:
        output_root = (paths.builds_root() / build_id).resolve()
    if output_root.exists() and not output_root.is_dir():
        check("output_root is dir or absent", False, f"{output_root} exists and is not a directory")
    check("output_root is dir or absent", True, str(output_root))
    try:
        target_build_id = paths.validate_build_id(output_root.name)
        check("output_root name is a safe build id", True, target_build_id)
    except ValueError as e:
        check("output_root name is a safe build id", False, str(e))
        raise RebuildError(f"output_root name is a safe build id: {e}") from e
    promoted_conflict = build_manifest.promoted_build_conflict(output_root)
    check(
        "output_root is not a promoted build",
        promoted_conflict is None,
        promoted_conflict or str(output_root),
    )
    protected_conflict = paths.protected_write_reason(output_root)
    check(
        "output_root is an allowed write target",
        protected_conflict is None,
        protected_conflict or str(output_root),
    )
    root_entries = (
        sorted(output_root.iterdir(), key=lambda p: p.name) if output_root.is_dir() else []
    )
    unexpected_entries = sorted(p.name for p in root_entries if not is_managed_top_level(p.name))
    if unexpected_entries:
        check(
            "output_root has only managed top-level entries",
            False,
            f"unexpected {unexpected_entries} in {output_root} — refusing even with --force; "
            "move or remove them first",
        )
    check("output_root has only managed top-level entries", True, str(output_root))
    card_source = paths.repo_root() / CARD_SOURCE_REL
    check("card source exists", card_source.is_file(), str(card_source))
    readme_path = output_root / "README.md"
    manifest_file = output_root / build_manifest.MANIFEST_FILENAME
    existing_target_dir = any(entry_is_nonempty(p) for p in root_entries)
    output_paths = {
        "models": output_root / MODELS,
        "compact": output_root / COMPACT,
        "pruned": output_root / PRUNED,
        "gguf": output_root / GGUF,
    }
    not_dir = [f"{key}={p}" for key, p in output_paths.items() if p.exists() and not p.is_dir()]
    check("output paths are dirs or absent", not not_dir, "; ".join(not_dir) if not_dir else str(output_root))
    output_file_paths = {"README.md": readme_path, "build.json": manifest_file}
    not_file = [f"{name}={p}" for name, p in output_file_paths.items() if p.exists() and not p.is_file()]
    check("output files are files or absent", not not_file, "; ".join(not_file) if not_file else str(output_root))
    overlapping = [key for key, p in output_paths.items() if overlaps(p, source) or overlaps(p, base)]
    check(
        "outputs isolated from source/base",
        not overlapping,
        f"output_root={output_root}" + (f"; overlaps: {overlapping}" if overlapping else ""),
    )

    existing_reasons: list[str] = []
    if existing_target_dir:
        existing_reasons.append(
            f"target build dir non-empty ({len(list(output_root.iterdir()))} entries)"
        )
    for name, p in output_file_paths.items():
        if p.exists():
            existing_reasons.append(f"{name} exists")
    states: dict[str, str] = {}
    for key, name in (("models", MODELS), ("pruned", PRUNED), ("gguf", GGUF)):
        p = output_paths[key]
        if not p.exists():
            states[key] = "absent"
        elif not any(p.iterdir()):
            states[key] = "empty"
        else:
            states[key] = f"non-empty ({len(list(p.iterdir()))} entries)"
            existing_reasons.append(f"{name} non-empty")
    compact = output_paths["compact"]
    if compact.exists():
        if any(compact.iterdir()):
            states["compact"] = f"stale non-empty ({len(list(compact.iterdir()))} entries)"
            existing_reasons.append(f"{COMPACT} non-empty")
        else:
            states["compact"] = "empty dir"
    else:
        states["compact"] = "absent"
    leftover_map = {
        "compact": existing_sibling_leftovers(compact),
        "pruned": existing_sibling_leftovers(output_paths["pruned"]),
        "gguf_sibling": existing_sibling_leftovers(output_paths["gguf"]),
        "gguf_internal": gguf_internal_temp_files(output_paths["gguf"]),
    }
    if leftover_map["compact"]:
        existing_reasons.append(f"stale {COMPACT} leftovers {[p.name for p in leftover_map['compact']]}")
    if leftover_map["pruned"]:
        existing_reasons.append(f"stale {PRUNED} leftovers {[p.name for p in leftover_map['pruned']]}")
    if leftover_map["gguf_sibling"]:
        existing_reasons.append(f"stale {GGUF} leftover siblings {[p.name for p in leftover_map['gguf_sibling']]}")
    if leftover_map["gguf_internal"]:
        existing_reasons.append(
            f"stale {GGUF} temp files inside dir "
            f"{[p.relative_to(output_paths['gguf']).as_posix() for p in leftover_map['gguf_internal']]}"
        )
    if existing_reasons and not args.force:
        check(
            "existing outputs absent/empty (or --force)",
            False,
            f"{existing_reasons} in {output_root} — pass --force to replace "
            "(old artifacts are backed up and restored on failure)",
        )
    check(
        "existing outputs absent/empty (or --force)",
        True,
        "; ".join(f"{k}={v}" for k, v in states.items()) + (" (allowed by --force)" if existing_reasons else ""),
    )

    output_notes: dict[str, str] = {}
    for key in ("models", "pruned", "gguf"):
        st = states[key]
        if st.startswith("non-empty"):
            output_notes[key] = f"{st} — backed up, replaced with --force"
        elif st == "empty":
            output_notes[key] = "empty — will be written"
        else:
            output_notes[key] = "absent — will be created"
    compact_note = "absent — will be created"
    if states["compact"].startswith("stale"):
        compact_note = f"{states['compact']} — cleared before build"
    elif states["compact"] == "empty dir":
        compact_note = "empty dir — cleared before build"
    if leftover_map["compact"]:
        compact_note += f"; stashes stale {', '.join(p.name for p in leftover_map['compact'])}"
    output_notes["compact"] = compact_note
    if leftover_map["pruned"]:
        output_notes["pruned"] += f"; stashes stale {', '.join(p.name for p in leftover_map['pruned'])}"
    gguf_left = leftover_map["gguf_sibling"] + leftover_map["gguf_internal"]
    if gguf_left:
        output_notes["gguf"] += f"; replaces stale {', '.join(p.name for p in gguf_left)}"

    stale_backup_dirs = existing_backup_dirs(output_root)
    if stale_backup_dirs:
        print(
            f"  [WARN] existing backup dir(s) under {output_root} left untouched: "
            + ", ".join(str(p) for p in stale_backup_dirs)
        )

    log_dir = (
        Path(args.log_dir).resolve()
        if args.log_dir
        else paths.logs_root() / "model_builds" / f"{label}-{stamp}"
    )

    run_base = f"{stamp}-{os.getpid()}"
    run_id = run_base
    backup_root = output_root / f"{BACKUP_PREFIX}{run_id}"
    col = 1
    while backup_root.exists():
        run_id = f"{run_base}-{col}"
        backup_root = output_root / f"{BACKUP_PREFIX}{run_id}"
        col += 1

    if log_dir.exists() and not log_dir.is_dir():
        check("log dir is dir or absent", False, f"{log_dir} exists and is not a directory")
    check("log dir is dir or absent", True, str(log_dir))
    log_bad = []
    if overlaps(log_dir, output_root):
        log_bad.append(f"overlaps output_root {output_root}")
    if overlaps(log_dir, source) or overlaps(log_dir, base):
        log_bad.append("overlaps source/base")
    protected_log = paths.protected_write_reason(log_dir)
    if protected_log:
        log_bad.append(protected_log)
    check("log dir safe", not log_bad, f"{log_dir}" + (f" — {log_bad}" if log_bad else ""))

    ctx = {
        "kind": kind,
        "source": source,
        "source_manifest": manifest(source),
        "adapter_cfg": cfg,
        "adapter_sha256": adapter_sha,
        "adapter_bytes": adapter_bytes,
        "adapter_config_sha256": cfg_sha,
        "adapter_config_bytes": cfg_bytes,
        "soup_meta": soup_meta,
        "base_spec": args.base_model,
        "base_path": base,
        "python": python,
        "gguf_pythonpath": gguf_pythonpath,
        "quantize_binary": quantize,
        "output_root": output_root,
        "models": output_paths["models"],
        "compact": output_paths["compact"],
        "pruned": output_paths["pruned"],
        "gguf": output_paths["gguf"],
        "log_dir": log_dir,
        "backup_root": backup_root,
        "run_id": run_id,
        "force": bool(args.force),
        "yes": bool(args.yes),
        "build_id": output_root.name,
        "card_source": card_source,
        "readme": readme_path,
        "manifest_path": manifest_file,
        "runtime_detail": rt_detail,
        "gguf_detail": gguf_detail,
        "output_states": states,
        "output_notes": output_notes,
        "existing_outputs": existing_reasons,
        "leftovers": leftover_map,
        "stale_backup_dirs": stale_backup_dirs,
    }
    ctx["steps"] = step_commands(ctx)
    return ctx


def print_plan(ctx: dict) -> None:
    print("\nplan:")
    print(f"  kind:   {ctx['kind']}")
    print(f"  source: {ctx['source']}")
    print(f"  base:   {ctx['base_spec']} -> {ctx['base_path']}")
    print(f"  python: {ctx['python']}")
    print(f"  gguf pythonpath: {ctx['gguf_pythonpath']}")
    print(f"  quantize binary: {ctx['quantize_binary']}")
    print(f"  output root: {ctx['output_root']}")
    for label, key in (
        ("models", "models"),
        ("models_compact", "compact"),
        ("models_compact_pruned", "pruned"),
        ("models_gguf", "gguf"),
    ):
        print(f"    {label:<22} {ctx[key]}  [{ctx['output_notes'][key]}]")
    print(f"  README.md (card)      {ctx['readme']}  [copy of {ctx['card_source']}]")
    print(f"  build.json            {ctx['manifest_path']}  [status incomplete; finalize after packaging]")
    print(f"  log dir: {ctx['log_dir']} (created on --yes)")
    print("steps:")
    for i, step in enumerate(ctx["steps"], 1):
        if step["command"] is None:
            print(f"  {i}. remove intermediate {ctx['compact']} (and .partial/.old leftovers)")
        else:
            print(f"  {i}. $ {subprocess.list2cmdline(step['command'])}")
            if step.get("pythonpath"):
                print(f"     env PYTHONPATH={step['pythonpath']}")


# ---------------------------------------------------------------- execution
def run_tool_command(cmd: list[str], log_path: Path, env_extra: dict[str, str] | None = None) -> int:
    """Run a tool subprocess, streaming combined stdout/stderr to console and log_path."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    if env_extra:
        env.update(env_extra)
    cmdline = subprocess.list2cmdline(cmd)
    print(f"  $ {cmdline}", flush=True)
    with open(log_path, "w", encoding="utf-8", newline="\n") as lf:
        lf.write(f"$ {cmdline}\n")
        lf.flush()
        proc: subprocess.Popen | None = None
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            if proc.stdout is not None:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    lf.write(line)
                    lf.flush()
            return proc.wait()
        except BaseException:
            if proc is not None:
                try:
                    if proc.poll() is None:
                        try:
                            proc.terminate()
                        except Exception:
                            pass
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    try:
                        proc.wait()
                    except Exception:
                        pass
                except Exception:
                    pass
            raise
        finally:
            if proc is not None and proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass


def _require_output_dir(d: Path, required: list[str], label: str) -> None:
    if not d.is_dir():
        raise RebuildError(f"{label}: {d} missing")
    missing = [rel for rel in required if not (d / rel).is_file()]
    if missing:
        raise RebuildError(f"{label}: missing files {missing} in {d}")
    empty = [rel for rel in required if (d / rel).stat().st_size == 0]
    if empty:
        raise RebuildError(f"{label}: empty files {empty} in {d}")


def verify_outputs(ctx: dict) -> dict:
    base, models, pruned, gguf, compact = (ctx["base_path"], ctx["models"], ctx["pruned"], ctx["gguf"], ctx["compact"])
    has_template = (base / "chat_template.jinja").is_file()
    models_required = list(MODELS_REQUIRED) + (["chat_template.jinja"] if has_template else [])
    _require_output_dir(models, models_required, "models")
    marker = models / "MERGE_IN_PROGRESS"
    if marker.exists():
        raise RebuildError(f"models: {marker} still present (incomplete merge)")

    pruned_required = list(PRUNED_REQUIRED) + (["chat_template.jinja"] if has_template else [])
    _require_output_dir(pruned, pruned_required, "models_compact_pruned")
    for p in sibling_leftover_paths(pruned):
        if p.exists():
            raise RebuildError(f"stale {p} left next to models_compact_pruned")

    if compact.exists():
        raise RebuildError(f"intermediate {compact} still exists after prune")
    for p in sibling_leftover_paths(compact):
        if p.exists():
            raise RebuildError(f"intermediate leftover {p} still exists after prune")
    for p in sibling_leftover_paths(gguf):
        if p.exists():
            raise RebuildError(f"stale {p} left next to models_gguf")

    if not gguf.is_dir():
        raise RebuildError(f"models_gguf: {gguf} missing")
    entries = sorted(p.name for p in gguf.iterdir())
    expected = sorted(GGUF_FILES)
    if entries != expected:
        raise RebuildError(f"models_gguf: expected exactly {expected}, found {entries}")
    for name in GGUF_FILES:
        p = gguf / name
        if not p.is_file() or p.stat().st_size == 0:
            raise RebuildError(f"models_gguf: {name} missing or empty")
        with open(p, "rb") as f:
            magic = f.read(4)
        if magic != b"GGUF":
            raise RebuildError(f"models_gguf: {name} magic {magic!r} != b'GGUF'")

    for rel, expected_sha in (
        ("adapter_model.safetensors", ctx["adapter_sha256"]),
        ("adapter_config.json", ctx["adapter_config_sha256"]),
    ):
        p = ctx["source"] / rel
        if not p.is_file():
            raise RebuildError(f"source {p} disappeared during rebuild (must never be modified)")
        actual_sha, _ = sha256_file_size(p)
        if actual_sha != expected_sha:
            raise RebuildError(
                f"source {rel} sha256 changed during rebuild "
                f"(expected {expected_sha[:16]}…, got {actual_sha[:16]}…; must never be modified)"
            )
    if manifest(ctx["source"]) != ctx["source_manifest"]:
        raise RebuildError(f"source {ctx['source']} changed during rebuild (must never be modified)")

    outputs: dict[str, dict] = {}
    for key, d in (("models", models), ("models_compact_pruned", pruned), ("models_gguf", gguf)):
        files: dict[str, dict] = {}
        for p in sorted(d.rglob("*")):
            if p.is_file():
                rel = p.relative_to(d).as_posix()
                sha, size = sha256_file_size(p)
                files[rel] = {"sha256": sha, "bytes": size}
        entry: dict = {
            "path": str(d),
            "files": files,
            "total_bytes": sum(v["bytes"] for v in files.values()),
        }
        if "model.safetensors" in files:
            entry["model_safetensors"] = files["model.safetensors"]
        outputs[key] = entry
    return outputs


def build_provenance(ctx: dict, *, base_sha256: str, base_bytes: int) -> dict:
    """Incomplete-manifest provenance for a rebuild (facts verified in preflight/execute)."""
    cfg = ctx["adapter_cfg"]
    adapter_config = {
        "r": cfg.get("r"),
        "lora_alpha": cfg.get("lora_alpha"),
        "target_modules": cfg.get("target_modules"),
        "modules_to_save": cfg.get("modules_to_save"),
        "base_model_name_or_path": cfg.get("base_model_name_or_path"),
    }
    repo, commit = build_manifest.hf_snapshot_identity(str(ctx["base_path"]))
    source: dict = {
        "kind": ctx["kind"],
        "id": ctx["source"].name,
        "available": True,
        "path": str(ctx["source"]),
        "sha256": ctx["adapter_sha256"],
        "bytes": ctx["adapter_bytes"],
        "adapter_config": adapter_config,
        "recorded": {},
        "verified": {
            "adapter_sha256": ctx["adapter_sha256"],
            "adapter_bytes": ctx["adapter_bytes"],
            "adapter_config_sha256": ctx["adapter_config_sha256"],
            "adapter_config_bytes": ctx["adapter_config_bytes"],
        },
    }
    if ctx.get("soup_meta") is not None:
        source["soup_meta"] = ctx["soup_meta"]
    base = {
        "spec": ctx["base_spec"],
        "resolved_path": str(ctx["base_path"]),
        "repo": repo,
        "commit": commit,
        "model_safetensors_sha256": base_sha256,
        "model_safetensors_bytes": base_bytes,
        "recorded": {},
        "verified": {"model_safetensors_sha256": base_sha256, "model_safetensors_bytes": base_bytes},
    }
    transformations = {
        "pipeline": [
            {"step": "merge_lora", "tool": "mita.train.merge_lora", "record": "models/merge_meta.json"},
            {
                "step": "build_compact_model",
                "tool": "mita.model.build_compact_model",
                "record": "models_compact_pruned/compact_meta.json",
            },
            {
                "step": "prune_text_vocab",
                "tool": "mita.model.prune_text_vocab",
                "record": "models_compact_pruned/prune_meta.json",
            },
            {"step": "convert_mita_gguf", "tool": "mita.gguf.convert_mita_gguf", "record": "models_gguf/"},
            {"step": "hf_card", "tool": "docs/hf/README.md", "record": "README.md"},
        ],
        "settings": {"lora": adapter_config, "gguf_files": list(GGUF_FILES)},
    }
    tool_revisions = {
        "python": sys.version.split()[0],
        "runtime_probe": ctx.get("runtime_detail", ""),
        "gguf_probe": ctx.get("gguf_detail", ""),
        "gguf_pythonpath": str(ctx["gguf_pythonpath"]),
        "quantize_binary": str(ctx["quantize_binary"]),
        "tools": [
            "mita.train.merge_lora",
            "mita.model.build_compact_model",
            "mita.model.prune_text_vocab",
            "mita.gguf.convert_mita_gguf",
        ],
    }
    return {
        "status": "verified",
        "origin": build_manifest.ORIGIN_REBUILD,
        "source": source,
        "base": base,
        "transformations": transformations,
        "tool_revisions": tool_revisions,
        "limitations": [],
    }


def execute(ctx: dict, runner=None) -> dict:
    """Run the 5-step rebuild with backup/rollback and write rebuild_report.json."""
    run_tool = runner or run_tool_command
    log_dir: Path = ctx["log_dir"]
    log_dir.mkdir(parents=True, exist_ok=True)
    report_path = log_dir / "rebuild_report.json"
    backup_root: Path = ctx["backup_root"]
    steps: list[dict] = ctx["steps"]

    base_sha, base_bytes = sha256_file_size(ctx["base_path"] / "model.safetensors")
    cfg = ctx["adapter_cfg"]
    report: dict = {
        "format_version": 1,
        "tool": "mita.model.rebuild_models",
        "created": now_iso(),
        "finished": None,
        "status": "running",
        "error": None,
        "run_id": ctx["run_id"],
        "force": ctx["force"],
        "source_kind": ctx["kind"],
        "source_path": str(ctx["source"]),
        "adapter_sha256": ctx["adapter_sha256"],
        "adapter_bytes": ctx["adapter_bytes"],
        "adapter_config_sha256": ctx["adapter_config_sha256"],
        "adapter_config_bytes": ctx["adapter_config_bytes"],
        "adapter_config": {
            "r": cfg.get("r"),
            "lora_alpha": cfg.get("lora_alpha"),
            "target_modules": cfg.get("target_modules"),
            "modules_to_save": cfg.get("modules_to_save"),
            "base_model_name_or_path": cfg.get("base_model_name_or_path"),
        },
        "soup_meta": ctx.get("soup_meta"),
        "base_spec": ctx["base_spec"],
        "base_path": str(ctx["base_path"]),
        "base_sha256": base_sha,
        "base_model_bytes": base_bytes,
        "python": str(ctx["python"]),
        "gguf_pythonpath": str(ctx["gguf_pythonpath"]),
        "quantize_binary": str(ctx["quantize_binary"]),
        "output_root": str(ctx["output_root"]),
        "backup_root": str(backup_root),
        "log_dir": str(log_dir),
        "preflight_stale_backup_dirs": [str(p) for p in ctx.get("stale_backup_dirs", [])],
        "commands": [],
        "outputs": {},
    }

    touched: set[str] = set()
    backups: dict[str, Path] = {}
    pre_states: dict[str, str] = {}
    stashed: dict[str, list[tuple[Path, Path]]] = {}
    stash_done: set[str] = set()
    compact_started = False
    committed = False

    def artifact_path(key: str) -> Path:
        return ctx[key]

    def prepare_artifact(key: str, path: Path) -> None:
        if path.exists() and not path.is_dir():
            raise RebuildError(f"{path} exists and is not a directory")
        touched.add(key)
        if not path.exists():
            pre_states[key] = "absent"
            return
        if any(path.iterdir()):
            if not ctx["force"]:
                raise RebuildError(f"{path} is non-empty — pass --force to replace it")
            backup_root.mkdir(parents=True, exist_ok=True)
            backup = backup_root / path.name
            if backup.exists():
                remove_path(backup)
            os.replace(str(path), str(backup))
            backups[key] = backup
            pre_states[key] = "backed_up"
            print(f"  [backup] {path} -> {backup}")
        else:
            path.rmdir()
            pre_states[key] = "empty"
            print(f"  [clean] removed empty {path}")

    def prepare_file(key: str, path: Path) -> None:
        """Back up a managed top-level file (README.md / build.json) before replacing it."""
        if path.exists() and not path.is_file():
            raise RebuildError(f"{path} exists and is not a regular file")
        touched.add(key)
        if not path.exists():
            pre_states[key] = "absent"
            return
        backup_root.mkdir(parents=True, exist_ok=True)
        backup = backup_root / path.name
        if backup.exists():
            remove_path(backup)
        os.replace(str(path), str(backup))
        backups[key] = backup
        pre_states[key] = "backed_up"
        print(f"  [backup] {path} -> {backup}")

    def stash_leftovers(key: str, path: Path) -> None:
        """Move pre-existing sibling temp artifacts aside so rollback can restore them."""
        for orig in existing_sibling_leftovers(path):
            backup_root.mkdir(parents=True, exist_ok=True)
            dest = backup_root / orig.name
            if dest.exists():
                remove_path(dest)
            os.replace(str(orig), str(dest))
            stashed.setdefault(key, []).append((orig, dest))
            print(f"  [stash] {orig} -> {dest}")
        stash_done.add(key)

    def remove_compact_outputs() -> None:
        for p in (ctx["compact"], *sibling_leftover_paths(ctx["compact"])):
            if p.exists():
                remove_path(p)

    def clear_compact_for_build() -> None:
        nonlocal compact_started
        stash_leftovers("compact", ctx["compact"])
        compact_started = True
        remove_compact_outputs()

    def rollback() -> list[str]:
        errors: list[str] = []
        if compact_started:
            try:
                remove_compact_outputs()
            except Exception as e:
                errors.append(f"clean compact: {type(e).__name__}: {e}")
        for key in ("pruned", "gguf"):
            if key in stash_done:
                for p in sibling_leftover_paths(artifact_path(key)):
                    if p.exists():
                        try:
                            remove_path(p)
                        except Exception as e:
                            errors.append(f"clean leftover {p}: {type(e).__name__}: {e}")
        for key in sorted(touched):
            path = artifact_path(key)
            try:
                backup = backups.get(key)
                if backup is not None:
                    if path.exists():
                        remove_path(path)
                    os.replace(str(backup), str(path))
                    backups.pop(key, None)
                    print(f"  [restore] restored {path} from backup")
                elif pre_states.get(key) in ("absent", "empty"):
                    if path.exists():
                        remove_path(path)
                    if pre_states.get(key) == "empty":
                        path.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                errors.append(f"restore {key}: {type(e).__name__}: {e}")
        for key in list(stashed):
            for orig, dest in reversed(stashed[key]):
                try:
                    if orig.exists():
                        remove_path(orig)
                    if dest.exists():
                        orig.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(str(dest), str(orig))
                        print(f"  [restore] restored {orig}")
                    else:
                        errors.append(f"stashed leftover missing: {dest}")
                except Exception as e:
                    errors.append(f"restore leftover {orig}: {type(e).__name__}: {e}")
            stashed[key] = []
        if backup_root.exists():
            try:
                if not any(backup_root.iterdir()):
                    backup_root.rmdir()
                elif not errors:
                    shutil.rmtree(backup_root)
                else:
                    print(f"  [warn] backup kept at {backup_root} (restore errors)", file=sys.stderr)
            except Exception as e:
                errors.append(f"backup cleanup: {type(e).__name__}: {e}")
        return errors

    def record(step: dict, status: str, **extra) -> None:
        entry: dict = {"step": step["name"], "command": step["command"], "status": status}
        if step.get("log"):
            entry["log"] = str(log_dir / step["log"])
        if step.get("pythonpath"):
            entry["pythonpath"] = step["pythonpath"]
        entry.update(extra)
        report["commands"].append(entry)

    def mark_skipped() -> None:
        done = {c["step"] for c in report["commands"]}
        for step in steps:
            if step["name"] not in done:
                record(step, "skipped")

    def run_step(step: dict, env_extra: dict[str, str] | None = None) -> None:
        cmd = step["command"]
        assert cmd is not None
        log_path = log_dir / step["log"]
        print(f"\n[{step['name']}]", flush=True)
        t0 = time.time()
        entry: dict = {
            "step": step["name"],
            "command": cmd,
            "status": "running",
            "log": str(log_path),
            "started": now_iso(),
        }
        if step.get("pythonpath"):
            entry["pythonpath"] = step["pythonpath"]
        report["commands"].append(entry)
        try:
            code = run_tool(cmd, log_path, env_extra)
        except BaseException as e:
            entry.update(
                {
                    "status": "failed",
                    "returncode": None,
                    "error": f"{type(e).__name__}: {e}",
                    "seconds": round(time.time() - t0, 1),
                    "finished": now_iso(),
                }
            )
            if isinstance(e, Exception):
                raise RebuildError(f"step {step['name']} failed: {type(e).__name__}: {e} (log: {log_path})") from e
            raise
        entry.update(
            {
                "returncode": code,
                "seconds": round(time.time() - t0, 1),
                "finished": now_iso(),
            }
        )
        if code != 0:
            entry["status"] = "failed"
            raise RebuildError(f"step {step['name']} failed: exit code {code} (log: {log_path})")
        entry["status"] = "ok"

    try:
        # Persist the running report BEFORE the first backup mutation so a crash leaves discoverable state.
        write_report_file(report_path, report)

        # 1. merge LoRA -> models/
        prepare_artifact("models", ctx["models"])
        run_step(steps[0])

        # 2. compact -> models_compact/ (intermediate: cleared first; no --force needed)
        clear_compact_for_build()
        run_step(steps[1])

        # 3. prune -> models_compact_pruned/
        prepare_artifact("pruned", ctx["pruned"])
        stash_leftovers("pruned", ctx["pruned"])
        run_step(steps[2])

        # 4. remove the intermediate models_compact/
        remove_compact_outputs()
        record(steps[3], "ok", detail=f"removed {ctx['compact']} (and .partial/.old leftovers)")
        print(f"\n[remove_compact] removed intermediate {ctx['compact']}")

        # 5. GGUF conversion -> models_gguf/ (PYTHONPATH prepended for the gguf package)
        prepare_artifact("gguf", ctx["gguf"])
        stash_leftovers("gguf", ctx["gguf"])
        run_step(steps[4], _prepend_pythonpath(ctx["gguf_pythonpath"]))

        outputs = verify_outputs(ctx)

        # Card + private incomplete manifest stay inside the rollback boundary until verified.
        prepare_file("readme", ctx["readme"])
        prepare_file("manifest_path", ctx["manifest_path"])
        shutil.copyfile(ctx["card_source"], ctx["readme"])
        card_sha, card_bytes = sha256_file_size(ctx["readme"])
        manifest_files: dict[str, dict] = {}
        for variant in (MODELS, PRUNED, GGUF):
            for rel, entry in outputs[variant]["files"].items():
                manifest_files[f"{variant}/{rel}"] = {"sha256": entry["sha256"], "bytes": entry["bytes"]}
        manifest_files["README.md"] = {"sha256": card_sha, "bytes": card_bytes}
        provenance = build_provenance(ctx, base_sha256=base_sha, base_bytes=base_bytes)
        build_manifest.write_incomplete_manifest(ctx["output_root"], provenance=provenance, files=manifest_files)
        report["readme"] = {"path": str(ctx["readme"]), "sha256": card_sha, "bytes": card_bytes}
        report["build_manifest"] = str(ctx["manifest_path"])

        committed = True  # outputs verified: never roll back to deleted backups after this point
        report["outputs"] = outputs
        report["status"] = "ok"
        report["finished"] = now_iso()
        if backup_root.exists():
            try:
                shutil.rmtree(backup_root)
            except Exception as e:
                report["backup_cleanup_error"] = f"{type(e).__name__}: {e}"
                print(f"  [warn] could not delete backup {backup_root}: {e}", file=sys.stderr)
        try:
            write_report_file(report_path, report)
        except Exception as e:
            print(f"  [warn] could not write success report {report_path}: {e}", file=sys.stderr)
    except BaseException as e:
        if committed:
            report["post_commit_error"] = f"{type(e).__name__}: {e}"
            try:
                write_report_file(report_path, report)
            except Exception as werr:
                print(f"  [warn] could not write post-commit report {report_path}: {werr}", file=sys.stderr)
            raise
        rollback_errors = rollback()
        mark_skipped()
        error_text = str(e) if isinstance(e, RebuildError) else f"{type(e).__name__}: {e}"
        report["status"] = "failed"
        report["error"] = error_text
        report["finished"] = now_iso()
        report["rollback_errors"] = rollback_errors
        try:
            write_report_file(report_path, report)
        except Exception as werr:
            print(f"  [warn] could not write failure report {report_path}: {werr}", file=sys.stderr)
        if not isinstance(e, Exception):
            if rollback_errors:
                print(f"  [warn] rollback errors: {rollback_errors}", file=sys.stderr)
            raise
        msg = error_text
        if str(log_dir) not in msg:
            msg = f"{msg} (log dir: {log_dir})"
        if rollback_errors:
            msg += f"; rollback errors: {rollback_errors}"
            print(f"  [warn] rollback errors: {rollback_errors}", file=sys.stderr)
        raise RebuildError(msg) from e
    return report


def print_summary(report: dict) -> None:
    print("\nrebuild complete:")
    print(f"  source: {report['source_kind']} {report['source_path']}")
    print(f"  adapter sha256: {report['adapter_sha256']} ({report['adapter_bytes']:,} B)")
    print(f"  base: {report['base_path']} (model.safetensors sha256 {report['base_sha256']})")
    for key in ("models", "models_compact_pruned", "models_gguf"):
        out = report["outputs"][key]
        ms = out.get("model_safetensors")
        extra = f"; model.safetensors sha256 {ms['sha256']} ({ms['bytes']:,} B)" if ms else ""
        print(f"  {key}: {len(out['files'])} files, {out['total_bytes']:,} B{extra}")
    if report.get("readme"):
        print(f"  README.md: {report['readme']['path']} ({report['readme']['bytes']:,} B)")
    if report.get("build_manifest"):
        print(f"  build.json: {report['build_manifest']} (status incomplete; finalize after packaging binaries)")
    print(f"  report: {Path(report['log_dir']) / 'rebuild_report.json'}")
    print(f"  logs:   {report['log_dir']}")


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--checkpoint",
        metavar="DIR",
        help="adapter-form LoRA checkpoint dir (adapter_config.json + adapter_model.safetensors)",
    )
    src.add_argument(
        "--soup",
        "--lora-soup",
        dest="soup",
        metavar="DIR",
        help="LoRA soup dir (soup_meta.json + adapter files); alias --lora-soup",
    )
    ap.add_argument(
        "--base-model",
        default=DEFAULT_BASE,
        help="base model: HF repo id (offline cache) or local dir (default: %(default)s)",
    )
    ap.add_argument(
        "--build-id",
        default=None,
        metavar="ID",
        help="safe slug; default output root artifacts/models/<ID> "
             "(default ID: <UTCtimestamp>-<source label>)",
    )
    ap.add_argument(
        "--output-root",
        default=None,
        help="explicit parent dir for models/, models_compact/, models_compact_pruned/, "
             "models_gguf/ (overrides --build-id; default: artifacts/models/<build-id>)",
    )
    ap.add_argument(
        "--python", default=str(DEFAULT_PYTHON), help="vendor python for torch/omnivoice steps (default: %(default)s)"
    )
    ap.add_argument(
        "--gguf-pythonpath",
        default=None,
        metavar="DIR",
        help="dir to prepend to PYTHONPATH for the gguf step (auto-discovered from uv cache archives if omitted)",
    )
    ap.add_argument(
        "--log-dir",
        default=None,
        help="dir for step logs + rebuild_report.json "
             "(default: artifacts/logs/model_builds/<label>-<UTCtimestamp>)",
    )
    ap.add_argument(
        "--yes", action="store_true", help="execute the rebuild (default is a dry-run plan; writes nothing)"
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="allow replacing existing non-empty output artifacts (backed up, restored on failure)",
    )
    return ap


def run(args) -> None:
    print(f"=== rebuild_models ({'BUILD' if args.yes else 'DRY-RUN'}) ===")
    print("preflight:")
    ctx = preflight(args)
    print_plan(ctx)
    if not args.yes:
        print("\nDRY RUN: nothing written. Re-run with --yes to build.")
        return
    report = execute(ctx)
    print_summary(report)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except RebuildError as e:
        print(f"ABORT: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
