"""Shared runtime helpers for Mita eval inference (vendor venv only).

Also applies the in-memory decode-only shim for compact dirs (loads the tokenizer on CPU,
strips encode-only modules, then moves to device so encoder weights never occupy VRAM).
"""

import gc
import json
import re
import sys
import types
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # pyright: ignore[reportAttributeAccessIssue]

import omnivoice.utils.voice_design as vd
from omnivoice.models import omnivoice as om
from omnivoice.models.omnivoice import OmniVoice

from mita.runtime.model_args import MODEL_NAME, validate_model_selection

# A compact dir (mita/model/build_compact_model.py, ADR-0001 option D) ships only
# the audio tokenizer's decode path and carries this marker.
DECODE_ONLY_MARKER = ("audio_tokenizer", "decode_only.json")
DECODE_ONLY_WEIGHTS = ("audio_tokenizer", "model.safetensors")
DECODE_ONLY_FORMAT_VERSION = 1


def _marker_path(model_dir):
    """The decode-only marker for ``model_dir``, or None when the dir is not compact."""
    d = Path(model_dir) if model_dir else None
    if d is None or not d.is_dir():
        return None
    p = d.joinpath(*DECODE_ONLY_MARKER)
    return p if p.is_file() else None


def _strip_audio_tokenizer_encoder(tok, marker, weights_path, marker_path):
    """Delete encode-only audio-tokenizer modules per ``marker``; returns removed names.

    Pure/device-agnostic (reads only the safetensors header). Required because from_pretrained
    only warns on missing weights and random-inits them (~645 MB resident); encode() would run
    on garbage. ``_modules.pop`` really unregisters params; ``encode`` is replaced per instance.
    """
    import torch
    from safetensors import safe_open

    fmt = marker.get("format_version")
    if fmt != DECODE_ONLY_FORMAT_VERSION:
        raise RuntimeError(
            f"{marker_path}: unsupported format_version {fmt!r} "
            f"(this runtime understands {DECODE_ONLY_FORMAT_VERSION}); refusing to guess"
        )
    drop = marker.get("drop") or {}
    declared_keys, prefixes = drop.get("keys"), drop.get("prefixes")
    if not isinstance(declared_keys, list) or not isinstance(prefixes, list) or not prefixes:
        raise RuntimeError(f"{marker_path}: malformed drop.keys / drop.prefixes; refusing to guess")

    # prefixes and keys must agree on top-level modules; an under-declared prefix leaves a random module resident
    prefix_tops = {str(p).split(".", 1)[0] for p in prefixes}
    key_tops = {str(k).split(".", 1)[0] for k in declared_keys}
    if prefix_tops != key_tops:
        raise RuntimeError(
            f"{marker_path}: drop.prefixes top-level modules {sorted(prefix_tops)} do not "
            f"match drop.keys top-level modules {sorted(key_tops)}; refusing to guess"
        )

    weights = Path(weights_path)
    if not weights.is_file():
        raise RuntimeError(f"{weights} is missing, but {marker_path} says this is a decode-only build")
    with safe_open(str(weights), framework="pt", device="cpu") as f:
        shipped = set(f.keys())
    state_keys = set(tok.state_dict())
    missing = state_keys - shipped
    declared = set(declared_keys)
    if missing != declared:
        unexpected = sorted(missing - declared)
        absent = sorted(declared - missing)
        raise RuntimeError(
            f"{weights}: {len(missing)} model tensors have no shipped weight, but the marker "
            f"declares {len(declared)} dropped keys. Unexpected missing ({len(unexpected)}): "
            f"{unexpected[:8]}. Declared but present ({len(absent)}): {absent[:8]}. "
            "Refusing to run: transformers random-initialises missing weights, so decode() "
            "would emit noise."
        )

    modules = []
    for prefix in prefixes:
        name = str(prefix).split(".", 1)[0]
        if name not in modules:
            modules.append(name)
    absent_mods = sorted(n for n in modules if n not in tok._modules)
    if absent_mods:
        raise RuntimeError(
            f"{marker_path} declares drops for modules {sorted(modules)}, but these are not "
            f"registered on the loaded audio tokenizer: {absent_mods[:8]}"
        )

    removed, params, bytes_freed = [], 0, 0
    for name in modules:
        mod = tok._modules.pop(name, None)  # unregisters parameters + buffers
        if mod is None:
            continue
        n = sum(p.numel() for p in mod.parameters())
        b = sum(p.numel() * p.element_size() for p in mod.parameters())
        b += sum(t.numel() * t.element_size() for t in mod.buffers())
        removed.append(name)
        params += n
        bytes_freed += b
        del mod
    if set(removed) != set(modules):
        raise RuntimeError(f"removed {sorted(removed)} but {marker_path} says to drop {sorted(modules)}")

    model_dir = marker_path.parent.parent

    def _encode_unavailable(self, *args, **kwargs):
        raise RuntimeError(
            "audio_tokenizer/encode() is not available in this decode-only build "
            f"({model_dir}): the HuBERT/DAC encoder weights were pruned to save disk and VRAM. "
            "Zero-shot voice cloning from a reference wav needs the full audio_tokenizer/ "
            "directory (see docs/adr/0001-model-compression.md, option D); "
            "a pre-tokenised VoiceClonePrompt still works."
        )

    tok.encode = types.MethodType(_encode_unavailable, tok)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        f"[compact] decode-only audio tokenizer: {len(shipped)} kept weights verified, "
        f"removed {', '.join(removed)} ({params:,} params, {bytes_freed / 2**20:.0f} MiB); "
        "encode() now raises",
        flush=True,
    )
    return removed


def _verify_tokenizer_bytes(weights_path, marker, marker_path):
    """Stat + sha256 the shipped tokenizer file against the marker (warns if hash is absent)."""
    import hashlib

    weights = Path(weights_path)
    want_sha = marker.get("dst_sha256")
    want_bytes = marker.get("dst_bytes")
    st = weights.stat()
    if want_bytes is not None and st.st_size != want_bytes:
        raise RuntimeError(
            f"{weights}: size {st.st_size:,} B != marker dst_bytes {want_bytes:,} B — "
            "the tokenizer file does not match the marker; decode() would emit noise"
        )
    if want_sha is None:
        print(
            f"[compact] warning: {marker_path} has no dst_sha256; tokenizer bytes not verified",
            flush=True,
        )
        return
    h = hashlib.sha256()
    with open(weights, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    got = h.hexdigest()
    if got != want_sha:
        raise RuntimeError(
            f"{weights}: sha256 {got[:16]}… != marker dst_sha256 {want_sha[:16]}… — "
            "the tokenizer bytes do not match the marker; decode() would emit noise"
        )


def _install_cpu_first_tokenizer(model_dir, device):
    """If ``model_dir`` is compact, patch the vendor tokenizer class to load on CPU,
    verify+strip encode-only modules, then move to ``device`` (encoder never enters VRAM).

    Vendor resolves the class from module globals at call time, so no vendor edit is needed.
    Returns the original class when patched (restore in finally), else ``None``.
    """
    marker_path = _marker_path(model_dir)
    if marker_path is None:
        return None
    import torch

    base = om.HiggsAudioV2TokenizerModel

    class _CpuFirstTokenizer(base):
        @classmethod
        def from_pretrained(cls, path, *args, **kwargs):
            kwargs.pop("device_map", None)
            tok = base.from_pretrained(path, *args, device_map="cpu", **kwargs)
            p = Path(path)
            m_path = p / "decode_only.json"
            marker = json.loads(m_path.read_text(encoding="utf-8"))
            weights_path = p / "model.safetensors"
            _verify_tokenizer_bytes(weights_path, marker, m_path)
            _strip_audio_tokenizer_encoder(tok, marker, weights_path, m_path)
            tok = tok.to(device)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return tok

    om.HiggsAudioV2TokenizerModel = _CpuFirstTokenizer
    return base


def _assert_compact_stripped(loaded, model_dir):
    """Post-load check: declared drop modules are gone and encode() raises.

    Does not re-run missing == declared (state dict is already stripped).
    """
    marker_path = _marker_path(model_dir)
    if marker_path is None:
        return
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    tok = getattr(loaded, "audio_tokenizer", None)
    if tok is None:
        return
    prefixes = (marker.get("drop") or {}).get("prefixes") or []
    modules = []
    for prefix in prefixes:
        name = str(prefix).split(".", 1)[0]
        if name not in modules:
            modules.append(name)
    resident = sorted(n for n in modules if n in tok._modules)
    if resident:
        raise RuntimeError(
            f"{marker_path}: compact dir loaded but these encoder modules are still "
            f"resident: {resident} — the CPU-first strip did not run"
        )
    try:
        tok.encode()
    except RuntimeError:
        return
    raise RuntimeError(f"{marker_path}: compact dir loaded but encode() did not raise")


def patch_instruct(instruct: str) -> None:
    """Add instruct items to the shared whitelist in memory.

    Uses ``|=`` to mutate the same set object omnivoice imported by reference (``=`` would rebind).
    """
    items = [x.strip().lower() for x in re.split(r"[\uFF0C,]", instruct) if x.strip()]
    for item in items:
        vd._INSTRUCT_ALL_VALID |= {item}
    for item in items:
        assert om._resolve_instruct(item) == item, (
            f"instruct patch not visible through omnivoice.models.omnivoice for {item!r}"
        )
    assert om._resolve_instruct("female, young adult") == "female, young adult", "native instruct broken after patch"


def load_model(
    device: str = "cuda:0",
    dtype=None,
    lora_adapter: str | None = None,
    model: str | None = None,
    base_model: str | None = None,
):
    """Load OmniVoice once; optionally attach a LoRA adapter or a merged/compact ``model`` dir.

    ``base_model`` is the model loaded before applying ``lora_adapter`` (default MODEL_NAME).
    It requires ``lora_adapter`` and is mutually exclusive with the standalone ``model`` dir.
    Compact-dir CPU-first handling follows the dir actually loaded (``model`` or ``base_model``).
    """
    validate_model_selection(lora_adapter=lora_adapter, model=model, base_model=base_model)
    import torch

    source = model or base_model or MODEL_NAME
    orig_tok_class = _install_cpu_first_tokenizer(source, device)
    try:
        loaded = OmniVoice.from_pretrained(source, device_map=device, dtype=dtype or torch.float16)
    finally:
        if orig_tok_class is not None:
            om.HiggsAudioV2TokenizerModel = orig_tok_class
    if orig_tok_class is not None:
        _assert_compact_stripped(loaded, source)
    if lora_adapter:
        from omnivoice.utils.lora import load_lora_adapter

        loaded = load_lora_adapter(loaded, lora_adapter)
    return loaded


def free_model(model) -> None:
    """Drop the model and release CUDA memory so the next model can load."""
    del model
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
