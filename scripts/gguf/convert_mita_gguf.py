r"""Convert a pruned Mita HF dir (scripts/prune_text_vocab.py output) to omnivoice.cpp GGUFs.

Usage (isolated tool env — the `gguf` package is NOT in the vendor venv; do not touch
vendor/OmniVoice/.venv or its lock):
    uv venv tmp/gguf_tool_venv
    uv pip install --python tmp/gguf_tool_venv/Scripts/python.exe gguf numpy
    tmp/gguf_tool_venv/Scripts/python.exe scripts/gguf/convert_mita_gguf.py \
        --model-dir models_compact_pruned --out-dir models_gguf
    # inspection only (no writes):
    tmp/gguf_tool_venv/Scripts/python.exe scripts/gguf/convert_mita_gguf.py \
        --model-dir models_compact_pruned --inspect-only

Outputs (staged as <name>.partial.gguf, renamed into place after a full write; sizes and
sha256 printed):
    models_gguf/omnivoice-mita-base-F16.gguf        arch "omnivoice-lm"
    models_gguf/omnivoice-mita-tokenizer-F32.gguf   arch "omnivoice-tokenizer"

Compatibility contract: ServeurpersoCom/omnivoice.cpp (read at
https://github.com/ServeurpersoCom/omnivoice.cpp, convert.py + src/bpe.h +
src/gguf-weights.h + src/rvq-codec.h + src/pipeline-codec.cpp + docs/ARCHITECTURE.md,
fetched 2026-12-17; local reference copies in tmp/upstream_ref/ are NOT committed).
This is a project-owned re-implementation of the upstream convert.py logic adapted to
(a) OUR pruned tokenizer/config and (b) the DECODE-ONLY audio tokenizer of models_compact —
it never needs the upstream full HuBERT/DAC-encoder weights.

omnivoice-lm (base):
  * Qwen3 backbone metadata from config.json llm_config (vocab_size = pruned row count);
  * tokenizer BPE: tokenizer.ggml.model="gpt2", dense token list (base vocab + the 33 added
    tokens at their remapped ids at the tail), tokenizer.ggml.merges in source order;
  * special-token metadata omnivoice.special.{denoise,lang_start,lang_end,instruct_start,
    instruct_end,text_start,text_end} read from the PRUNED tokenizer.json added tokens
    (ids are the remapped ones — C++ reads them by content-independent id);
  * audio metadata omnivoice.{num_audio_codebook,audio_vocab_size,audio_mask_id} +
    omnivoice.audio_codebook_weights; omnivoice.tie_word_embeddings bool;
  * tensors from model.safetensors written in SOURCE dtype (F16 stays F16, no cast),
    skipping codebook_layer_offsets (recomputable C++-side, upstream does the same).

omnivoice-tokenizer (decode-only):
  * metadata identical to upstream convert_tokenizer where available: omnivoice.
    {sample_rate,semantic_sample_rate,downsample_factor,codebook_size,codebook_dim},
    omnivoice.acoustic.* and omnivoice.semantic.* from audio_tokenizer/config.json
    (our config carries every key upstream writes, including the semantic/HuBERT config —
    written so a future full-tokenizer merge or the C++ codec can read them);
  * contract flag omnivoice.tokenizer.decode_only = true (GGUF BOOL) — agreed key name with
    the omnivoice.cpp fork owner (Morney); the C++ TTS-only load mode keys on it;
  * tensors: every key present in the compact audio_tokenizer/model.safetensors EXCEPT the
    training-only RVQ EMA buffers (quantizer.quantizers.*.{codebook.cluster_size,
    codebook.embed_avg,codebook.inited}) which upstream also skips. Everything else is kept —
    acoustic_decoder.*, fc2.*, and the full quantizer.* structure (codebook.embed,
    project_in.weight/bias, project_out.weight/bias) because rvq_load expects exactly those
    (~2 MB total). Source dtype F32 passthrough.
  * NO HuBERT pos_conv weight_norm folding (upstream folds semantic_model.encoder.pos_conv
    from parametrizations keys; those keys do not exist in a decode-only dir — asserted).
  * The upstream pipeline_codec_load() additionally hard-requires the ENCODE side
    (fc.weight/fc.bias, DAC encoder, semantic encoder, HuBERT feature stack). That is the
    fork's decode-only load mode (Morney), not this converter's problem: the GGUF
    intentionally contains decode-side tensors only, flagged by omnivoice.tokenizer.decode_only.

Quantization (Q8_0 / Q4_K_M) is done by Morney's vendor/omnivoice.cpp/build/quantize tool,
not here, and ONLY for the base model. The audio tokenizer is shipped as F32 only: at
gguf-0.19/omnivoice.cpp-c860954 time, quantize.exe does NOT block-quantize the
omnivoice-tokenizer arch — both a "Q8_0" and a "Q4_K_M" request produce the identical
F32->F16 cast of the 37 acoustic-decoder conv matrices (RVQ/fc2/snake/biases stay F32;
only general.file_type differs), and that cast has not been validated against the 20/20
audio gate. Mislabeled tokenizer-Q8/Q4 files must not ship; if an F16-cast tokenizer is
ever needed for an experiment, keep it under tmp/ with an honest "...-f16cast.gguf" name.
If the quantize binary exists when this script runs, it is executed for the two base
variants (Q8_0, Q4_K_M); otherwise the exact commands are printed for Hiyuki. Upstream
quantize policy keeps embed_tokens/audio_embeddings as embeds (Q6_K in K-variants) and
treats quantizer.*/fc*/snake as important — see tools/quantize.cpp.

No runtime smoke happens here (omnivoice.cpp owner's job). This script verifies structure:
GGUF re-read, metadata echo, tensor counts/dtypes, tokenizer density vs config vocab_size.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import struct
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]

BASE_NAME = "omnivoice-mita-base-F16.gguf"
TOK_NAME = "omnivoice-mita-tokenizer-F32.gguf"
BASE_ARCH = "omnivoice-lm"
TOK_ARCH = "omnivoice-tokenizer"
EMBED_KEY = "llm.embed_tokens.weight"
SKIP_BASE_TENSORS = {"codebook_layer_offsets"}
# training-only RVQ EMA buffers (upstream convert.py skips exactly these under quantizer)
TOK_SKIP_SUFFIXES = (".codebook.cluster_size", ".codebook.embed_avg", ".codebook.inited")
# encode-side / training-only prefixes that must NOT exist in a decode-only dir
TOK_FORBIDDEN_PREFIXES = ("semantic_model.", "acoustic_encoder.", "encoder_semantic.",
                          "fc.", "fc1.", "decoder_semantic.")
SPECIAL_TAGS = ["<|denoise|>", "<|lang_start|>", "<|lang_end|>", "<|instruct_start|>",
                "<|instruct_end|>", "<|text_start|>", "<|text_end|>"]


def die(msg: str) -> None:
    print(f"ABORT: {msg}", file=sys.stderr)
    sys.exit(1)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def log(tag: str, msg: str) -> None:
    print(f"[{tag}] {msg}", flush=True)


def rename_with_retry(src: Path, target: Path, attempts: int = 6) -> None:
    """os.replace with backoff: Defender/the indexer can transiently lock fresh writes."""
    last = None
    for i in range(attempts):
        try:
            os.replace(str(src), str(target))
            return
        except PermissionError as e:
            last = e
            time.sleep(2.0 * (i + 1))
    raise last


# ---------------------------------------------------------------- safetensors reading (no torch)
def read_sf_header(path: Path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(n))
    meta.pop("__metadata__", None)
    return meta, 8 + n


def sf_metadata(path: Path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
    return head.get("__metadata__")


def add_tensor_passthrough(w, name: str, sf_path: Path, hdr_size: int, info: dict) -> int:
    """Write one tensor in its source dtype: F32 stays F32, BF16 stays BF16, F16 stays F16."""
    import numpy as np

    dtype_str, shape = info["dtype"], info["shape"]
    off0, off1 = info["data_offsets"]
    nbytes = off1 - off0
    with open(sf_path, "rb") as f:
        f.seek(hdr_size + off0)
        raw = f.read(nbytes)
    if dtype_str == "F32":
        arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        w.add_tensor(name, arr)
    elif dtype_str == "BF16":
        import gguf

        arr = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        w.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.BF16)
    elif dtype_str == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).reshape(shape)
        w.add_tensor(name, arr)
    else:
        raise RuntimeError(f"unsupported dtype {dtype_str} for {name}")
    return nbytes


# ---------------------------------------------------------------- tokenizer pieces
def load_tokenizer_parts(model_dir: Path):
    tj = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    model = tj.get("model", {})
    if model.get("type") != "BPE":
        raise RuntimeError(f"expected BPE tokenizer, got {model.get('type')!r}")
    vocab = model.get("vocab", {})
    added = tj.get("added_tokens", [])
    merges = [" ".join(m) if isinstance(m, list) else m for m in model.get("merges", [])]
    max_id = max(max(vocab.values(), default=-1), max((a["id"] for a in added), default=-1))
    tokens = [""] * (max_id + 1)
    for tok_str, tok_id in vocab.items():
        if 0 <= tok_id <= max_id:
            tokens[tok_id] = tok_str
    for a in added:
        tokens[a["id"]] = a["content"]
    if any(t == "" for t in tokens):
        gaps = [i for i, t in enumerate(tokens) if t == ""][:5]
        raise RuntimeError(f"tokenizer id space is not dense; empty slots at {gaps}")
    return tokens, merges, added, vocab


def add_bpe_tokenizer(w, tokens, merges, tag: str) -> None:
    w.add_tokenizer_model("gpt2")
    w.add_token_list(tokens)
    w.add_token_merges(merges)
    log(tag, f"tokenizer: {len(tokens)} vocab, {len(merges)} merges")


# ---------------------------------------------------------------- base GGUF
def convert_base(model_dir: Path, out_path: Path, force: bool) -> dict:
    import gguf

    tag = "BASE"
    if out_path.exists() and not force:
        die(f"{out_path} exists (pass --force)")
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    llm_cfg = cfg["llm_config"]
    sf_path = model_dir / "model.safetensors"

    log(tag, f"writing {out_path.name}")
    t0 = time.time()
    tokens, merges, added, vocab = load_tokenizer_parts(model_dir)
    vocab_size = int(llm_cfg["vocab_size"])
    if len(tokens) != vocab_size:
        die(f"tokenizer token list ({len(tokens)}) != config vocab_size ({vocab_size})")

    stage = out_path.with_suffix(out_path.suffix + ".partial")
    w = gguf.GGUFWriter(str(stage), BASE_ARCH, use_temp_file=False)
    w.add_name("OmniVoice")

    # standard LLM metadata (arch-prefixed by the gguf writer: omnivoice-lm.*)
    w.add_block_count(llm_cfg["num_hidden_layers"])
    w.add_embedding_length(llm_cfg["hidden_size"])
    w.add_feed_forward_length(llm_cfg["intermediate_size"])
    w.add_head_count(llm_cfg["num_attention_heads"])
    w.add_head_count_kv(llm_cfg["num_key_value_heads"])
    w.add_key_length(llm_cfg["head_dim"])
    w.add_value_length(llm_cfg["head_dim"])
    w.add_vocab_size(vocab_size)
    w.add_context_length(llm_cfg["max_position_embeddings"])
    w.add_layer_norm_rms_eps(llm_cfg["rms_norm_eps"])
    w.add_rope_freq_base(float(llm_cfg["rope_parameters"]["rope_theta"]))
    w.add_bool("omnivoice.tie_word_embeddings", bool(llm_cfg.get("tie_word_embeddings", False)))

    # audio IO (LLM-side custom)
    w.add_uint32("omnivoice.num_audio_codebook", cfg["num_audio_codebook"])
    w.add_uint32("omnivoice.audio_vocab_size", cfg["audio_vocab_size"])
    w.add_uint32("omnivoice.audio_mask_id", cfg["audio_mask_id"])
    w.add_array("omnivoice.audio_codebook_weights", [int(x) for x in cfg["audio_codebook_weights"]])

    # special token IDs from the PRUNED tokenizer.json (remapped ids). All seven are required:
    # the C++ prompt builder looks them up by content and a missing one silently degrades the
    # prompt, so a gap here is a converter bug, not a skip.
    special_map = {a["content"]: a["id"] for a in added}
    missing_specials = [t for t in SPECIAL_TAGS if t not in special_map]
    if missing_specials:
        die(f"tokenizer.json is missing required special tokens: {missing_specials}")
    for tag_name in SPECIAL_TAGS:
        key = "omnivoice.special." + tag_name.strip("<|>").replace("|", "_")
        w.add_uint32(key, special_map[tag_name])

    add_bpe_tokenizer(w, tokens, merges, tag)

    # tensors: source dtype passthrough; skip codebook_layer_offsets (upstream does too)
    meta, hdr_size = read_sf_header(sf_path)
    sf_meta = sf_metadata(sf_path)
    n_tensors = n_bytes = n_skip = 0
    dtypes = {}
    for name in sorted(meta.keys()):
        if name in SKIP_BASE_TENSORS:
            n_skip += 1
            continue
        info = meta[name]
        dt = info["dtype"]
        dtypes[dt] = dtypes.get(dt, 0) + 1
        if dt != "F16":
            die(f"{name}: expected F16 source dtype (models_compact_pruned is fp16), got {dt}")
        if name == EMBED_KEY:
            rows = info["shape"][0]
            if rows != vocab_size:
                die(f"{EMBED_KEY} rows {rows} != vocab_size {vocab_size}")
        n_bytes += add_tensor_passthrough(w, name, sf_path, hdr_size, info)
        n_tensors += 1

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    rename_with_retry(stage, out_path)

    size = out_path.stat().st_size
    sha = sha256_file(out_path)
    log(tag, f"total: {n_tensors} tensors, {n_bytes / 2**20:.1f} MB data "
             f"({n_skip} skipped), dtypes {dtypes}")
    log(tag, f"wrote {size:,} B ({size / 2**20:.1f} MiB) sha256 {sha} [{time.time() - t0:.1f}s]")
    return {"path": str(out_path), "bytes": size, "sha256": sha, "tensors": n_tensors,
            "n_skip": n_skip, "dtypes": dtypes, "vocab_size": vocab_size,
            "n_merges": len(merges), "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- tokenizer (decode-only) GGUF
def convert_tokenizer(model_dir: Path, out_path: Path, force: bool) -> dict:
    import gguf

    tag = "TOK"
    if out_path.exists() and not force:
        die(f"{out_path} exists (pass --force)")
    audio_dir = model_dir / "audio_tokenizer"
    cfg = json.loads((audio_dir / "config.json").read_text(encoding="utf-8"))
    sf_path = audio_dir / "model.safetensors"

    log(tag, f"writing {out_path.name}")
    t0 = time.time()
    stage = out_path.with_suffix(out_path.suffix + ".partial")
    w = gguf.GGUFWriter(str(stage), TOK_ARCH, use_temp_file=False)
    w.add_name("OmniVoice-tokenizer")

    # global audio config
    for key in ("sample_rate", "semantic_sample_rate", "downsample_factor",
                "codebook_size", "codebook_dim"):
        if key in cfg:
            w.add_uint32(f"omnivoice.{key}", cfg[key])
        else:
            log(tag, f"warning: config key {key} absent — metadata skipped")

    # acoustic (DAC) config
    ac = cfg.get("acoustic_model_config", {})
    for key in ("encoder_hidden_size", "decoder_hidden_size", "hidden_size",
                "n_codebooks", "hop_length"):
        if key in ac:
            w.add_uint32(f"omnivoice.acoustic.{key}", ac[key])
    for key in ("upsampling_ratios", "downsampling_ratios"):
        if key in ac:
            w.add_array(f"omnivoice.acoustic.{key}", [int(x) for x in ac[key]])

    # semantic (HuBERT) config — present in our config even though the weights are not;
    # written so the C++ codec has the same keys upstream produces ("where available")
    sm = cfg.get("semantic_model_config", {})
    for key in ("hidden_size", "intermediate_size", "num_attention_heads",
                "num_hidden_layers", "num_feat_extract_layers"):
        if key in sm:
            w.add_uint32(f"omnivoice.semantic.{key}", sm[key])
    for key in ("conv_dim", "conv_kernel", "conv_stride"):
        if key in sm:
            w.add_array(f"omnivoice.semantic.{key}", [int(x) for x in sm[key]])
    for key in ("num_conv_pos_embeddings", "num_conv_pos_embedding_groups"):
        if key in sm:
            w.add_uint32(f"omnivoice.semantic.{key}", sm[key])
    if "layer_norm_eps" in sm:
        w.add_float32("omnivoice.semantic.layer_norm_eps", float(sm["layer_norm_eps"]))

    # decode-only contract flag (agreed with the omnivoice.cpp fork owner)
    w.add_bool("omnivoice.tokenizer.decode_only", True)

    # tensors
    meta, hdr_size = read_sf_header(sf_path)
    forbidden = [k for k in meta if k.startswith(TOK_FORBIDDEN_PREFIXES)]
    if forbidden:
        die(f"{sf_path}: encode-side/training keys present in a decode-only dir: "
            f"{forbidden[:5]} — this converter is for models_compact_pruned/audio_tokenizer")
    if any("parametrizations.weight.original" in k for k in meta):
        die("parametrizations keys present — pos_conv folding would be required; "
            "not expected in a decode-only dir")
    n_tensors = n_bytes = n_skip = 0
    dtypes = {}
    for name in sorted(meta.keys()):
        if name.endswith(TOK_SKIP_SUFFIXES):
            n_skip += 1  # RVQ EMA training buffers; upstream skips them too
            continue
        info = meta[name]
        dt = info["dtype"]
        dtypes[dt] = dtypes.get(dt, 0) + 1
        if dt != "F32":
            die(f"{name}: expected F32 source dtype (decode path stays fp32), got {dt}")
        n_bytes += add_tensor_passthrough(w, name, sf_path, hdr_size, info)
        n_tensors += 1

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    rename_with_retry(stage, out_path)

    size = out_path.stat().st_size
    sha = sha256_file(out_path)
    log(tag, f"total: {n_tensors} tensors, {n_bytes / 2**20:.1f} MB data "
             f"({n_skip} skipped: RVQ EMA), dtypes {dtypes}")
    log(tag, f"wrote {size:,} B ({size / 2**20:.1f} MiB) sha256 {sha} [{time.time() - t0:.1f}s]")
    return {"path": str(out_path), "bytes": size, "sha256": sha, "tensors": n_tensors,
            "n_skip": n_skip, "dtypes": dtypes, "decode_only": True,
            "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- inspection
def inspect(out_dir: Path) -> dict:
    """Re-read written GGUFs with the gguf reader and echo the contract-relevant state."""
    import gguf

    summary = {}
    names = [p.name for p in sorted(out_dir.glob("*.gguf"))]
    if not names:
        log("INSPECT", f"no .gguf files in {out_dir}")
        return summary
    for name in names:
        p = out_dir / name
        if not p.is_file():
            log("INSPECT", f"{name}: MISSING")
            summary[name] = None
            continue
        r = gguf.GGUFReader(str(p))
        f = r.fields

        def fget(key):
            return f[key].contents() if key in f else "<absent>"

        print(f"\n=== {name} ({p.stat().st_size:,} B) ===")
        print(f"  general.architecture = {fget('general.architecture')}")
        print(f"  general.name         = {fget('general.name')}")
        print(f"  general.file_type    = {fget('general.file_type')}")
        for k in sorted(f):
            if k.startswith("omnivoice") or k in ("general.quantization_version",):
                v = f[k].contents()
                if isinstance(v, list) and len(v) > 12:
                    v = f"<{len(v)} elems>"
                print(f"  {k} = {v}")
        n_t = len(r.tensors)
        total_params = 0
        dt_counts = {}
        for t in r.tensors:
            n = 1
            for d in t.shape:
                n *= int(d)
            total_params += n
            dt_counts[str(t.data.dtype)] = dt_counts.get(str(t.data.dtype), 0) + 1
        print(f"  tensors: {n_t}, params: {total_params:,}, dtypes: {dt_counts}")
        info = {"bytes": p.stat().st_size, "tensors": n_t, "params": total_params,
                "dtypes": dt_counts}
        if "tokenizer.ggml.tokens" in f:
            toks = f["tokenizer.ggml.tokens"].contents()
            merges = f["tokenizer.ggml.merges"].contents() if "tokenizer.ggml.merges" in f else []
            print(f"  tokenizer.ggml: model={fget('tokenizer.ggml.model')!r}, "
                  f"{len(toks)} tokens, {len(merges)} merges")
            info["n_tokens"] = len(toks)
            info["n_merges"] = len(merges)
            vs_key = f"{BASE_ARCH}.vocab_size"
            if vs_key in f:
                vs = f[vs_key].contents()
                dense = len(toks) == vs
                print(f"  {vs_key} = {vs}; token list dense match: {dense}")
                info["vocab_size"] = vs
                info["dense"] = dense
                if not dense:
                    log("INSPECT", f"WARNING: {name} token list length != vocab_size")
        r = None  # drop the reader (Windows keeps an mmap lock on the file)
        summary[name] = info
    return summary


# ---------------------------------------------------------------- quantize handoff
def maybe_quantize(out_dir: Path, force: bool = False) -> None:
    """Run Morney's quantize tool for the BASE variants if it exists; else print commands.

    The audio tokenizer is deliberately NOT in the plan: quantize.exe does not block-quantize
    the omnivoice-tokenizer arch (a "Q8_0"/"Q4_K_M" request both yield the same unvalidated
    F32->F16 cast of the decoder convs — see the module docstring), and the validated decode
    path is the F32 tokenizer. With --force, existing quantized base outputs are removed
    first so a re-run can never leave stale artifacts behind.
    """
    builds = [
        ROOT / "vendor" / "omnivoice.cpp" / "build" / "quantize.exe",
        ROOT / "vendor" / "omnivoice.cpp" / "build" / "quantize",
        ROOT / "vendor" / "omnivoice.cpp" / "build" / "Release" / "quantize.exe",
        ROOT / "vendor" / "omnivoice.cpp" / "build" / "cuda" / "quantize.exe",
    ]
    binary = next((b for b in builds if b.is_file()), None)
    plan = [
        (BASE_NAME, "omnivoice-mita-base-Q8_0.gguf", "Q8_0"),
        (BASE_NAME, "omnivoice-mita-base-Q4_K_M.gguf", "Q4_K_M"),
    ]
    if binary is None:
        print("\n[QUANT] quantize binary not found (vendor/omnivoice.cpp not built yet).")
        print("[QUANT] Hiyuki: once Morney's build exists, run (from the repo root):")
        for src_name, dst_name, qtype in plan:
            print(f"          vendor\\omnivoice.cpp\\build\\quantize.exe "
                  f"models_gguf\\{src_name} models_gguf\\{dst_name} {qtype}")
        print("[QUANT] then re-run this script with --inspect-only to echo sizes/sha256.")
        return
    import subprocess

    print(f"\n[QUANT] using {binary} (base variants only; tokenizer ships F32)")
    for src_name, dst_name, qtype in plan:
        src_p, dst_p = out_dir / src_name, out_dir / dst_name
        if not src_p.is_file():
            log("QUANT", f"skip {dst_name}: {src_name} missing")
            continue
        if dst_p.exists():
            if not force:
                log("QUANT", f"skip {dst_name}: exists (delete or pass --force to redo)")
                continue
            dst_p.unlink()  # --force: never leave a stale quantized output behind
            log("QUANT", f"{dst_name}: removed stale output (--force)")
        t0 = time.time()
        log("QUANT", f"{src_name} -> {dst_name} ({qtype})")
        subprocess.run([str(binary), str(src_p), str(dst_p), qtype], check=True)
        log("QUANT", f"{dst_name}: {dst_p.stat().st_size:,} B, "
                     f"sha256 {sha256_file(dst_p)} [{time.time() - t0:.1f}s]")


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default="models_compact_pruned",
                    help="pruned HF dir from scripts/prune_text_vocab.py (default: %(default)s)")
    ap.add_argument("--out-dir", default="models_gguf", help="output dir (default: %(default)s)")
    ap.add_argument("--force", action="store_true", help="overwrite existing outputs")
    ap.add_argument("--inspect-only", action="store_true",
                    help="only inspect existing GGUFs in --out-dir; write nothing")
    args = ap.parse_args()

    model_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    if args.inspect_only:
        if not out_dir.is_dir():
            die(f"{out_dir} does not exist")
        inspect(out_dir)
        return

    try:
        import gguf  # noqa: F401
        import numpy  # noqa: F401
    except ImportError as e:
        die(f"needs the isolated tool env (gguf+numpy): {e}\n"
            "  uv venv tmp/gguf_tool_venv\n"
            "  uv pip install --python tmp/gguf_tool_venv/Scripts/python.exe gguf numpy\n"
            "  tmp/gguf_tool_venv/Scripts/python.exe scripts/gguf/convert_mita_gguf.py ...")
    log("GGUF", f"gguf {importlib.metadata.version('gguf')}, python {sys.version.split()[0]}")

    for rel in ("config.json", "tokenizer.json", "model.safetensors",
                "audio_tokenizer/config.json", "audio_tokenizer/model.safetensors"):
        if not (model_dir / rel).is_file():
            die(f"{model_dir / rel} missing — is --model-dir a pruned HF dir?")

    out_dir.mkdir(parents=True, exist_ok=True)
    base = convert_base(model_dir, out_dir / BASE_NAME, args.force)
    tok = convert_tokenizer(model_dir, out_dir / TOK_NAME, args.force)

    print("\nconvert summary:")
    for r in (base, tok):
        print(f"  {Path(r['path']).name}: {r['bytes']:,} B  sha256 {r['sha256']}  "
              f"tensors {r['tensors']}  [{r['seconds']}s]")
    inspect(out_dir)
    # always report quantize status: run Morney's tool for the base variants if it exists,
    # else print the commands (the tokenizer is intentionally never quantized here)
    maybe_quantize(out_dir, force=args.force)


if __name__ == "__main__":
    main()