r"""Prune the text vocabulary of a compact Mita dir: keep Cyrillic + Latin + ASCII + punctuation.

Usage (vendor venv — needs torch + safetensors + tokenizers):
    vendor\OmniVoice\.venv\Scripts\python.exe scripts\prune_text_vocab.py
    vendor\OmniVoice\.venv\Scripts\python.exe scripts\prune_text_vocab.py --src models_compact --dst models_compact_pruned
    vendor\OmniVoice\.venv\Scripts\python.exe scripts\prune_text_vocab.py --force      # rebuild over an existing dst
    vendor\OmniVoice\.venv\Scripts\python.exe scripts\prune_text_vocab.py --verify     # re-check dst vs src, write nothing

Implements the owner's vocabulary choice (supersedes the 12k Russian-only probe of ADR-0002):
keep **Cyrillic + Latin scripts (English stays fully usable) + all ASCII + punctuation/symbols +
all 33 added tokens**. The rule over ``tokenizer.json``:

* keep every single-byte token (the 256 byte-fallback pieces; in this file they are old ids
  0..255 — asserted);
* keep every token whose raw bytes do NOT decode as UTF-8 (partial byte fragments — needed so
  out-of-alphabet text still degrades to the byte alphabet instead of failing);
* keep every token whose decoded text consists only of characters in ``ALLOWED_RANGES``;
* keep every token used by the corpus/eval/prompt/tag gate strings;
* close under BPE merges: if a merge result is kept, both operands are kept (fixed point);
* a merge is written to the new tokenizer iff its result is kept (operands are then kept by the
  closure); merge order and content are preserved exactly.

Why this is lossless for in-alphabet text (ADR-0001 §3B argument, restated): every token the
source tokenizer emits for a string is a contiguous span of the string's byte representation.
A span either decodes to whole characters (all allowed → kept by rule 3; containing a disallowed
char → only possible for out-of-alphabet input) or is a partial fragment (kept by rule 2). Every
merge the source applies to such a string therefore has a kept result, so the kept merge list
contains it, in the same order → identical tokenization. The identity gate below checks this
empirically on every corpus/eval/prompt string plus ru/en/mixed probes; a mismatch aborts the
build (nothing is committed).

The audio id space is a separate space and is never touched: ``audio_vocab_size`` /
``audio_mask_id`` / ``audio_embeddings`` / ``audio_heads`` / ``codebook_layer_offsets`` come out
of the build bit-identical (asserted).

New ids are dense: kept base tokens sorted by OLD id ascending → 0..K-1; the 33 added tokens are
appended at the end in their original order → K..K+32. ``model.safetensors`` rows follow the same
permutation (``new[j] = old[old_id_of_new[j]]``, pure row copy, no arithmetic — fp16 bits are
preserved exactly). ``config.json`` vocab_size and every non-null pad/eos/bos id at both levels
are remapped; ``tokenizer_config.json`` / ``chat_template.jinja`` carry no numeric ids (asserted)
and are copied byte-for-byte; ``audio_tokenizer/`` is copied whole (plain copy — NEVER hardlink
from the source, see MEMORY.md hardlink incident).

The build is written into ``<dst>.partial`` and renamed onto ``--dst`` only after verification
passes. ``--src`` is only ever read: a pre/post size+mtime manifest proves it. ``--verify``
re-checks an existing ``--dst`` against ``--src`` and writes nothing.

Gates run by this script (recorded in ``prune_meta.json``):
  1. tokenization identity — every gate string re-encoded by both tokenizers: pruned ids must
     equal perm[old ids] and token strings must be equal (0 mismatches required);
  2. embedding rows bitwise — dst ``llm.embed_tokens.weight`` == src rows gathered by the
     permutation (torch.equal), and every other tensor bit-identical;
  3. structural — file sets, copied-file sha256, config diff limited to the intended fields,
     audio id space unchanged, src untouched.

The strongest gate — 20/20 frozen eval phrases rendering byte-identical wav sha256 from the
pruned dir — is a GPU step and lives outside this script (it needs the vendor runtime):
    vendor\OmniVoice\.venv\Scripts\python.exe scripts\mita_voice\generate.py ^
        --phrases eval\phrases.jsonl --out-dir tmp\gate_audio_pruned --instruct mita ^
        --model models_compact_pruned --num-step 64
and compare ``generation_meta.json`` per-phrase ``wav_sha256`` against the same render from
``models_compact`` (docs/adr/0002-single-voice-gguf-compression.md §Phase 2).
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]

PARTIAL_SUFFIX = ".partial"
OLD_SUFFIX = ".old"
LLM_WEIGHTS = "model.safetensors"
AUDIO_DIR = "audio_tokenizer"
PRUNE_META = "prune_meta.json"
EMBED_KEY = "llm.embed_tokens.weight"

# ---------------------------------------------------------------- allowed character classes
# Owner's choice (supersedes ADR-0002's Russian-only probe): Cyrillic + Latin (English fully
# usable) + all ASCII + punctuation/typographic symbols. Ranges are inclusive codepoints.
# C1 controls (0x80-0x9F) are deliberately NOT an allowed class: they occur only as single-byte
# fallback tokens (always kept) and no real ru/en text contains them.
ALLOWED_RANGES = [
    (0x0000, 0x007F, "ASCII (all 128, including control — part of the byte alphabet)"),
    (0x00A0, 0x00FF, "Latin-1 Supplement (letters, guillemets, times/division, degree, plus-minus)"),
    (0x0100, 0x02AF, "Latin Extended-A + Latin Extended-B + IPA Extensions"),
    (0x0400, 0x052F, "Cyrillic + Cyrillic Supplement (U+0400-052F per owner spec)"),
    (0x1E00, 0x1EFF, "Latin Extended Additional"),
    (0x2000, 0x206F, "General Punctuation (quotes, dashes, ellipsis, spaces, zero-width marks)"),
    (0x20A0, 0x20CF, "Currency Symbols (rubel, euro, pound, yen, ...)"),
    (0x2100, 0x214F, "Letterlike Symbols (numero-sign, trade-mark, script-l, ...)"),
    (0x2212, 0x2212, "MINUS SIGN (the one math symbol typed in real text)"),
    (0x2C60, 0x2C7F, "Latin Extended-C"),
]

# ---------------------------------------------------------------- byte-level BPE byte map (GPT-2/Qwen)
def _build_byte_map():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

U2B = _build_byte_map()
assert len(U2B) == 256


def token_raw(token: str) -> bytes:
    return bytes(U2B[ch] for ch in token)


def char_allowed(ch: str) -> bool:
    o = ord(ch)
    return any(lo <= o <= hi for lo, hi, _ in ALLOWED_RANGES)


# ---------------------------------------------------------------- gate strings
# Corpus/eval files: (relative path, text fields). The first group is required (frozen core of
# the gate); the second strengthens it and is warned about when missing.
GATE_FILES_REQUIRED = [
    ("eval/phrases.jsonl", ("text", "text_ref")),
    ("data/manifest_mita.jsonl", ("text", "text_final")),
]
GATE_FILES_OPTIONAL = [
    ("data/finetune/manifest_train.jsonl", ("text",)),
    ("data/finetune/manifest_dev.jsonl", ("text",)),
    ("data/manifest.jsonl", ("text",)),
]

INSTRUCT_TAGS = ["mita", "mita_kind", "mita_cap", "mita_shorthairs", "mita_dream",
                 "female, young adult", "None"]
LANG_TAGS = ["ru", "en", "None"]
NONVERBAL_TAGS = ["laughter", "sigh", "confirmation-en", "question-en", "question-ah",
                  "question-oh", "question-ei", "question-yi", "surprise-ah", "surprise-oh",
                  "surprise-wa", "surprise-yo", "dissatisfaction-hnn"]

# Hand-written ru/en/mixed probes (the ADR-0001 risk register demands a ё-only smoke string).
PROBE_STRINGS = [
    "",
    " \n\t ",
    "ё", "Ё", "ё Ё ёё Ёё ё- ёжик ЫыЪъЬьЭэЮюЯя",
    "Привет, Мита! Это проверка русского текста — с «кавычками», тире и числами 12345.",
    "Hello world, this is a test of the English language — with quotes, dashes and numbers 67890.",
    "Mix English Русский 123 — №34, ₽, € , «ё», café, naïve, Ünicode, straße, ⅷ",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz 0123456789 .,;:!?-—_()[]{}",
    "ÀÂÇÈÉÊËÌÍÎÏ ÐÑÒÓÔÕÖ ØÙÚÛÜÝÞ ß àâçèéêëìíîï ðñòóôõö øùúûüýþÿ",
    "ĀāĂăĄąĆćĈĉĊċČčĎďĐđĒēĔĕĖėĘęĚěĜĝĞğĠġĢģĤĥĦħĨĩĪīĬĭĮįİıĲĳĴĵĶķĸĹĺĻļĽľĿŀŁłŃńŅņŇňŉŊŋ",
    "ŌōŎŏŐőŒœŔŕŖŗŘřŚśŜŝŞşŠšŢţŤťŦŧŨũŪūŬŭŮůŰűŲųŴŵŶŷŸŹźŻżŽž",
    "— – … « » „ “ ” ‘ ’ ‹ › № ₽ € − ± × ÷ ° § ¶ • † ‡",
    "The quick brown fox jumps over the lazy dog. Съешь же этих ещё вкусных финики, иль нет?",
    "1-2 3-4 50% 20 000 ₽1 000 €5 —(5–7)… «да»",
    "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>assistant\n",
]


def collect_gate_strings(root: Path):
    """Ordered, deduplicated gate strings + a record of which sources contributed."""
    strings, seen = [], set()
    sources: dict[str, int] = {}

    def add(s: str, origin: str):
        if s not in seen:
            seen.add(s)
            strings.append(s)
        sources[origin] = sources.get(origin, 0) + 1

    missing = []
    for rel, fields, required in ([(f, fl, True) for f, fl in GATE_FILES_REQUIRED]
                                  + [(f, fl, False) for f, fl in GATE_FILES_OPTIONAL]):
        p = root / rel
        if not p.is_file():
            missing.append(rel)
            if required:
                raise SystemExit(f"ABORT: required gate corpus file missing: {p}")
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                for k in fields:
                    v = row.get(k)
                    if isinstance(v, str):
                        add(v, rel)

    # prompt templates exactly as the runtime builds them (omnivoice.py
    # _prepare_inference_inputs, data/processor.py): style block + text block, plus their naive
    # concatenation. Eval phrase texts double as prompt payloads.
    phrase_texts = []
    with open(root / "eval/phrases.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                phrase_texts.append(json.loads(line)["text"])
    for tag in INSTRUCT_TAGS:
        add(f"<|lang_start|>ru<|lang_end|><|instruct_start|>{tag}<|instruct_end|>", "prompt:instruct")
    for lang in LANG_TAGS:
        add(f"<|lang_start|>{lang}<|lang_end|>", "prompt:lang")
    add("<|denoise|><|lang_start|>ru<|lang_end|><|instruct_start|>mita<|instruct_end|>",
        "prompt:denoise")
    add("<|text_start|><|text_end|>", "prompt:text-wrap-empty")
    for t in phrase_texts:
        add(f"<|text_start|>{t}<|text_end|>", "prompt:text-wrap")
        add("<|lang_start|>ru<|lang_end|><|instruct_start|>mita<|instruct_end|>"
            f"<|text_start|>{t}<|text_end|>", "prompt:full-concat")
    for tag in NONVERBAL_TAGS:
        add(f"[{tag}]", "prompt:nonverbal")
    add(" ".join(f"[{t}]" for t in NONVERBAL_TAGS), "prompt:nonverbal-all")
    for s in PROBE_STRINGS:
        add(s, "probe")
    return strings, sources, missing


# ---------------------------------------------------------------- keep-set construction
def merge_parts(m):
    if isinstance(m, list):
        assert len(m) == 2, f"malformed merge {m!r}"
        return m[0], m[1]
    a, b = m.split(" ", 1)
    return a, b


def build_keep_set(vocab, merges, gate_strings, tok_src):
    """Return (keep:set[str], seeds:dict[str,int], kept_merges:list)."""
    inv = {v: k for k, v in vocab.items()}
    keep = set()
    seeds = {"single_byte": 0, "partial_bytes": 0, "allowed_decodable": 0,
             "used_by_gate_strings": 0, "merge_closure": 0}

    for t in vocab:
        rb = token_raw(t)
        if len(rb) == 1:
            keep.add(t)
            seeds["single_byte"] += 1
            continue
        try:
            s = rb.decode("utf-8")
        except UnicodeDecodeError:
            keep.add(t)
            seeds["partial_bytes"] += 1
            continue
        if all(char_allowed(c) for c in s):
            keep.add(t)
            seeds["allowed_decodable"] += 1

    # tokens used by corpus/eval/prompt/tag strings (belt-and-braces: the class rules already
    # cover every in-alphabet string; this seeds anything surprising, and is recorded either way)
    before = len(keep)
    for s in gate_strings:
        for i in tok_src.encode(s, add_special_tokens=False).ids:
            t = inv.get(i)
            if t is not None:
                keep.add(t)
    seeds["used_by_gate_strings"] = len(keep) - before

    # merge closure: a kept result drags in both operands (fixed point)
    changed = True
    while changed:
        changed = False
        for m in merges:
            a, b = merge_parts(m)
            if (a + b) in keep:
                if a not in keep:
                    keep.add(a)
                    changed = True
                if b not in keep:
                    keep.add(b)
                    changed = True
    seeds["merge_closure"] = len(keep) - before - seeds["used_by_gate_strings"]

    kept_merges = []
    for m in merges:
        a, b = merge_parts(m)
        if (a + b) in keep:
            # closure invariant: operands of a kept result are kept
            assert a in keep and b in keep, f"closure bug: merge {m!r} result kept, operand missing"
            kept_merges.append(m)
    return keep, seeds, kept_merges


# ---------------------------------------------------------------- io helpers
def die(msg: str) -> None:
    print(f"ABORT: {msg}", file=sys.stderr)
    sys.exit(1)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(d: Path) -> dict:
    return {p.relative_to(d).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in d.rglob("*") if p.is_file()}


def dir_bytes(d: Path) -> int:
    return sum(p.stat().st_size for p in d.rglob("*") if p.is_file())


def free_bytes(p: Path) -> int:
    q = p
    while not q.exists() and q.parent != q:
        q = q.parent
    return shutil.disk_usage(str(q)).free


def overlaps(a: Path, b: Path) -> bool:
    return a == b or b in a.parents or a in b.parents


def rel_files(d: Path) -> set:
    return {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()}


# ---------------------------------------------------------------- build pieces
def write_tokenizer_json(src_tj_path: Path, dst_tj_path: Path, vocab, merges, added,
                         keep, kept_merges, kept_sorted, old2new) -> None:
    """Rewrite tokenizer.json: renumbered vocab, filtered merges, remapped added ids.

    Every other section (normalizer/pre_tokenizer/post_processor/decoder, model settings) is
    carried over untouched. Insertion order of the new vocab dict is ascending new id.
    """
    tj = json.loads(src_tj_path.read_text(encoding="utf-8"))
    new_vocab = {t: old2new[vocab[t]] for t in sorted(keep, key=lambda t: vocab[t])}
    out = dict(tj)  # preserve section order
    new_added = []
    for a in added:
        na = dict(a)
        na["id"] = old2new[a["id"]]
        new_added.append(na)
    out["added_tokens"] = new_added
    model = dict(tj["model"])
    model["vocab"] = new_vocab
    model["merges"] = kept_merges
    out["model"] = model
    dst_tj_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8", newline="\n")


def copy_audio_dir(src: Path, dst: Path) -> dict:
    """Plain copytree of audio_tokenizer/ (NEVER hardlink — MEMORY.md incident). Returns shas."""
    s, d = src / AUDIO_DIR, dst / AUDIO_DIR
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(s, d, copy_function=shutil.copyfile)
    out = {}
    for p in sorted(d.rglob("*")):
        if p.is_file():
            rel = p.relative_to(d).as_posix()
            out[rel] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    return out


# ---------------------------------------------------------------- preflight
def preflight(args):
    def check(name, ok, detail):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<46} {detail}")
        if not ok:
            die(f"{name}: {detail}")

    try:
        import safetensors  # noqa: F401
        import tokenizers  # noqa: F401
        import torch

        detail = (f"{sys.executable} (torch {torch.__version__}, tokenizers "
                  f"{tokenizers.__version__}, safetensors {safetensors.__version__})")
    except Exception as e:
        die(f"interpreter lacks torch/safetensors/tokenizers ({e}); "
            "run with vendor\\OmniVoice\\.venv\\Scripts\\python.exe")
    check("interpreter has torch+safetensors+tokenizers", True, detail)

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    check("src dir", src.is_dir(), str(src))
    check("src/dst do not overlap", not overlaps(src, dst), f"src={src} dst={dst}")
    for rel in (LLM_WEIGHTS, "config.json", "tokenizer.json", "tokenizer_config.json",
                "chat_template.jinja", f"{AUDIO_DIR}/model.safetensors",
                f"{AUDIO_DIR}/config.json", f"{AUDIO_DIR}/decode_only.json"):
        check(f"src file {rel}", (src / rel).is_file(), str(src / rel))

    partial = dst.with_name(dst.name + PARTIAL_SUFFIX)
    if args.verify:
        check("dst dir exists (--verify)", dst.is_dir(), str(dst))
    else:
        empty = not dst.exists() or not any(dst.iterdir())
        if empty:
            check("dst empty (or --force)", True, "does not exist or empty")
        elif args.force:
            check("dst empty (or --force)", True, "non-empty, allowed by --force")
        else:
            check("dst empty (or --force)", False,
                  f"non-empty ({sorted(p.name for p in dst.iterdir())[:5]}) — use --force")
        if partial.exists() and not args.force:
            check("partial dir absent", False, f"{partial} (stale partial build) — use --force")

    need = int(dir_bytes(src) * 1.05)
    got = free_bytes(dst)
    check("free disk >= src size + 5%", got >= need,
          f"free {got / 1e9:.2f} GB, need {need / 1e9:.2f} GB")
    return {"src": src, "dst": dst, "partial": partial, "src_manifest": manifest(src)}


# ---------------------------------------------------------------- build
def run_build(ctx, gate_strings) -> dict:
    src, dst = ctx["src"], ctx["partial"]
    t_start = time.time()
    timings = {}

    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)

    # ---- tokenizer ------------------------------------------------------------
    t0 = time.time()
    from tokenizers import Tokenizer

    src_tj = src / "tokenizer.json"
    tj = json.loads(src_tj.read_text(encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    merges = tj["model"]["merges"]
    added = tj["added_tokens"]
    added_contents = [a["content"] for a in added]
    assert len(set(added_contents)) == len(added_contents), "duplicate added-token contents"
    assert not (set(added_contents) & set(vocab)), "added-token content collides with base vocab"
    tok_src = Tokenizer.from_file(str(src_tj))

    keep, seeds, kept_merges = build_keep_set(vocab, merges, gate_strings, tok_src)

    # invariants
    single_ids = {vocab[t] for t in vocab if len(token_raw(t)) == 1}
    assert single_ids == set(range(256)), \
        f"single-byte tokens are not ids 0..255: {sorted(single_ids)[:5]}..."
    assert set(range(256)) <= {vocab[t] for t in keep}, "byte alphabet must survive"
    # added tokens live outside the base vocab (their content is not in `vocab`); they survive
    # structurally: every added id gets a new id at the tail (old2new below), never dropped.
    assert not (set(added_contents) & set(vocab)), "added-token content collides with base vocab"
    missing_results = sum(1 for m in merges
                          if (merge_parts(m)[0] + merge_parts(m)[1]) not in vocab)
    assert missing_results == 0, f"{missing_results} merge results missing from vocab"

    kept_sorted = sorted(vocab[t] for t in keep)  # ascending OLD id -> new id 0..K-1
    K = len(kept_sorted)
    old2new = {old: new for new, old in enumerate(kept_sorted)}
    for i, a in enumerate(added):  # added tokens appended at the end, original order
        old2new[a["id"]] = K + i

    write_tokenizer_json(src_tj, dst / "tokenizer.json", vocab, merges, added,
                         keep, kept_merges, kept_sorted, old2new)
    tok_dst = Tokenizer.from_file(str(dst / "tokenizer.json"))  # must parse
    timings["tokenizer"] = round(time.time() - t0, 1)
    print(f"  [tokenizer] kept {K} base + {len(added)} added = {K + len(added)} rows "
          f"(src {len(vocab) + len(added)}), merges {len(kept_merges)}/{len(merges)} "
          f"[{timings['tokenizer']}s]")
    print(f"  [tokenizer] seeds: {seeds}")

    # ---- gate 1: tokenization identity ---------------------------------------
    t0 = time.time()
    mismatches = []
    for s in gate_strings:
        ea = tok_src.encode(s, add_special_tokens=False)
        eb = tok_dst.encode(s, add_special_tokens=False)
        want = [old2new[i] for i in ea.ids]
        if want != eb.ids or ea.tokens != eb.tokens:
            mismatches.append({"text": s[:120], "src_ids": ea.ids[:12], "dst_ids": eb.ids[:12],
                               "want": want[:12]})
        elif tok_src.decode(ea.ids) != tok_dst.decode(eb.ids):
            mismatches.append({"text": s[:120], "decode_diff": True})
    if mismatches:
        raise SystemExit(f"ABORT: tokenization identity gate failed: "
                         f"{len(mismatches)}/{len(gate_strings)} mismatches, first: {mismatches[0]}")
    gate_tok = {"n_strings": len(gate_strings), "n_mismatches": 0,
                "decode_strings_equal": True, "seconds": round(time.time() - t0, 1)}
    print(f"  [gate1] tokenization identity: {gate_tok['n_strings']} strings, "
          f"0 mismatches [{gate_tok['seconds']}s]")

    # ---- weights: embedding row surgery + gate 2 (bitwise) --------------------
    t0 = time.time()
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    src_w, dst_w = src / LLM_WEIGHTS, dst / LLM_WEIGHTS
    old_ids_for_new = torch.tensor(kept_sorted + [a["id"] for a in added], dtype=torch.long)
    tensors, meta_out = {}, None
    with safe_open(str(src_w), framework="pt", device="cpu") as f:
        meta_out = f.metadata()
        emb_shape = None
        for k in sorted(f.keys()):
            t = f.get_tensor(k)
            if k == EMBED_KEY:
                emb_shape = tuple(t.shape)
                assert t.shape[0] == len(vocab) + len(added), \
                    f"embed rows {t.shape[0]} != vocab+added {len(vocab) + len(added)}"
                assert t.dtype == torch.float16, f"embed dtype {t.dtype} != float16"
                t = t.index_select(0, old_ids_for_new).contiguous()
            tensors[k] = t
    assert emb_shape is not None, f"{EMBED_KEY} not found in {src_w}"
    save_file(tensors, str(dst_w), metadata=meta_out or {"format": "pt"})
    tensors.clear()
    timings["weights"] = round(time.time() - t0, 1)
    print(f"  [weights] {LLM_WEIGHTS}: {EMBED_KEY} {list(emb_shape)} -> "
          f"[{K + len(added)}, {emb_shape[1]}] row-copy, other tensors untouched "
          f"[{timings['weights']}s]")

    t0 = time.time()
    with safe_open(str(src_w), framework="pt", device="cpu") as fs, \
            safe_open(str(dst_w), framework="pt", device="cpu") as fd:
        src_keys, dst_keys = sorted(fs.keys()), sorted(fd.keys())
        assert src_keys == dst_keys, "tensor key set changed"
        a, b = fs.get_tensor(EMBED_KEY), fd.get_tensor(EMBED_KEY)
        assert tuple(b.shape) == (K + len(added), a.shape[1]), f"bad dst embed shape {tuple(b.shape)}"
        rows_equal = bool(torch.equal(b, a.index_select(0, old_ids_for_new)))
        assert rows_equal, "embedding rows are NOT bitwise src[perm]"
        assert str(b.dtype) == "torch.float16", f"embed dtype changed: {b.dtype}"
        n_other = 0
        for k in src_keys:
            if k == EMBED_KEY:
                continue
            if not torch.equal(fs.get_tensor(k), fd.get_tensor(k)):
                die(f"tensor {k} changed during prune — aborting")
            n_other += 1
    gate_emb = {"key": EMBED_KEY, "src_shape": list(emb_shape),
                "dst_shape": [K + len(added), emb_shape[1]], "dtype": "float16",
                "rows_bitwise_equal": rows_equal, "other_tensors_bitwise_equal": n_other,
                "seconds": round(time.time() - t0, 1)}
    print(f"  [gate2] embedding rows bitwise == src[perm], {n_other} other tensors "
          f"bit-identical [{gate_emb['seconds']}s]")

    # ---- config.json -----------------------------------------------------------
    t0 = time.time()
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    new_cfg = json.loads(json.dumps(cfg))  # deep copy
    changes = []

    def remap(container, key, where):
        v = container.get(key)
        if isinstance(v, int):
            if v not in old2new:
                die(f"config {where}.{key}={v} is not a kept token id — refusing to guess")
            container[key] = old2new[v]
            changes.append({"where": f"{where}.{key}", "old": v, "new": old2new[v]})

    for where, container in (("top", new_cfg), ("llm_config", new_cfg["llm_config"])):
        for key in ("pad_token_id", "eos_token_id", "bos_token_id"):
            remap(container, key, where)
    new_cfg["llm_config"]["vocab_size"] = K + len(added)
    changes.append({"where": "llm_config.vocab_size",
                    "old": cfg["llm_config"]["vocab_size"], "new": K + len(added)})
    for key in ("audio_vocab_size", "audio_mask_id", "audio_codebook_weights",
                "num_audio_codebook"):
        assert new_cfg.get(key) == cfg.get(key), f"audio config key {key} changed"
    # the written config must equal the source with exactly the recorded changes applied
    chk = json.loads(json.dumps(cfg))
    for ch in changes:
        section, key = ch["where"].split(".", 1)
        tgt = chk["llm_config"] if section == "llm_config" else chk
        tgt[key] = ch["new"]
    assert chk == new_cfg, "config rewrite does not match the recorded change list"
    (dst / "config.json").write_text(json.dumps(new_cfg, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8", newline="\n")
    timings["config"] = round(time.time() - t0, 1)
    print("  [config] " + "; ".join(f"{c['where']} {c['old']}->{c['new']}" for c in changes)
          + "; audio id space untouched " + f"[{timings['config']}s]")

    # ---- copies ----------------------------------------------------------------
    t0 = time.time()
    # tokenizer_config.json / chat_template.jinja must carry no numeric vocab ids (assert, then
    # copy byte-for-byte). merge_meta.json / compact_meta.json are audit trails of the SOURCE
    # dir: copied unchanged; prune_meta.json says so.
    tc = json.loads((src / "tokenizer_config.json").read_text(encoding="utf-8"))
    id_keys = [k for k in tc if re.search(r"(pad|bos|eos|unk)_token_id", k)] \
        + [k for k in tc if k == "added_tokens_decoder"]
    assert not id_keys, \
        f"tokenizer_config.json carries token ids {id_keys} — remap needed, refusing to guess"
    ct_text = (src / "chat_template.jinja").read_text(encoding="utf-8")
    id_refs = re.findall(r"\b1[45]\d{4}\b", ct_text)
    assert not id_refs, f"chat_template.jinja references old vocab ids {id_refs[:5]}"
    copied = {}
    for rel in ("tokenizer_config.json", "chat_template.jinja", "merge_meta.json",
                "compact_meta.json"):
        shutil.copyfile(src / rel, dst / rel)
        copied[rel] = {"sha256": sha256_file(dst / rel), "bytes": (dst / rel).stat().st_size}
    audio_files = copy_audio_dir(src, dst)
    timings["copies"] = round(time.time() - t0, 1)
    print(f"  [copy] 4 top-level files byte-identical + {AUDIO_DIR}/ "
          f"({len(audio_files)} files) [{timings['copies']}s]")

    # ---- structural checks (prune_meta.json is written below; run_verify re-checks the
    # full set including the meta file after the build) ------------------------------------
    exp = rel_files(src)
    got = rel_files(dst)
    assert got == exp, f"file set mismatch: missing {sorted(exp - got)} extra {sorted(got - exp)}"
    assert manifest(src) == ctx["src_manifest"], "src changed during build — aborting"

    # ---- prune_meta.json --------------------------------------------------------
    meta = {
        "format_version": 1,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool": "scripts/prune_text_vocab.py",
        "purpose": ("text-vocab prune of a compact Mita dir: keep Cyrillic + Latin + ASCII + "
                    "punctuation + all added tokens; dense id remap; embed rows copied by "
                    "permutation (no arithmetic). Owner choice superseding ADR-0002's "
                    "Russian-only probe."),
        "source": {
            "dir": str(src),
            "files": {rel: {"sha256": sha256_file(src / rel), "bytes": (src / rel).stat().st_size}
                      for rel in sorted(rel_files(src))},
            "total_bytes": dir_bytes(src),
        },
        "allowed_character_ranges": [
            {"lo": f"U+{lo:04X}", "hi": f"U+{hi:04X}", "name": name}
            for lo, hi, name in ALLOWED_RANGES
        ],
        "policy": {
            "keep_single_byte_tokens": True,
            "keep_partial_byte_tokens": True,
            "keep_decodable_all_chars_allowed": True,
            "keep_tokens_used_by_gate_strings": True,
            "merge_closure_on_operands": True,
            "keep_merge_iff_result_kept": True,
            "new_id_scheme": ("kept base tokens sorted by old id ascending -> 0..K-1; "
                              "33 added tokens appended in original order -> K..K+32"),
        },
        "vocab": {
            "base_total": len(vocab),
            "base_kept": K,
            "base_dropped": len(vocab) - K,
            "added_total": len(added),
            "added_kept": len(added),
            "total_rows": len(vocab) + len(added),
            "total_rows_new": K + len(added),
            "merges_total": len(merges),
            "merges_kept": len(kept_merges),
            "merges_dropped": len(merges) - len(kept_merges),
            "seeds": seeds,
        },
        "kept_old_ids": kept_sorted,
        "dropped_old_ids": sorted(set(vocab.values()) - set(kept_sorted)),
        "added_tokens": [{"content": a["content"], "old_id": a["id"], "new_id": old2new[a["id"]]}
                         for a in added],
        "config_changes": changes,
        "audio_id_space": {
            "untouched": True,
            "audio_vocab_size": cfg.get("audio_vocab_size"),
            "audio_mask_id": cfg.get("audio_mask_id"),
            "num_audio_codebook": cfg.get("num_audio_codebook"),
        },
        "embeddings": gate_emb,
        "gates": {
            "tokenization_identity": gate_tok,
            "embedding_bitwise": {"passed": True},
            "file_set": {"passed": True, "n_files": len(got)},
            "copied_files": copied,
            "audio_tokenizer_files": audio_files,
            "src_untouched": True,
        },
        "copied_from_source_notes": {
            "merge_meta.json": "byte copy; describes the SOURCE models/ merge, not this dir",
            "compact_meta.json": "byte copy; describes how models_compact was built",
            "tokenizer_config.json": "byte copy; verified to carry no numeric token ids",
            "chat_template.jinja": "byte copy; verified to reference no old vocab ids "
                                   "(unused on the generate path)",
        },
        "timings_seconds": timings,
        "next_steps": [
            "GPU gate: render eval/phrases.jsonl from this dir and from the source with "
            "scripts/mita_voice/generate.py --num-step 64 --instruct mita and compare the 20 "
            "wav_sha256 values (expect 20/20 identical)",
            "GGUF: uv venv tmp/gguf_tool_venv + uv pip install gguf numpy, then "
            "scripts/gguf/convert_mita_gguf.py --model-dir models_compact_pruned "
            "--out-dir models_gguf",
        ],
    }
    timings["total"] = round(time.time() - t_start, 1)
    meta["timings_seconds"] = timings
    (dst / PRUNE_META).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8", newline="\n")
    print(f"  [meta] {PRUNE_META} written; build wall {timings['total']}s")
    return meta


# ---------------------------------------------------------------- verify
def run_verify(src: Path, dst: Path) -> None:
    """Re-check ``dst`` against ``src``. Writes nothing (--verify and post-build gate)."""
    from tokenizers import Tokenizer
    import torch
    from safetensors import safe_open

    def check(name, ok, detail):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<46} {detail}")
        if not ok:
            die(f"verify failed: {name}: {detail}")

    meta_path = dst / PRUNE_META
    check("prune_meta.json exists", meta_path.is_file(), str(meta_path))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # src identity vs recorded (proves the source has not drifted since the build)
    rec = meta["source"]["files"]
    bad = [rel for rel, r in rec.items()
           if not (src / rel).is_file() or sha256_file(src / rel) != r["sha256"]]
    check("src files == prune_meta.source (sha256)", not bad,
          f"{len(rec)} files" + (f"; CHANGED {bad[:5]}" if bad else ""))

    # file set
    exp = rel_files(src) | {PRUNE_META}
    got = rel_files(dst)
    check("file set == src set + prune_meta", got == exp,
          f"{len(got)} files" + (f"; sym-diff {sorted(got ^ exp)[:5]}" if got != exp else ""))

    # gate 1: tokenization identity, freshly loaded tokenizers
    gate_strings, _, _ = collect_gate_strings(ROOT)
    src_tj = json.loads((src / "tokenizer.json").read_text(encoding="utf-8"))
    dst_tj = json.loads((dst / "tokenizer.json").read_text(encoding="utf-8"))
    tok_s = Tokenizer.from_file(str(src / "tokenizer.json"))
    tok_d = Tokenizer.from_file(str(dst / "tokenizer.json"))
    kept_sorted = meta["kept_old_ids"]
    added_s = src_tj["added_tokens"]
    old2new = {old: new for new, old in enumerate(kept_sorted)}
    for i, a in enumerate(added_s):
        old2new[a["id"]] = len(kept_sorted) + i
    mism = 0
    first = None
    for s in gate_strings:
        ea = tok_s.encode(s, add_special_tokens=False)
        eb = tok_d.encode(s, add_special_tokens=False)
        if [old2new[i] for i in ea.ids] != eb.ids or ea.tokens != eb.tokens:
            mism += 1
            if first is None:
                first = s[:80]
    check("gate1 tokenization identity (fresh reload)", mism == 0,
          f"{len(gate_strings)} strings, {mism} mismatches" + (f"; first: {first!r}" if first else ""))

    # dst tokenizer internal consistency: dense ids, added tokens at the end
    dv = dst_tj["model"]["vocab"]
    check("dst vocab dense 0..N-1", sorted(dv.values()) == list(range(len(dv))),
          f"{len(dv)} base tokens")
    check("dst added ids == tail", sorted(a["id"] for a in dst_tj["added_tokens"])
          == list(range(len(dv), len(dv) + len(added_s))),
          f"{len(added_s)} added at {len(dv)}..{len(dv) + len(added_s) - 1}")

    # gate 2: embedding rows + other tensors
    with safe_open(str(src / LLM_WEIGHTS), framework="pt", device="cpu") as fs, \
            safe_open(str(dst / LLM_WEIGHTS), framework="pt", device="cpu") as fd:
        idx = torch.tensor(kept_sorted + [a["id"] for a in added_s], dtype=torch.long)
        a, b = fs.get_tensor(EMBED_KEY), fd.get_tensor(EMBED_KEY)
        rows_ok = bool(torch.equal(b, a.index_select(0, idx)))
        shape_ok = tuple(b.shape) == (len(kept_sorted) + len(added_s), a.shape[1])
        others_ok = all(torch.equal(fs.get_tensor(k), fd.get_tensor(k))
                        for k in fs.keys() if k != EMBED_KEY)
    check("gate2 embed rows == src[perm] bitwise", rows_ok and shape_ok,
          f"{tuple(b.shape)} vs src {tuple(a.shape)}")
    check("gate2 other tensors bit-identical", others_ok, "all non-embed keys")

    # config
    sc = json.loads((src / "config.json").read_text(encoding="utf-8"))
    dc = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    check("config vocab_size == embed rows", dc["llm_config"]["vocab_size"] == b.shape[0],
          f"{dc['llm_config']['vocab_size']} == {b.shape[0]}")
    check("audio id space unchanged",
          all(sc.get(k) == dc.get(k) for k in ("audio_vocab_size", "audio_mask_id",
                                               "audio_codebook_weights", "num_audio_codebook")),
          f"audio_vocab_size {dc.get('audio_vocab_size')}, audio_mask_id {dc.get('audio_mask_id')}")

    def remapped_ok(s_val, d_val):
        if s_val is None:
            return d_val is None
        return isinstance(s_val, int) and d_val == old2new.get(s_val)

    ids_ok = all(remapped_ok(sc["llm_config"].get(k), dc["llm_config"].get(k))
                 for k in ("pad_token_id", "eos_token_id", "bos_token_id")) \
        and all(remapped_ok(sc.get(k), dc.get(k))
                for k in ("pad_token_id", "eos_token_id", "bos_token_id"))
    check("config pad/eos/bos remapped consistently", ids_ok, "top + llm_config")

    # copies
    diff = [rel for rel, r in meta["gates"].get("copied_files", {}).items()
            if not (dst / rel).is_file() or sha256_file(dst / rel) != r["sha256"]]
    check("copied top-level files match recorded sha256", not diff, str(diff or "ok"))
    adiff = []
    for rel, r in meta["gates"].get("audio_tokenizer_files", {}).items():
        p, q = dst / AUDIO_DIR / rel, src / AUDIO_DIR / rel
        if not p.is_file() or sha256_file(p) != r["sha256"] or not q.is_file() \
                or sha256_file(q) != r["sha256"]:
            adiff.append(rel)
    check("audio_tokenizer copies byte-identical (src==dst==record)", not adiff, str(adiff or "ok"))

    src_total, dst_total = dir_bytes(src), dir_bytes(dst)
    print(f"\n  src {src}: {src_total:,} B")
    print(f"  dst {dst}: {dst_total:,} B ({(1 - dst_total / src_total) * 100:.1f}% smaller)")


def commit(dst: Path, partial: Path) -> None:
    """Install the verified build with rename-aside, so a crash cannot lose the old artifact.

    Windows note: renaming a freshly-written multi-GB directory transiently fails with
    WinError 5 while Defender/the indexer still holds a handle, so each rename is retried
    with a short backoff before giving up.
    """
    def rename_with_retry(src: Path, target: Path, attempts: int = 6) -> None:
        last = None
        for i in range(attempts):
            try:
                os.replace(str(src), str(target))
                return
            except PermissionError as e:
                last = e
                time.sleep(2.0 * (i + 1))
        raise last

    old = dst.with_name(dst.name + OLD_SUFFIX)
    if dst.exists():
        if old.exists():
            shutil.rmtree(old)
        rename_with_retry(dst, old)
    try:
        rename_with_retry(partial, dst)
    except Exception:
        if old.exists() and not dst.exists():
            rename_with_retry(old, dst)
            print(f"commit failed: restored {dst} from {old}", file=sys.stderr)
        raise
    if old.exists():
        shutil.rmtree(old)
    print(f"\ncommitted: {partial} -> {dst}")


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="models_compact",
                    help="source model dir, read-only (default: %(default)s)")
    ap.add_argument("--dst", default="models_compact_pruned",
                    help="output model dir (default: %(default)s)")
    ap.add_argument("--force", action="store_true",
                    help="allow a non-empty --dst / delete a stale <dst>.partial")
    ap.add_argument("--verify", action="store_true",
                    help="verify an existing --dst against --src; write nothing")
    args = ap.parse_args()

    print(f"=== prune_text_vocab ({'VERIFY' if args.verify else 'BUILD'}) ===")
    print("preflight:")
    ctx = preflight(args)

    gate_strings, sources, missing = collect_gate_strings(ROOT)
    n_raw = sum(sources.values())
    print(f"  [INFO] gate strings: {len(gate_strings)} unique ({n_raw} raw occurrences) "
          f"from {len(sources)} origins"
          + (f"; optional files missing: {missing}" if missing else ""))

    if args.verify:
        run_verify(ctx["src"], ctx["dst"])
        print("\nVERIFY OK: nothing written.")
        return

    meta = run_build(ctx, gate_strings)
    run_verify(ctx["src"], ctx["partial"])
    commit(ctx["dst"], ctx["partial"])

    v = meta["vocab"]
    print("\nsummary:")
    print(f"  vocab rows: {v['total_rows']} -> {v['total_rows_new']} "
          f"(-{v['base_dropped']} base rows, "
          f"-{v['base_dropped'] * 1024 * 2 / 2**20:.1f} MiB fp16 embed)")
    print(f"  merges: {v['merges_kept']}/{v['merges_total']} kept")
    print(f"  artifact: {meta['source']['total_bytes']:,} B -> {dir_bytes(ctx['dst']):,} B")
    print("\nnext (vendor venv, from the repo root):")
    print("  # GPU gate: 20/20 wav sha256 must match between the two dirs")
    print("  vendor\\OmniVoice\\.venv\\Scripts\\python.exe scripts\\mita_voice\\generate.py "
          "--phrases eval\\phrases.jsonl --out-dir tmp\\gate_audio_src --instruct mita "
          "--model models_compact --num-step 64")
    print("  vendor\\OmniVoice\\.venv\\Scripts\\python.exe scripts\\mita_voice\\generate.py "
          "--phrases eval\\phrases.jsonl --out-dir tmp\\gate_audio_pruned --instruct mita "
          "--model models_compact_pruned --num-step 64")
    print("  # GGUF:")
    print("  uv venv tmp/gguf_tool_venv && uv pip install --python "
          "tmp/gguf_tool_venv/Scripts/python.exe gguf numpy")
    print("  tmp/gguf_tool_venv/Scripts/python.exe scripts/gguf/convert_mita_gguf.py "
          "--model-dir models_compact_pruned --out-dir models_gguf")


if __name__ == "__main__":
    main()