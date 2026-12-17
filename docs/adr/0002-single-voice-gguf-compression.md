# ADR-0002: Single-voice shrink and GGUF packaging for the Mita model

- **Status:** Proposed · **Date:** 2026-12-17 · **Decided:** —
- **Scope:** `models_compact/` (Mita `soup-345`, Russian only, instruct tag `mita`) and its
  packaging for a llama-style runtime. Docs-only decision record — no code or models changed.
- **Related:** `docs/adr/0001-model-compression.md`, `MEMORY.md` (§ Compact inference model,
  § Soup + deployment)

## Context

Two questions, after ADR-0001 already produced the deployable `models_compact/`:

1. **Single voice:** only one voice is ever needed (Russian, `<|instruct_start|>mita<|instruct_end|>`).
   Can the already-fine-tuned checkpoint be shrunk further?
2. **GGUF:** can it be packaged as GGUF and served by a llama-style server?

Measured current artifact (verified locally, 2026-12-17):

| Piece | File bytes | Params / dtype | Notes |
|---|---|---|---|
| `model.safetensors` | 1,225,189,240 | 612.6M fp16 | Qwen3-0.6B LLM + audio embeddings/heads |
| — Qwen3 layers | — | 440.5M → 840.1 MiB | 28 layers, hidden 1024, tied embeddings |
| — `llm.embed_tokens` | — | 155.3M (151,676×1024) → **296.2 MiB** | tied head, ~24 % of LLM |
| — `audio_embeddings` / `audio_heads` | — | 8.4M each → 16.0 MiB each | 8×1025 id space |
| `tokenizer.json` | 11,423,986 | — | 151,643 base + 33 added, 151,387 merges |
| `audio_tokenizer/model.safetensors` | 90,478,148 | 22.6M fp32 | decode-only: `acoustic_decoder` 20.24M (77.2 MiB), `quantizer` 2.12M (10.1 MiB), `fc2` 0.26M (1 MiB) |
| **Directory total** | **1,327,144,606** | — | 1.327 GB / 1.236 GiB |

ADR-0001's driver was VRAM on an 8 GB card, and it deferred quantization and vocab prune. This
ADR's driver is different: **portability and footprint for a llama-style CPU/GGPU server**, where
bytes on disk/loaded and a standard serving API matter more than 1.26 GB on a 3060 Ti. Options are
still ranked by bytes per risk.

## 1. What "one voice" does and does not unlock

**Mita is baked into the merged weights; there is no voice module to delete.**

- `instruct="mita"` is only a prompt token prefix: `<|lang_start|>ru<|lang_end|><|instruct_start|>mita<|instruct_end|>`
  (`data/processor.py:105`, `models/omnivoice.py:1225`). `mita` tokenizes as `['mit','a']` — not
  a special or added token. There is **no per-voice weight bank, speaker embedding, adapter, or
  head** to drop. Passing any other tag after merge produces non-Mita output.
- Lowercasing the model to one Russian voice therefore unlocks **nothing per-voice**. It only
  strengthens two things that were already on the table:
  1. **Dropping the voice-clone path** — already done in ADR-0001 S4 (encoder/HuBERT pruned;
     `decode_only.json` marker, 90.5 MB tokenizer). Nothing further is dead code on the Mita path.
  2. **A strict Russian-only vocabulary closure** — because only Russian text plus the `mita`
     prompt/tag is ever tokenized, the embedding table and BPE merges can be pruned to a much
     smaller alphabet than ADR-0001's ru/en+Latin-1/Greek/punctuation set.

**Supersedes ADR-0001 §2B / S3 clause "vocab prune = 117 MB = 9 %, not worth it."** Measured with
the stricter Russian-only closure + merge closure (below): 12,126 tokens vs 151,676 → **285.8 MB
fp16 (272.6 MiB), ~22 % of the artifact**, and more than that post-quantization because the
embedding dominates the quantized deltas. ADR-0001's risk verdict stands: it is a row permutation
of `embed_tokens` and is **provably lossless iff** the re-tokenisation gate passes; else a retrain.

**What one voice still cannot do:** make the 0.6B transformer or the 20M-param DAC decoder
"single-speaker-sized." There is no per-speaker parameter block to remove. If the real goal is
**<100 MB**, that is not a compression of this checkpoint — it requires distillation/retraining to
a small single-speaker TTS (Piper/VITS ~20–50 MB or Kokoro-level) on the 582 Mita clips, with
identity/prosody risk and a new pipeline. Tracked as optional Phase 3 R&D, not a first move.

## 2. Measured vocab probe (throwaway scripts `tmp/analyze_vocab*.py`, `tmp/prune_vocab_probe.py`)

Rule: keep all Cyrillic tokens + all ASCII single-byte tokens + partial byte tokens + pure ASCII
punctuation/whitespace tokens + merge closure of tokens used by corpus/eval/prompt/tags. Dropping
a merge can change how BPE applies to unseen words, so the **merge closure** (keep both operands
of every kept merge) is part of the rule, not a heuristic add-on.

| Quantity | Old | Pruned | Delta |
|---|---|---|---|
| Base tokens | 151,643 | 12,093 | |
| Added tokens | 33 | 33 | all kept, ids remapped |
| **Total vocabulary** | **151,676** | **12,126** | −139,550 rows |
| BPE merges | 151,387 | 11,837 | |
| `tokenizer.json` size | 11.4 MB | **0.51 MB** | −10.9 MB |
| `embed_tokens` fp16 (tied head) | 296.2 MiB | ~23.7 MiB | **−272.6 MiB** |
| LLM `model.safetensors` | 1,225.2 MB | ~939.4 MB | |
| Whole `models_compact/` | 1.327 GB | **~1.03 GB** | **−22.4 %** |

Probe gate result: **3,057 strings** (train/dev/eval phrases/`manifest_mita` texts + prompt and
tag probes) re-encoded to **0 tokenization-string mismatches** (new ids match `perm[old_ids]`).
The probe did not perform real tensor surgery or audio generation — the 20/20 wav sha gate below
must be re-run on the real artifact.

Notes for the real script:
- ids 0–255 **must** survive (byte fallback alphabet); all 33 added tokens survive including the
  `mita` pieces, prompt special tokens, pad/eos; `config.vocab_size`, `pad_token_id`,
  `eos_token_id`, `llm_config.*` and `tokenizer_config.json` `added_tokens_decoder` must all move
  together;
- audio id space (`audio_vocab_size: 1025`, `audio_mask_id: 1024`, `audio_embeddings`,
  `audio_heads`) is **separate and untouched**;
- the "new" embeddings are `W[rows]` only — no arithmetic, no retrain unless the gate fails.

## 3. GGUF packaging and the llama-style server reality

**Stock `ggml-org/llama.cpp` does NOT support OmniVoice** (verified 2026-12-17). Its
`docs/multimodal/tts.md` supported list is Qwen3-TTS, Pocket TTS, Chatterbox, LFM3-Audio, etc.;
`/tts` and `/v1/audio/speech` exist only for supported models, and there is no OmniVoice
architecture/convert path in `llama-server`. Some needed ggml ops (SNAKE, COL2IM_1D) have landed
via upstream PRs, but model support is absent. **"Drop the GGUF into stock llama-server" = NO.**
Getting OmniVoice into upstream llama.cpp is a separate, weeks-scale port — not this ADR's first move.

**Viable path: `ServeurpersoCom/omnivoice.cpp`** (MIT, created 2026-04-25, active; 222★):
C++17/GGML port for CPU/CUDA/ROCm/Metal/Vulkan; `omnivoice-tts`, `omnivoice-codec`, and
`tts-server` exposing OpenAI-compatible `POST /v1/audio/speech` (`instructions` → instruct,
`language` override; voice registry optional). Windows build scripts (`buildcuda.cmd`,
`buildvulkan.cmd`, `buildall.cmd`) exist. Pre-converted weights in `Serveurperso/OmniVoice-GGUF`
(F32/BF16/Q8_0/Q4_K_M). Fallback: `bluryar/omnivoice.cpp` (alpha, CLI, q8_0; server not claimed
production). Others (`marty1885/omnivoice-infer`, `ArifiLabs/llama-voice.cpp` 5★, `CrispASR`)
are not primary.

Porting caveats (read from source, not yet patched):

1. **`mita` whitelist.** `src/voice-design.h` `voice_design_normalize` whitelists only 6
   categories and rejects custom `mita`; CLI and `src/pipeline-tts.cpp:1267-1276, 1410-1418`
   resolve instruct through it. Fix = tiny fork patch adding `"mita"` to `all_valid` (it does not
   enter conflict categories), mirroring our Python `runtime.patch_instruct`. Keep the fork pinned
   to a commit and the patch minimal.
2. **Converter expects the full original checkpoint.** `convert.py` expects
   `checkpoints/OmniVoice/{model.safetensors, audio_tokenizer/...}` and `convert_tokenizer` folds
   HuBERT `weight_norm` from the full tokenizer; `models_compact/audio_tokenizer` has no encoder.
   - **Short path (Phase 1):** use the full upstream `k2-fsa/OmniVoice/audio_tokenizer` from the
     HF cache for the tokenizer GGUF; the patched converter reads our fp16 pruned LLM base +
     `tokenizer.json` (`convert.py` handles F16 tensor dtype). Not yet run.
   - **Smaller path (Phase 2, unverified):** extend converter + C++ codec loader to accept a
     decode-only tokenizer GGUF. Currently `src/pipeline-codec.cpp` unconditionally loads
     HuBERT/DAC encoder/semantic encoder and `src/gguf-weights.h` throws on missing tensors;
     requires a TTS-only load mode and a parity test. Small-to-moderate patch.
3. **Quantizer policy.** `tools/quantize.cpp` accepts BF16/F16/F32 inputs and Q2..Q8, Q8_0,
   Q4_K_M, etc.; `embed_tokens` is forced Q6_K in K variants and `audio_embeddings` treated as an
   embed. Upstream `quantize.sh` derives BF16/Q8_0/Q4_K_M. **Preserve the policy that keeps RVQ
   codebooks, `fc`/`fc2`, `snake` alphas and other sensitive tensors in F32.**

GGUF size estimates (deliberately approximate; upstream pre-converted `Serveurperso/OmniVoice-GGUF`
sizes as baselines, full 151k vocab):

| Piece | Full vocab + full tokenizer (upstream baseline) | Pruned vocab (estimate) |
|---|---|---|
| LLM base Q8_0 | ~627 MiB | ~482 MiB |
| LLM base Q4_K_M | ~407 MiB | ~295 MiB |
| Full tokenizer Q8_0 | ~289 MiB | — |
| Full tokenizer Q4_K_M | ~252 MiB | — |
| Decode-only tokenizer F32 | — | 86.3 MiB (matches local 90.5 MB) |
| Decode-only tokenizer F16 | — | ~43 MiB |
| Decode-only tokenizer Q8/Q4 (RVQ/fc/snake F32) | — | ~25–45 MiB |

Derived totals (estimates; add ~10–20 MiB container/metadata):

| Combination | Q8_0 | Q4_K_M |
|---|---|---|
| Upstream pre-converted (full + full) | ~916 MiB ≈ 0.89 GiB | ~659 MiB ≈ 0.64 GiB |
| Full-vocab base + decode-only tokenizer | ~0.65–0.70 GiB | ~0.43–0.47 GiB |
| **Pruned base + decode-only tokenizer (target)** | **~0.50–0.55 GiB** | **~0.32–0.35 GiB** |

Why Q4 savings are lower in MiB: `embed_tokens` is Q6_K in K variants, so deleting 139,550 rows
saves ~108 MiB there vs ~141 MiB at Q8_0 (627→482 and 407→295), but it is still ~27 % of the Q4
file.

**Quality caveat.** Upstream calls Q8_0 the recommended variant and Q4_K_M the smallest one that
still sounds correct. Our eval harness (WER veto + `sim_best`) **cannot hear frying** — a flipped
audio code is a click, not a word error, and `sim_best` only measures timbre. Blind A/B listening
at fixed recipe/seed is mandatory. Our LoRA fine-tuned weights may differ from upstream in
quantization sensitivity; do not assume upstream's Q4 verdict transfers untested.

**License/use.** Personal use only; do not publish weights/dataset. Upstream OmniVoice weights are
reportedly CC-BY-NC-4.0, upstream code Apache-2.0; `omnivoice.cpp` is MIT. External GGUF tooling
carries its own terms — keep this in mind if sharing artifacts (we do not).

## 4. Options

| # | Option | What it does | Size on disk | Risk | Effort | Retrain |
|---|---|---|---|---|---|---|
| **A** | GGUF via `omnivoice.cpp` + `mita` patch, full tokenizer | Phase 1 proof; fp16 base → Q8_0/Q4_K_M; `tts-server` OpenAI API | ~0.65–0.70 GiB Q8 / ~0.43–0.47 GiB Q4 | Medium (fork patch, converter, quant quality) | 1–2 days | no |
| **B** | + Russian-only vocab prune + id remap | −139,550 embed rows, tokenizer 11.4 MB → 0.51 MB | −286 MB fp16 / ~0.89 GB artifact; see C for GGUF | Medium (id remap; gate decides retrain) | ~200 lines + gates | only if gate fails |
| **C** | + decode-only tokenizer GGUF | drops HuBERT/DAC encoder from tokenizer GGUF | saves ~245–255 MiB vs full tokenizer at Q8 | Low–Medium (unverified C++ load mode) | small–moderate patch + parity test | no |
| **D** | torchao int8/int4 in PyTorch (deferred ADR-0001 S2) | smaller VRAM on GPU, not portable GGUF | ~0.61 / ~0.33 GB LLM | Medium-high (listening A/B; torchao absent) | wheel install + script + listening | no |
| **E** | Distill to tiny single-speaker TTS | Piper/VITS ~20–50 MB or Kokoro-level on 582 clips | **<100 MB possible** | **High** (identity/prosody; new pipeline) | weeks, separate R&D | yes |
| **F** | Stock llama-server / upstream llama.cpp port | standard `llama-server` support | — | Not available | weeks (port arch separately) | no |

Ranked bytes-per-risk for the goal: **A + B + C together ≫ D (not portable) ≫ E ≫ F**. A/B/C are
composable: C saves the most per line of code and requires no retrain; B saves the most overall and
has a clean lossless gate.

## 5. Recommendation

**Yes to GGUF — through `omnivoice.cpp`'s `tts-server` (pinned fork with the `mita` whitelist
patch), not stock llama-server. Yes to the Russian-only vocab prune, because the measurement is
now 22 % instead of ADR-0001's 9 % and it stays row-permutation-only behind the 20/20 wav gate.
No to chasing <100 MB by post-hoc compression — that is a distillation project.** Do Phase 1
first to de-risk serving, then Phase 2 for footprint; Phase 3 only if a real sub-100 MB target
appears.

### Phase 1 — prove GGUF serving + `mita` (fast, no retrain)

- Fork `ServeurpersoCom/omnivoice.cpp` at a pinned commit; add `"mita"` to `all_valid` in
  `voice-design.h`; keep the diff minimal.
- Convert `models_compact/` fp16 LLM base + `tokenizer.json` with the full upstream
  `k2-fsa/OmniVoice/audio_tokenizer` from HF cache; produce F16 reference + Q8_0 + Q4_K_M GGUFs.
- Serve via `tts-server` (`POST /v1/audio/speech`, `instructions="mita"`, `language="ru"`, fixed
  seed/recipe) and compare against the PyTorch `models_compact/` baseline.
- **Gates:** `mita` accepted; 20/20 eval phrases rendered; WER veto pass (`≤3 %` pooled, no phrase
  `>50 %`); `sim_best_mean` Δ<0.05 vs `merged_compact`; per-phrase duration ratio vs baseline
  (short-clip/early-EOS check, watch p17); **blind A/B listening** Q8 vs F16 and Q4 vs Q8 at fixed
  recipe/seed. Record measured GGUF file sizes and replace the estimate table.
- Outputs live in a new directory; `models_compact/` stays read-only.

### Phase 2 — vocab prune + decode-only tokenizer (minimal footprint)

- Promote the throwaway probe into a real script (new dir, not `models_compact/`):
  `models_compact_ru/` with remapped `embed_tokens`, `config.json`, `tokenizer_config.json`,
  `tokenizer.json`; assert ids 0–255 + 33 added tokens survive and audio id space is untouched.
- **Vocab gate (hard):** re-tokenize all 3,057 strings → 0 mismatches vs `perm[old]`; PyTorch run
  on `models_compact_ru/` → **20/20 eval wav sha256 identical** to `merged_compact`, WER pass,
  `sim_best` identical. If any mismatch: stop, retrain (45–75 min) or drop B.
- Quantize pruned model to Q8_0/Q4_K_M; repeat Phase 1 WER/`sim_best`/listening gates (a fresh
  artifact, not inherited).
- Optional C: extend converter + C++ codec loader for decode-only tokenizer GGUF (TTS-only load
  mode that tolerates missing encoder tensors, never silently random-inits). **Gate:** push a
  frozen code tensor through both full-tokenizer and decode-only codec → wav sha256 identical
  (zero-variance), then full eval + A/B listen on quantized tokenizer.
- Target after Phase 2: ~0.50–0.55 GiB Q8_0, ~0.32–0.35 GiB Q4_K_M (verify).

### Phase 3 — optional (<100 MB only): tiny-model R&D

- Separate track, does not block 1–2. Train a small single-speaker TTS student on the 582 Mita
  clips (Piper/VITS or Kokoro-level), gate on SIM + listening vs the current Mita. Only start if
  the owner names a device/size target that Phase 2 cannot hit. Expect identity/prosody risk and
  a different quality ceiling.

## 6. Risk register

| Risk | Where it bites | Detection / mitigation |
|---|---|---|
| **Quantization frying passes all metrics** | Q4_K_M (and any tokenizer quant) | WER+`sim_best` cannot hear it; blind A/B listening at fixed recipe/seed is the only catch |
| **Our LoRA weights quantize differently than upstream** | Q8 vs Q4 quality | test on our model, don't inherit upstream claims; keep Q8 as default if Q4 A/B is unclear |
| **Fork drift / external runtime terms** | patched `omnivoice.cpp` | pin commit, minimal patch, note MIT license; don't vendor silently |
| **Converter needs full tokenizer / HuBERT weight_norm** | conversion step | Phase 1 uses cached full tokenizer; Phase 2 C adds decode-only mode + parity test |
| **Silent missing tensors in C++ loader** | decode-only GGUF | `gguf-weights.h` throws by default — keep it strict, no silent random-init |
| **Added-token id drift after prune** | pad/eos/config mismatch → wrong stop, truncation | assert `tok.pad_token_id == config.pad_token_id`; 3,057-string re-tokenize gate |
| **Audio id-space collision** | remap touching `audio_mask_id`/`audio_vocab_size` | separate keys; assert unchanged in build script |
| **Russian-only closure breaks out-of-domain text** | unusual Latin/emoji/etc. input | closure keeps all Cyrillic + ASCII bytes/punctuation + merge closure; out-of-scope scripts degrade to bytes; test prompt/tag probes |
| **Instruct whitelist patch regresses** | `mita` rejected or conflict-category logic hit | one-line addition to `all_valid` only; CLI `/v1/audio/speech` smoke test with `instructions="mita"` |
| **Eval set saturation** | 19/20 phrases already 0.00 % WER | keep WER as veto only; rank on `sim_best` + listening |
| **Size estimates wrong** | planning | label estimates; measure Phase 1 GGUF files and update this ADR |
| **License / distribution** | sharing GGUFs | personal only; don't publish weights/dataset |

## 7. Open questions for the human

1. **What is the real target — "portable server under ~1 GB" or "tiny, under ~100 MB"?** The
   former is Phase 1+2; the latter forces Phase 3 distillation and should be decided before effort
   is spent on B/C.
2. **Default quant?** Q8_0 (~0.50–0.55 GiB after prune) or Q4_K_M (~0.32–0.35 GiB)? Both can be
   produced; the decision is which is the default and whether Q4 is acceptable on listening.
3. **Approve forking `omnivoice.cpp`** (pin commit, tiny MIT-patched fork) rather than porting
   OmniVoice into upstream llama.cpp separately? If upstream llama-server is a hard requirement,
   that is a different, larger project (option F).
4. **Listening gate:** who listens, how many phrases, fixed recipe/seed, and what counts as
   "sounds right" for Q8 and Q4? The harness cannot make this call.
5. **Accept the 20/20 wav-sha gate and the retrain fallback for vocab prune?** If retraining is
   unacceptable, skip B and keep C (decode-only tokenizer, no retrain).
6. **Is the decode-only tokenizer GGUF patch (C, unverified) worth ~250 MiB** and a small C++
   change + parity test, or keep the full-tokenizer GGUF for simplicity?

## Appendix — verified vs. estimated vs. unverified

- **Verified locally (2026-12-17):** `models_compact/` file sizes (1,327,144,606 B total; LLM
  1,225,189,240 B; tokenizer 90,478,148 B; `tokenizer.json` 11,423,986 B); `decode_only.json`
  keep/drop prefixes and 22.6M decode params; config `vocab_size 151676`, `audio_vocab_size 1025`,
  `audio_mask_id 1024`; vocab probe results (12,093+33 = 12,126 tokens, 11,837 merges, 0/3,057
  re-tokenization mismatches, `tokenizer.json` 11.4 MB → 0.51 MB, −139,550 rows = −272.6 MiB
  fp16); `mita` tokenizes `['mit','a']` and is not a special token (MEMORY.md).
- **Verified from upstream sources (read, not run):** llama.cpp has no OmniVoice support
  (`docs/multimodal/tts.md`, no convert path, 2026-12-17); `omnivoice.cpp` whitelist gates
  (`voice-design.h`, `pipeline-tts.cpp`), converter expectations and `pipeline-codec.cpp`
  unconditional encoder load, `gguf-weights.h` throw-on-missing, `quantize.cpp` type policy;
  `Serveurperso/OmniVoice-GGUF` pre-converted sizes; upstream Q8_0/Q4_K_M quality guidance.
- **Estimated (not measured):** all GGUF file sizes after vocab prune and decode-only tokenizer
  (derived from upstream baselines; Q8_0/Q4_K_M totals assume container overhead); ~22 % artifact
  shrink after real surgery; ~0.50–0.55 GiB / ~0.32–0.35 GiB targets.
- **Unverified / must be tested:** converter accepting `models_compact` fp16 base +
  `tokenizer.json` with cached full tokenizer; decode-only tokenizer GGUF support in the C++
  runtime (small-to-moderate patch); that real prune surgery yields 20/20 wav sha identity (probe
  was string-only); quant sensitivity of the fine-tuned Mita weights; that the cached upstream
  `k2-fsa/OmniVoice/audio_tokenizer` is still available on this machine; exact `tts-server`
  request/seed controls.

**If you only do one thing:** fork `omnivoice.cpp` with the one-line `mita` whitelist patch and
run Phase 1 with Q8_0 (plus Q4_K_M for comparison) using the existing full tokenizer — it proves
the whole GGUF serving path in a day with no retrain and no weight surgery. Then take the vocab
prune + decode-only tokenizer in Phase 2.
