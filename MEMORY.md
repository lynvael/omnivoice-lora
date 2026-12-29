# MEMORY

## Goal and rules
- Goal: Russian Mita (MiSide, DreamCast) voice clone on OmniVoice. Personal/private use only: never publish the voice, dataset, or raw audio.
- Model, training, and build work is local by default. Remote server `work-ai` (Linux, H200) may be used only on explicit user request for a specific task.
- Never read or commit secrets.
- Frozen evaluation assets and finetune audio are read-only; never modify them. One approved exception happened once: frozen sim refs were path-prefix migrated, so older eval report hashes map to pre-move refs.
- No `.cmd` scripts.
- Never install torch into the project venv; torch lives only in the vendor OmniVoice venv and the isolated GPU eval env under `artifacts/cache/eval_v2/`.
- Models and datasets stay out of git.
- All data, models, runs, evals, cache, scratch, and logs live under ignored `artifacts/`; tracked frozen `eval/`, `vendor/`, `configs/`, `requirements/` stay at repo root.
- Model builds live in per-build directories under `artifacts/models/<build-id>/` in exact HF publish layout plus private `build.json`; the active build is resolved through a release pointer, publish source is the build directory, and `build.json` is never uploaded.
- Release promotion is manual; there is no automatic eval gate for now.
- Only one training checkpoint is retained (the v2 base run's checkpoint-2800); it is not the source of the current release build, whose source checkpoint was deleted. Other checkpoints and soups were deleted. Piper distillation is paused until the final GPU-model release (data/runs kept).
- Public HF model repo carries the model artifacts and the HF card; dataset repo is private.
- No evaluation table is published; no dataset info in the public model card (user decision).

## Environment quirks
- Windows + MSYS2 bash; GPU RTX 3060 Ti 8 GB.
- Project venv is CPU-only (faster-whisper + eval, no torch); vendor venv has torch 2.8.0+cu128, transformers 5.3.0.
- RUAccent runs in its own CPU-only env, pinned to HF revision with sha256 manifest, offline fail-closed worker.
- RUAccent marks stress with `+` before the vowel; known homograph misses: `Закрытый замок` → `з+амок`, `Шёлковый атлас` → `+атлас`.
- Standalone GGUF conversion needs an isolated env with `gguf` and `numpy`; vendor venv lacks `gguf`.
- Runtime outputs go to `artifacts/scratch/`; build/run logs go to `artifacts/logs/`.
- Eval stack must run on GPU (RTX 3060 Ti) with no silent CPU/int8 fallback; the eval_v2 metrics env is isolated with CUDA torch.
- Named bash wrappers for routine tasks only pick the right venv interpreter and forward arguments; Python CLIs own defaults and safety (dry-run by default where applicable).

## Decisions
- Oversized workflow modules are split incrementally by feature boundary behind the original facade/CLI; 1,000 lines is a soft review trigger, not a hard limit; Piper-related splits stay deferred and later slices are evidence-driven.
- Clean base is the upstream OmniVoice snapshot; warm-start models were deleted and must not be used.
- Canonical dataset is the single clean source (1597 clips: 397 real Mita + 1200 teacher; aliases excluded). OMNI and Piper views are derived and rebuilt from it; stale views are detected by manifest hash.
- Training uses the post-audit derived view omni_v2 (1505 clips: 1359 train / 146 dev; 305 game + 1200 teacher; derived texts with 98 edits); 92 pending game clips are excluded. Old omni view is historical only.
- «Ты ведь игрок?» (real_LocationDialogue_Location15_76_01) is in train: canonical dataset manifest split edited directly, audit manifest sha updated to match.
- Final model is the r16/α32 LoRA from the r16-2400 checkpoint (user decision: r16-2400 preferred over r32).
- Full fp32 merged model supports voice cloning; compact fp16 build has pruned vocab and a decode-only tokenizer; GGUF build ships F16, Q8_0, Q4_K_M and an F32 tokenizer.
- Checkpoints keep the remote base-model path from training. Never hand-edit checkpoints or adapters; the merge tool resolves the local snapshot by identity.
- Rebuild tooling regenerates all artifacts from a checkpoint or soup, resolves the base locally only (no network/remote), is dry-run by default, and backs up/rolls back on failure.
- Each build directory keeps a private manifest whose publish status starts incomplete and becomes complete only after layout and binary package checks; provenance confidence (verified/partial/unknown) is tracked separately.
- Promoted builds (named by any release record) are never modified in place: rebuilds and standalone model tools refuse overlapping targets and require a new build id.
- A build's binary README has a tracked canonical source; packaging does not generate it, so it is still copied manually into a new build before finalization.
- Only smoke and 13 v2 train configs remain (v2_base + 12 variants); the local launcher supports only --smoke, data config points to omni_v2, and legacy v1/v3/clean configs along with the v3 data config were removed. Warm-starts stay deleted.
- Stress suite skips its r32 probe model by default; an explicit existing adapter dir adds it, and a missing explicit path fails fast.
- GGUF binaries accept only pre-encoded RVQ references; a raw WAV reference fails with the decode-only tokenizer.
- OpenAI-compatible TTS server runs bf16 on the full model, has no auth (local only), serializes generation with a lock; setting duration disables chunking and adds ~0.2 s of padding.
- Stress markup format for r16-2400: U+0301 after the stressed vowel works (owner listening check on the дорогой pair); mark only ambiguous/problem words.
- Legacy one-shot `run_mita` entrypoint is broken (points at deleted compact models); use the bf16 runtime.

## Evaluation
- Frozen eval: 20 phrases; instruct `mita`, num_step=64, guidance_scale=2.0, t_shift=0.1, seed=1234, language ru; WER via faster-whisper large-v3; SIM against 60 refs.
- All 18 checkpoints scored WER 0.00%. Best sim: r32-1200 (sim_best 0.679, centroid 0.733); best r16: r16-2400 (sim_best 0.675, centroid 0.730).
- Old release eval of the replaced r32-2400 pool is stale and invalid for current artifacts.
- Fixed glitch-reproduction baseline: r16-2400, BF16, instruct `mita`, ru, num_step=64, guidance_scale=2.0, t_shift=0.1, seed=1234. Clone reference still pending owner decision.
- Real GPU eval V2 pipeline verified end-to-end on RTX 3060 Ti in the isolated eval env: measure with F0/speaker/NISQA/profiles/embeddings and strict compare.
- Final eval results carry optional `evaluation_identity` (build/checkpoint/standalone); build identity is path-derived from the build root and verified against the build manifest, inventoried incomplete builds allowed.
- Extended measure copies validated identity; extended compare reports `identity_linkage` separately (conflicts fail, manifest-only changes are drift, missing identity never affects strictness).
- Release evidence remains a documentation-only optional convention under manual promotion; no automated release gate or evidence validator.
- Frozen eval refs file hash drifted from pre-path-rewrite historical result JSONs; old results fail `--refs` verification, while compare stays strict via recorded refs signature. Never rewrite the frozen file or old results.

## Data quality audit V1.0
- Audit tool is dry-run by default, writes only new run directories; canonical data and eval stay read-only.
- All thresholds are provisional until calibrated on listened samples.
- Defect candidates are hypotheses; timbre change (F) is not auto-flagged.
- Diagnostic ASR/F0/WavLM/codec suites and controlled inference comparisons are V1.1, not implemented yet.
- Stress test cases are manual drafts, unverified until the owner confirms.

## Conventions
- Writing tools (audit, rebuild, dataset views) are dry-run by default and require explicit confirmation to write.
- Dataset views tool validates the canonical manifest and writes only the derived view files.
- Verification: pytest from the project venv plus ruff.
- Project test baseline has 3 known failures in extended-audio tests that need torch/NISQA (they pass in the GPU eval env); never claim the project suite is fully green.

## Remote config ablation
- Remote tooling is five standalone small Python commands (deploy, run_train, run_eval, run_pull, run_clean); mutating commands are dry-run unless --write.
- Train-config effect series runs on work-ai inside `/deploy/train` only; that directory is ours, other `/deploy/*` projects are off-limits.
- No catalog, state machine, baseline, or automatic train→eval chain on the server; each step is run by the user.
- Training steps, save/eval/logging steps come literally from the config; any config matching the contract can be launched.
- Run ids derive from config stem + steps + UTC timestamp.
- One GPU job slot via server lock; train and eval jobs are detached workers with logs and result JSON.
- Server eval computes metrics only (no baseline/compare); metric comparisons are done locally from pulled data.
- Pull selections are report (default, report + eval package), checkpoints, or both; export receipts are recorded on the server after verification.
- Clean removes checkpoints by default; --report also removes the whole eval/report package while keeping logs and metadata; cleanup requires matching export receipts (or --discard-unexported for checkpoints) and is refused during active jobs.
- Server GPU check is free-VRAM based (>= 20 GiB free, other processes not touched); local MSYS2 rsync/openssh were installed for the remote workflow.
- Owner listening on v2_base eval audio: stress on «Игрок» slipped (wrong stress in generated audio).
