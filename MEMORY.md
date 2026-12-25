# MEMORY

## Current state (2026-12-25)
- **Goal:** Russian Mita (MiSide, DreamCast) voice clone on OmniVoice. Personal/private use only — never publish the voice, dataset or raw audio.
- **Hard rules:** all model/training/build work is local; **never use remote server `work-ai`** (cleaned by user, forbidden). Never read or commit `.env`/secrets. Do not touch frozen eval assets: `eval/phrases.jsonl`, `eval/sim_refs.json`, `eval/frozen.json`, `eval/results/`, `eval/audio/`, `data/finetune/audio/`. No `.cmd` scripts. Never install torch into project `.venv` (vendor venv only). Scratch files go under `C:\Temp` (or repo `tmp/` for runtime outputs).
- **Stack:** Windows + MSYS2 bash; GPU RTX 3060 Ti 8 GB (driver 617.42); Python project `.venv` 3.12 (faster-whisper/eval, no torch); vendor venv `vendor/OmniVoice/.venv/Scripts/python.exe` (torch 2.8.0+cu128, safetensors 0.7.0, transformers 5.3.0, tokenizers 0.22.2, omnivoice).
- **Clean base:** `k2-fsa/OmniVoice` snapshot `3fc979d1cd72492cd679c5ac2611e0d7ac047ba1`, `model.safetensors` sha256 `730839316de585f4c8298ec0e1712efc10fb19c6fa4e36eb741cb8d51ebcf6aa`. `models_warmstart` deleted; never use it.
- **Clean data:** `speaker_raw == "Mita"` 397 real clips + 1200 teacher clips = 1597 clips; all 122 aliases excluded. Piper dataset `data/distil/piper`: 1597 clips / 5009.796 s (train 1437 / val 160). Clean OmniVoice shards `data/omni`: train 1437 / dev 160, 10/4 shards, 126,064 tokens.
- **Clean runs:** `runs/mita_clean_run1` (r16/α32, 4800 steps, save 400) and `runs/mita_clean_r32_run1` (r32/α64, 2400 steps, save 400). Local adapter-form checkpoints are kept; do not hand-edit them.

## Latest eval (frozen 20 phrases, `num_step=64`)
- Recipe: instruct `mita`, `num_step=64`, `guidance_scale=2.0`, `t_shift=0.1`, `seed=1234`, language `ru`; WER faster-whisper large-v3; SIM 60 refs. Report: `runs/eval_all_step64/report.md` / `summary.json`.
- All 18 checkpoints: **WER 0.00%** (112 words, max phrase 0.00%, no flags).
- Best overall/r32: `r32-lora-1200` — sim_best `0.679160`, centroid `0.733462`.
- Best r16: `r16-lora-2400` — sim_best `0.675467`, centroid `0.729541` (used for final models).

## Final deployment models (rebuilt from `runs/mita_clean_run1/checkpoint-2400`, r16/α32)
- Source adapter: sha256 `530fb3b5ab1b185bed06d8174a649b8b3f5741f680b06640f3d55618f3d1b4ec`, 107,596,368 B; `adapter_config.json` sha256 `65b7f3c79d41f2883bfd0ca5afb5664bd7a5e4989722eb35603af955b8a5287f`. Checkpoint config keeps remote `base_model_name_or_path` `/home/kiryuhin/.cache/.../snapshots/3fc979...`; never hand-edit checkpoints.
- Build command (local, rc=0): `.venv/Scripts/python.exe -m mita.model.rebuild_models --checkpoint runs/mita_clean_run1/checkpoint-2400 --force --yes`
- Logs/report: `runs/model_builds/checkpoint-2400-20261225T122311Z/` (`01_merge_lora.log`…`04_convert_mita_gguf.log`, `rebuild_report.json` status ok, 5/5 steps). Intermediate `models_compact/` deleted; no `.rebuild_backup_*`, `.partial`, `.old` leftovers.
- `models/` (full merged fp32): 12 files, 3,267,457,345 B; `model.safetensors` sha256 `b584c9ae40d46b37cba78ae833a821065664c258fb095beac1381b4846947790` (2,450,344,144 B); `audio_tokenizer/model.safetensors` sha256 `fe7c5e8785e0a05833e1bfc3e002ec7f55af21e306b2e7154a448c1f54ccfb0d`; `merge_meta.json` records r16/α32 + original remote adapter base path.
- `models_compact_pruned/` (deployable fp16 + decode-only tokenizer, pruned vocab 151676→106438): 15 files, 1,232,480,279 B; `model.safetensors` sha256 `a7e3c70c10e52e3c323cf8c1201f3d89a2d315db21f75e19571292167a6addd7` (1,132,541,752 B); `tokenizer.json` sha256 `aec6a3581993b2ed80b5875fd7ce499ca91441cb2c70bb61a181c553ccce8f61`.
- `models_gguf/` (exactly 4 files, 2,196,954,080 B): F16 `omnivoice-mita-base-F16.gguf` `95c23b31597b24344d23fb41c3a56e669df3832537244c979e1efcc9b07919ed` (1,135,968,224 B); Q8_0 `omnivoice-mita-base-Q8_0.gguf` `6b0bf99a281de8a16a3affcf035ee0369eeccaee2f3db8feca0741c2237d8ccb` (605,167,040 B); Q4_K_M `omnivoice-mita-base-Q4_K_M.gguf` `cb3333d9f9b61516ea7e289d35e4c93da22d9151663678d4881912026aa30e4d` (367,476,288 B); tokenizer-F32 `omnivoice-mita-tokenizer-F32.gguf` `efe36263e56a7a1db15165b3de2385e865db34ef14db8aa353dfe55412a2f5df` (88,342,528 B).
- Smoke: `tmp/model_smoke_r16_2400/p01.wav` from `models_compact_pruned`, `num_step=64`: 1.72 s, 24 kHz, rms 0.0696, peak 0.50, meta model sha matches.
- 2026-12-25 final `Chisa` artifact audit: **PASS**.

## Rebuild tooling and portability
- `mita/model/rebuild_models.py` (new, tracked): rebuilds all artifacts from `--checkpoint DIR` **or** `--soup DIR`/`--lora-soup DIR` (mutually exclusive). Dry-run by default; `--yes` builds; `--force` replaces existing outputs with `.rebuild_backup_<run_id>` backup + rollback on failure/interrupt (`BaseException` handled, child killed). Deletes intermediate `models_compact`, verifies outputs and adapter SHA-256, writes `rebuild_report.json`.
- Script resolves base locally only: local dir or HF cache `snapshot_download(..., local_files_only=True)`; default `k2-fsa/OmniVoice`. It auto-discovers local extracted `gguf 0.19.0` in uv cache (`C:\Users\illenium\AppData\Local\uv\cache\archive-v0\gzI49avdUQIvjj5u`, used via `PYTHONPATH` for GGUF step only) and `vendor/omnivoice.cpp/build/quantize.exe`; no network/remote.
- `mita/train/merge_lora.py`: `base_refs_equivalent()` treats exact paths and same HF cache snapshot identity (`models--ns--repo/snapshots/<commit>`, any cache root/OS/case) as equivalent — lets clean checkpoints trained with remote `/home/kiryuhin/...` path merge against local snapshot `3fc979...` without editing checkpoints.
- Tests: `tests/test_rebuild_models.py` 68 tests; full `.venv/Scripts/python.exe -m pytest -q` → 261 passed, 50 subtests; ruff check clean. Docs mention rebuild usage in `README.md`.

## HF / publishing / git state
- `scripts/publish_hf.sh` allowlist updated: `models/ → models/`, `models_compact_pruned/`, `models_gguf/`, `build/ → build/`, `docs/hf/README.md → README.md`. Dry-run rc=0. No `models_compact/`.
- HF model repo `illeniumx/omnivoice-mita-lora`: old `models_compact/` deleted (commit `e6654b7405b20e4a59048652dfc0f74307b47a08`). Remote still has old r32-soup files under `models_compact_pruned/` and `models_gguf/`, and no `models/`. **New r16-2400 artifacts are NOT uploaded yet.**
- `docs/hf/README.md` is still stale (describes old `models_compact/` layout) — update before publishing. `publish_hf.sh` itself is ready.
- `.gitignore`: `/models/`, `/models_compact_pruned/`, `/models_gguf/`, `/.rebuild_backup_*/`, `/models_warmstart/`, `/models_compact/` removed, plus data/runs/tmp/vendor/.venv/build/logs/.env ignored. Models are untracked and must stay out of git.
- Git: branch `master`, remote `git@github.com:lynvael/omnivoice-lora.git`, last pushed commit before this cleanup `00c5c66`; clean training/eval/rebuild work was committed/pushed 2026-12-26.
