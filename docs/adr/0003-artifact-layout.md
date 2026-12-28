# ADR-0003: Consolidate repository artifacts under `artifacts/`

- **Status:** Accepted · **Date:** 2026-12-28 · **Decided:** 2026-12-28
- **Decision:** **Option B** — move all ignored local artifacts under one `artifacts/` root;
  keep `vendor/` and git-tracked frozen `eval/` at the repository root.
- **Scope:** repository storage layout, build and evaluation manifests, retention policy; public
  HF model repo layout and its publish names are unchanged. Docs-only decision record — no files
  moved, no code changed.
- **Related:** `docs/adr/0001-model-compression.md`, `docs/adr/0002-single-voice-gguf-compression.md`,
  `MEMORY.md`, `README.md` (§ Структура, § Пайплайн)

## Context

The repository mixes code and large ignored artifacts at the root. Current footprint includes
`data/`, `runs/` (21 GB: three training runs plus `data_quality`, `distil_piper`, `eval_v2`
outputs), `logs/`, `models/` (3.1 GB, full merged fp32), `models_compact_pruned/` (1.2 GB),
`models_gguf/` (2.1 GB), `tmp/`, `vendor/` (18 GB), and `build/` (691 MB). Git-tracked frozen
`eval/` also sits at the root.

Code is interleaved with artifacts:

- `data/distil/fish_routerai_probe.py`, `data/distil/PLAN.md`,
  `data/distil/FISH_AUDIO_TAGS.md`;
- `data/expressive/clone_from_refs.py`, `data/expressive/clone_refs_sanity.py`;
- `runs/eval_v2/.venv`, `runs/eval_v2/models`, and one-off scripts under
  `runs/mita_clean_run1/eval20/`.

The `mita/` package hardcodes `ROOT = Path(__file__).resolve().parents[2..3]` and literal
`data/`, `runs/`, `models*` defaults in roughly 100 occurrences across about 30 files. There is
no central paths module. Only 7 test files reference literal artifact paths. No external
consumers of the old paths exist; everything is local (owner confirmed). The public HF model
repository is a separate published contract.

## Decision

Adopt **Option B**: one ignored `artifacts/` root consolidates generated local data. Rejected
**Option A** (keep physical roots, normalize only new outputs): the owner chose full
consolidation; there are no external consumers, and the solo owner accepts the migration cost.

Decided rules:

1. **Layout:** one ignored `artifacts/` root; `vendor/` and git-tracked frozen `eval/` stay at
   repo root. Publishing pushes from `artifacts/models/<build-id>/` to HF with the existing
   public names; private manifests are not uploaded.
2. **Release promotion is manual for now:** no automatic evaluation gate before publishing
   (owner decision). A release record names the chosen build and may carry evidence at the
   owner's discretion.
3. **Checkpoint retention:** keep only `runs/mita_v2_base_run1/checkpoint-2800` (under
   `artifacts/runs/train/` after migration); delete all other 18 checkpoints — 12 in
   `mita_clean_run1` (including `checkpoint-2400`, which produced the current release) and 6 in
   `mita_clean_r32_run1` — after migration verification. Built model artifacts are kept under
   `artifacts/models/`. Deletion never happens without explicit owner confirmation.
4. **Piper distillation is paused** until the final GPU-model release; its data and runs are
   kept, not deleted.
5. **Read-only inputs:** frozen eval assets, the canonical dataset, finetune audio, and tracked
   `eval/` files stay read-only. Historical runs and reports are not rewritten. Legacy provenance
   is recorded only as **verified / partial / unknown**. No evaluation table is published
   (existing project constraint).

## Target layout

```
artifacts/                         # ignored; single local storage root
  inputs/
    raw/                           # read-only source audio
    dataset/                       # canonical dataset (read-only)
    expressive/                    # read-only derived inputs
    distil/                        # Piper distillation inputs (paused, kept)
    eval/                          # eval inputs slot; git-tracked frozen eval/ stays at repo root
  derived/
    omni/                          # derived dataset view
    omni_v2/                       # derived dataset view
    piper/                         # derived Piper view
  runs/
    train/<run-id>/
    data_quality/<run-id>/
    distil_piper/<run-id>/
    eval/<run-id>/
  models/<build-id>/               # exactly the HF publish layout:
    models/                        # full merged fp32
    models_compact_pruned/         # fp16 LLM, decode-only tokenizer, pruned vocab
    models_gguf/                   # F16 / Q8_0 / Q4_K_M + F32 tokenizer
    build/                         # windows-x64 binaries + README.md
    README.md                      # HF model card
    build.json                     # private manifest — never uploaded
  releases/
    <release-id>.json
    current pointer                # updated only after validation
  cache/
  scratch/
```

`vendor/`, `eval/` (git-tracked frozen assets), and all code directories stay at the repository
root. Root `models/`, `models_compact_pruned/`, `models_gguf/`, and `build/` map unchanged into
`artifacts/models/<build-id>/`. Code currently living inside `data/` or `runs/` is relocated or
reviewed separately; it does not stay under `artifacts/`.

`artifacts/` is ignored by git. `artifacts/models/<build-id>/` contains exactly the public HF
publish layout plus the private `build.json`. The publish script mapping in
`scripts/publish_hf.sh` is updated in a later increment, not in this ADR.

## Identity and provenance

- **IDs are labels, not identity.** UTC timestamp plus descriptor ids such as
  `20261228T130000Z-r16-s2400` are human-friendly labels. Identity is carried by JSON manifests
  with a `schema_version` and SHA-256 fingerprints.
- **Build record (`build.json`):** source checkpoint or soup and hashes, resolved base identity,
  transformation settings, tool revisions, and per-variant file inventory with hashes.
- **Evaluation record:** build id or direct checkpoint identity, model file hashes,
  phrase/reference hashes, generation settings, metric versions, and result paths.
- **No competing metadata:** reuse facts already present in existing `*_meta.json` files rather
  than inventing parallel metadata.
- **Separate states:** build completion and release approval are distinct. Release pointers are
  updated only after validation. The rebuild rollback boundary stays intact.
- **Legacy provenance:** historical runs and reports are not rewritten; annotate provenance as
  verified, partial, or unknown. No eval table is published.

## Retention

- **Checkpoints:** retain only `mita_v2_base_run1/checkpoint-2800`. After migration verification
  and explicit owner confirmation, delete the other 18 checkpoints (`mita_clean_run1`: 12,
  including `checkpoint-2400`; `mita_clean_r32_run1`: 6). Built model artifacts remain under
  `artifacts/models/`.
- **Piper:** paused until the final GPU-model release; data and runs are retained.
- **Inputs:** frozen eval assets, canonical dataset, finetune audio, and tracked `eval/` stay
  read-only. Existing runs and reports stay as-is unless covered by the retention decision above.
- **Release evidence:** a release record names the chosen build; evidence is carried at the
  owner's discretion. Manual promotion has no automatic eval gate for now.

## Migration

Ordered, small, reversible steps. File moves and behavior changes are never mixed in one change.

1. **Inventory and characterization:** inventory existing paths and add characterization tests
   for CLI defaults, dry-run plans, frozen hashes, eval output contracts, rebuild rollback, and
   HF publish mapping.
2. **Paths module:** add stdlib-only `mita/paths.py`. Defaults remain unchanged at first; migrate
   command families one at a time.
3. **Build manifest:** add build manifest generation and a legacy artifact inventory.
4. **Evaluation outputs:** emit normalized evaluation outputs linked to build identity; keep
   legacy reads working.
5. **Eval tooling out of `runs/`:** move eval tooling out of `runs/` after a parity check;
   recreate `runs/eval_v2/.venv` and `runs/eval_v2/models` outside runs after parity.
6. **Switch defaults and move artifacts:** switch defaults to `artifacts/`; move data by copy
   plus hash verification, keeping originals until verified.
7. **Retention cleanup:** delete checkpoints only after explicit owner confirmation and
   verification of the migration.
8. **God-file splits:** split god files such as `mita/eval/extended.py` (3401 lines) one
   boundary per change under a separate ADR/plan.

Constraints during migration:

- Scripts and docs are updated only with the defaults switch, not ahead of it.
- `scripts/publish_hf.sh` mapping is updated in a later increment.
- Rebuild rollback, frozen hashes, and eval output contracts are preserved by characterization
  tests before moves.
- Rollback: keep backups of moved data; no deletion until verified.
- One-off scripts in historical run directories stay with their runs unless proven reusable.
- `configs/` reorganization is separate.
- Code-in-artifact directories must be relocated or reviewed; `data/distil/*` and
  `data/expressive/*` scripts are not left under `artifacts/`.

## Consequences and open items

**Consequences**

- Root becomes mostly code, docs, tracked `eval/`, and `vendor/`; generated data has one obvious
  root and one ignore rule.
- Build identity and evaluation provenance become explicit and machine-readable; release
  promotion is manual and auditable.
- Migration requires touching many hardcoded paths, so it proceeds command family by command
  family with characterization tests and copy-plus-verify rollback.

**Open / deferred**

- **Central paths module:** does not exist yet (step 2).
- **God files:** out of scope here; `mita/eval/extended.py` and similar splits need a separate
  ADR/plan.
- **Code in artifact directories:** `data/distil/*` and `data/expressive/*` scripts must be
  relocated or reviewed; decision on destination is part of migration.
- **One-off scripts:** under `runs/mita_clean_run1/eval20/`; stay with the run unless proven
  reusable.
- **`runs/eval_v2` environment:** `.venv` and `models` must be recreated outside runs after a
  parity check.
- **Publish mapping:** `scripts/publish_hf.sh` update is deferred to a later increment.
- **Configs:** reorganization is separate.
- **Release gate:** manual promotion with no automatic eval gate is accepted for now;
  revisit only if the owner requests it.
- **Evaluation publication:** no eval table is published (existing constraint).

---

## Addendum: Implementation status (2026-12-28)

The decision text above is preserved unchanged; its path examples and open items describe the
pre-migration state and remain historical. This addendum records what actually landed in the
repository and which items remain open.

### Actual layout

The ignored `artifacts/` root now contains `inputs/{raw,dataset,expressive,distil,eval}`,
`derived/{omni,omni_v2,piper}`, `runs/{train,data_quality,distil_piper,eval}`,
`models/<build-id>/`, `releases/`, `cache/eval_v2/`, `scratch/`, and `logs/`. Tracked frozen
`eval/`, `vendor/`, `configs/`, `requirements/`, and the project `.venv/` stay at the repository
root. Old root `data/`, `runs/`, `models/`, `models_compact_pruned/`, `models_gguf/`, `build/`,
`tmp/`, and `logs/` no longer exist.

- **Evaluation outputs** default under `artifacts/runs/eval/{audio,results}` (`run_eval.py`,
  `eval_gguf.py`); `mita.eval.extended` `measure`/`compare` outputs go to new directories under
  `artifacts/runs/eval/<name>`.
- **Eval environment and models** live in `artifacts/cache/eval_v2/`: `.venv`, `models/nisqa`,
  `models/tts_eval_models`, and local provenance records (`requirements.txt`,
  `requirements.lock`, `PROVENANCE.md`, `SHA256SUMS`). The tracked install pin list is
  `requirements/eval_v2.txt`.
- **Model builds** live in `artifacts/models/<build-id>/` in the exact HF publish layout plus
  private `build.json`; build logs default to `artifacts/logs/model_builds/`.
- **Code in old artifact directories** was relocated: `mita/distil/*` (including
  `fish_routerai_probe.py`), `mita/expressive/*`, and docs under `docs/distil/`; no code stays
  under `artifacts/`.
- Central path access lives in `mita/paths.py` (stdlib-only, no import side effects); defaults
  across the `mita` package resolve through it.

### Environments and GPU evaluation policy

- **Project `.venv`**: CPU-only (faster-whisper, CTranslate2 CUDA DLLs for WER, audit, HF CLI);
  no torch. **Vendor `vendor/OmniVoice/.venv`**: torch `2.8.0+cu128` for training, model
  build/merge, GGUF conversion, and runtime. **Isolated GPU eval env**
  `artifacts/cache/eval_v2/.venv`: Python 3.12, torch/torchaudio `2.8.0+cu128`. Torch is never
  installed into the project `.venv`.
- **No silent CPU/int8 fallback:** `mita/eval/wer.py` and `mita/data/transcribe_stt.py` require
  CUDA by default and fail loudly on CUDA init/first-operation failure;
  `transcribe_stt --device cpu` is the explicit opt-in.
- **Extended speaker/NISQA** backends load safely on CPU, then move models/tensors to CUDA. If
  CUDA is unavailable they report `unavailable:<component>:cuda_unavailable` instead of falling
  back; metadata records `device: cuda` and `cpu_fallback: false`.
- **GGUF evaluation** (`eval_gguf.py`) defaults to the CUDA package binary inside the current
  release build and `--device CUDA0`. A missing default CUDA binary fails loudly; another
  backend/package requires explicit `--tts-bin` and `--device`.

### Release pointer, promotion, and build lifecycle

- **Release pointer and records:** `artifacts/releases/current.json` and
  `artifacts/releases/<release-id>.json` use `schema_version: 1` with `release_id` and
  `build_id` (records additionally carry `created`, `promotion: "manual"`, optional `evidence`
  and `note`). `mita.paths.current_*` resolves the pointer lazily and raises on missing/invalid
  pointers. Current values: release `r16-2400` → build `20261226T000208Z-r16-s2400`.
- **Manual promotion only:** no automatic evaluation gate; the owner chooses the build and
  writes the release record/pointer. Promoted builds (any build named by a release record or
  the pointer) are immutable: rebuild/merge/compact/prune/convert/package/finalize refuse
  overlapping targets and require a new build ID.
- **Two-phase `build.json`:** `rebuild_models` writes `status: "incomplete"` after its outputs
  verify (binaries may not exist yet); `mita.model.build_manifest finalize` validates the full
  layout and package `VERSION.txt`/`SHA256SUMS.txt`, verifies the rebuild-stage payload hashes,
  allows additions only under `build/`, and atomically writes `status: "complete"` with a fresh
  `inventoried_at`. `finalize` is dry-run unless `--yes`, refuses promoted/already-complete
  builds, and `--legacy` is a one-time path only when no manifest exists.
- **Validation gate:** `mita.model.build_manifest validate --build-dir <dir>` (full hashes by
  default, `--quick` skips content hashing) validates the complete manifest, exact inventory,
  layout, package checksums, and hashes; `publish_hf.sh` runs it before both dry-run and upload.
- **Explicit packaging destination:** `mita.build.build_omnivoice_cpp --package DIR` requires an
  explicit leaf directory (for example
  `artifacts/models/<new-build-id>/build/<platform>-<arch>/cuda`); there is no implicit default,
  and promoted/protected destinations are refused. Packaging writes binaries plus `VERSION.txt`
  and `SHA256SUMS.txt`.
- **`build/README.md` has a tracked canonical source:** packaging still does not generate it.
  The tracked `docs/build/README.md` is a byte-identical copy of the promoted build's
  `build/README.md` (sha256 `c735a737a053933293eefd2422cc21e7db042c706d49061ae87244e6b2452db9`);
  for a new build copy it to `<build-dir>/build/README.md` before `finalize`/publishing, which
  require a non-empty file. The model card `<build-dir>/README.md` is copied from
  `docs/hf/README.md` by `rebuild_models`.

### Provenance

- `build.json` carries `schema_version`, `build_id`, `status`, `created_at`, `inventoried_at`,
  `provenance` (`status`, `origin`, `source`, `base`, `transformations`, `tool_revisions`,
  optional `recorded`/`verified` blocks, `limitations`), and `files`. `files` covers only the
  public payload (hash + bytes per build-relative POSIX path) and excludes `build.json`.
- Recorded historical claims (from `*_meta.json` / `merge_meta.json`) are kept separate from
  values independently verified now; recorded values are never silently promoted to verified,
  and missing values stay null/absent.
- The current migrated build is `provenance.status: partial`, `origin: legacy_migration`:
  all 56 public files and binary package checksums were hashed at finalize time, while
  source/base lineage is cross-checked against existing metadata only. Its source checkpoint
  `mita_clean_run1/checkpoint-2400` is unavailable (deleted under retention); adapter hashes and
  config remain recorded metadata. The base snapshot was not re-hashed. Historical metadata
  containing legacy repo-root paths is preserved verbatim; the public payload was not rewritten.
- **Evaluation identity linkage (implemented 2026-12-28):** `run_eval` and `eval_gguf` result
  JSON carry an optional `evaluation_identity` block (`schema_version: 1`; kinds `build`,
  `checkpoint`, `standalone`) linking the result to a build manifest, a LoRA checkpoint, or
  standalone weight fingerprints. `mita.eval.extended measure` validates the block from the
  input result against its embedded `generation` and copies it into `run.json` (legacy results
  without it remain valid and omit it); `compare` reports `identity_linkage` per variant across
  seeds (`ok|partial|unavailable|drift`), fails with exit 2 on conflicts, and reports a
  manifest-only change as `build_manifest_changed` drift without affecting strictness. Release
  evidence remains optional and free-form under manual promotion: there is no automated release
  gate or evidence validator; an optional documentation-only reference convention (repo-relative
  eval record path, record SHA-256, `build_id`) is in `docs/eval-extended.md`.

### Retention (actual result)

- Deleted: the other 18 checkpoints (`mita_clean_run1`: 12, including `checkpoint-2400`;
  `mita_clean_r32_run1`: 6) and `soup-121624`.
- Retained: only `artifacts/runs/train/mita_v2_base_run1/checkpoint-2800`. It is not the source
  of the current release; the current release cannot be rebuilt from its source checkpoint.
- Piper distillation is paused until the final GPU-model release; its data and runs are kept.

### Historical compatibility and exceptions

- **Frozen `eval/` is read-only.** Derived `baseline.json` is written under the selected results
  directory (`<results_dir>/baseline.json`), not `eval/baseline.json`. `speaker_sim --make-refs`
  requires `--make-refs-out` outside `eval/` and never overwrites `eval/sim_refs.json`, even with
  `--force`. Eval writers validate variant names as single safe path components and refuse
  writes into frozen `eval/`, `artifacts/inputs`, `artifacts/derived`, `artifacts/releases`,
  the builds root and promoted builds, code/tracked roots, and secret-file names.
- **Legacy `data/` resolution for frozen refs:** `eval/sim_refs.json` is untouched and still
  stores historical `data/raw/finetune/audio/...` paths. At read time the code resolves them to
  `artifacts/inputs/raw/...` while hashing the original path string, so historical
  `refs_sha256` values remain stable.
- **Historical audit `run.json` path-rewrite exception:** the historical audit runs
  `20261227T174538Z-core` and `20261227T182906Z-derived` had paths in their `run.json` rewritten
  to the `artifacts/` layout during migration; other historical files (for example the derived
  run's `policy.json` and `report.md`) still carry `data/dataset`. This was a one-off migration
  exception, not a precedent: historical runs and reports are otherwise not rewritten.
- **Historical eval references:** `artifacts/runs/eval/server_reference/` is the read-only
  historical CPU reference from work-ai; `v1_2400`/`v1_2400_report` and other pre-migration run
  artifacts keep old paths/CPU context. Current eval code requires CUDA.
- **Historical `--refs` drift:** the 2026-12-24 result JSONs under
  `artifacts/runs/train/mita_clean_run1/eval20_step64/` recorded
  `sim.refs.sim_refs_sha256` from the pre-`dd68c3f` `eval/sim_refs.json` (`data/finetune/...`);
  commit `dd68c3f` rewrote 61 paths to `data/raw/...` and changed the frozen file hash
  (`f1e57e98...e0d928` recorded vs `c3b20585...e3d138` on disk; `refs_sha256` also differs,
  `1c01016a...` vs `8d09f99d...`). Frozen `eval/` is unchanged versus HEAD and the historical
  result JSONs were not rewritten. `measure --refs eval/sim_refs.json` on those results exits 2
  with `refs file sha256 mismatch`; the real run was done without `--refs`, and `compare` stays
  strict via the recorded `sim_refs_recorded` signature. See `docs/eval-extended.md`.
- **Old ADRs:** `docs/adr/0001-model-compression.md` and `0002-single-voice-gguf-compression.md`
  keep their old path names as historical records.

### Wrapper contract

`scripts/_common.sh` exposes `mita_run <vendor|project> <module> "$@"`: it resolves the repo
root and `cd`s into it (relative argument paths are repo-root-relative), checks that the chosen
venv interpreter exists, and `exec`s `python -m <module>` with arguments, exit codes, and
signals forwarded unchanged. Python modules own flags, defaults, and safety. Flat wrappers:
`rebuild_models.sh` and `train.sh` (vendor; dry-run default, `--yes` to execute),
`run_eval.sh` and `generate.sh` (vendor; execute directly), `audit.sh` (project; writing
subcommands dry-run default, `--yes` to write), plus standalone `publish_hf.sh` /
`publish_data_hf.sh` (dry-run default, `--yes` to upload). Invoke as
`bash scripts/<name>.sh ...`; do not inject extra flags.

### Publishing semantics

- **Model (`scripts/publish_hf.sh`):** default build comes from `artifacts/releases/current.json`;
  `--build BUILD_ID` or `--release RELEASE_ID` selects explicitly (empty/repeated/conflicting
  selectors rejected). Full `build_manifest validate` must pass before dry-run printing or
  upload; provenance `verified`/`partial`/`unknown` is accepted and there is no eval gate. Only
  the 5 allowlisted items are uploaded from `artifacts/models/<build-id>/`: `models/`,
  `models_compact_pruned/`, `models_gguf/`, `build/`, `README.md`. `build.json` and any other
  files are never uploaded. Dry-run by default; `--yes` checks auth and uploads in order,
  aborting on the first failure (re-run resumes).
- **Dataset (`scripts/publish_data_hf.sh`):** private dataset repo only (default
  `illeniumx/mita`; the model repo is rejected). Uploads exactly 8 subtrees to the old remote
  layout under `data/`: `artifacts/inputs/{raw,dataset,expressive,distil,eval}` →
  `data/{...}` and `artifacts/derived/{omni,omni_v2,piper}` → `data/{...}`. Runs, models,
  cache, scratch, logs, releases, and code are never uploaded. Guards refuse `.env`/`.env.*`
  under sources, pass `--exclude '.env'`/`'**/.env'`, and require the target to exist as a
  private dataset repo. Uploads are per-subtree and idempotent. Manifests inside the uploaded
  trees contain local `artifacts/...` paths while the remote layout stays `data/...`; restoring
  requires mapping `data/<name>` back to `artifacts/inputs/<name>` or `artifacts/derived/<name>`
  and is not a directly runnable checkout.

### Follow-up resolutions

- **Training configs restored:** `configs/train_config_smoke.json`, `train_config_mita.json`,
  `train_config_mita_v3.json`, `data_config.json`, and `data_config_v3.json` were restored (from
  before `c27c5f2`); the data configs point to
  `C:/develop/omnivoice-lora/artifacts/derived/omni/shards/{train,dev}/data.lst` and stale
  old-prefix paths inside those shard lists were repaired. `lt.check_data` passes for both data
  configs; `launch_train` dry-run preflight passes for all modes (`--smoke`, `--full`, `--v3`,
  `--clean`, `--clean-r32`); `tests/test_launch_train.py` passes. Legacy `--v3` keeps
  `init_from_checkpoint` at the removed `models_warmstart`: its config check passes, but
  warm-start training is unavailable after retention.
- **Stress adapter default fixed:** `R32_ADAPTER_DEFAULT` and the dead checkpoint-1200 path were
  removed. `--r32-adapter DIR` is optional, explicit-only, and must be an existing directory
  (invalid paths fail fast before any target dir/write). Without it the probe models are
  `r16-2400` and `clean-base`; `r32-1200` is skipped and recorded via
  `skipped_models: ["r32-1200"]` / `skipped_models_note` in the plan, `settings.json`, and
  `run.json` metadata/summary. With a valid directory `r32-1200` is included. See
  `docs/audit.md`.
- **Real GPU eval verified (2026-12-28):** on RTX 3060 Ti in `artifacts/cache/eval_v2/.venv`
  (torch/torchaudio `2.8.0+cu128`), `measure --write` produced
  `artifacts/runs/eval/gpu_1200_step64/` and `gpu_2400_step64/` from `eval20_step64` (20 phrases,
  seed 1234; dev profiles `ok`, game 28/28, teacher 119/119; only errors are 20×
  `not_applicable:speaker:drift_short_duration` per run), and `compare --write` produced
  `artifacts/runs/eval/gpu_1200_vs_2400/` with baseline `lora-1200`,
  `comparability.status: "ok"`, `strict: true`, `not_strict_reasons: []`, `n_pairs: 20`,
  `comparability.seeds: [1234]`. These artifacts were produced on historical result JSONs without
  `evaluation_identity`; their `run.json`/`comparison.json` carry no identity blocks. Details
  in `docs/eval-extended.md`.

### Deferred / outstanding

- **Test environment split:** the project test suite (`.venv`) baseline is
  `991 passed, 4 skipped, 3 failed` (`100 subtests passed`); the only failures are 3
  `tests/test_eval_extended_audio.py` tests that require torch/NISQA and pass in the GPU eval
  env with `EXTENDED_AUDIO_*` variables. The launch-train test no longer fails. Keep project
  and GPU test runs separate.
- **Legacy `run_mita`:** broken (points at the deleted `models_compact` dir); use
  `mita.runtime.run_mita_bf16` or the OpenAI-compatible server instead.
- **work-ai CPU reference:** historical only; current eval code requires a CUDA host.
- **God-file splits:** accepted as a separate decision in
  `docs/adr/0004-god-file-splits.md`; slices 0–1 are authorized initially and later slices are
  evidence-driven after reassessment.
- **Configs reorganization:** still separate from this migration.
