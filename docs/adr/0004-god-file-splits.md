# ADR-0004: Incremental splits of oversized workflow modules

- **Status:** Accepted · **Date:** 2026-12-28 · **Decided:** 2026-12-28
- **Decision:** **Option A** — extract feature boundaries into sibling modules one reversible
  change at a time, keeping the original module as a facade/CLI; start with
  `mita/eval/extended.py`. Slices 0 and 1 are authorized for initial implementation; later
  slices are evidence-driven after reassessment.
- **Scope:** module boundaries and review policy for oversized workflow modules. Docs-only
  decision record — no code, tests, configs, or artifacts changed. No schema, CLI, rounding,
  ordering, hash, filename, or output-contract changes.
- **Related:** `docs/adr/0003-artifact-layout.md` (migration step 8; addendum
  § Deferred / outstanding — God-file splits), `MEMORY.md`

## Context

Several workflow modules have grown past 1,000 lines and mix unrelated responsibilities. The
largest, `mita/eval/extended.py` (3,571 lines), combines the `measure` and `compare` workflows
with input validation, measurement, profile statistics, comparison, report rendering, and
identity integration.

The split is about smaller independently understandable responsibilities, not an arbitrary line
limit. Forcing a global line cap or a package rewrite would add review cost and regression risk
without reducing coupling. The repository also has real boundaries worth leaving intact:
`extended_audio.py`, `extended_common.py`, `extended_f0.py`, `extended_mos.py`,
`extended_speaker.py`, and `eval/identity.py` are cohesive modules, not leftovers.

## Decision

Adopt **Option A**: feature-boundary extraction with the original module kept as a facade/CLI.
Each change extracts one boundary independently and stays reversible by reverting that single
change. Existing callers, tests, and CLI entry points keep working throughout.

**Size policy (soft review trigger, not a hard limit):**

- **1,000 lines is a soft review trigger, not a mandatory maximum.** There is no CI gate.
- Reviewers request boundary justification for:
  - a new module over 1,000 lines;
  - substantial growth of an already oversized module;
  - adding another unrelated workflow to a facade.
- Unusually large functions are flagged in review as well.

**Authorization:**

- Initial implementation scope: **slices 0 and 1 only** — characterize current behavior, then
  extract `extended_text.py`.
- Subsequent slices proceed only after reassessment with evidence from the extracted boundaries.
- Approval of the approach is separate from blanket authorization to execute the whole roadmap.
- Rollback is reverting a single slice; there is no artifact migration.

## Options considered

| Option | Effort / risk | Effect | Verdict |
|---|---|---|---|
| **A. Incremental feature extraction with original facade** | M overall; S–M per change; low review cost per change | Preserves callers and CLI; isolates regressions; leaves some temporary compatibility imports and large orchestrators | **Chosen** |
| B. Layer-based package restructuring | L; high effort and review cost | Cleaner theoretical layering, but widespread import changes, circular-dependency risk, and CLI disruption | Rejected |
| C. Status quo + size/lint guard | S; low immediate cost | Avoids churn but leaves coupling in place | Supplement with A as a soft review guard; no new lint dependency, framework, or repo-wide package migration |

## Inventory and dispositions

Line counts are relative to `mita/` as of this decision.

| Module | Lines | Disposition |
|---|---:|---|
| `eval/extended.py` | 3,571 | **First priority.** Two workflows, validation, measurement, statistics, comparison, reporting, identity integration. |
| `audit/derive.py` | 1,805 | **Second priority.** Policy, decision reconciliation, derivation, rendering, persistence. Extract report rendering first, not the central loop. |
| `build/build_omnivoice_cpp.py` | 1,413 | Conditional. Toolchain discovery, build safety, packaging, CLI. |
| `model/rebuild_models.py` | 1,440 | Conditional, high risk. Environment discovery, planning, verification, transactional execution; keep `execute` and rollback together. |
| `model/build_manifest.py` | 1,327 | Conditional. Manifest contract, package inspection, legacy provenance, finalization; keep public constants/functions/imports compatible. |
| `audit/suites/stress.py` | 1,215 | Conditional. Model specs/provenance, RUAccent rows, probe analysis, audio templates; keep plan/run orchestration, worker injection, skipped-r32 default, and fail-fast explicit adapter. |
| `distil/generate_phrases.py` | 1,989 | Deferred. Piper is paused; clear boundaries but no active churn. |
| `distil/prepare_data.py` | 1,653 | Deferred. Same reason. |

**Do not split now:**

- `distil/fish_routerai_probe.py` (1,385) — standalone exploratory probe.
- `eval/identity.py` (1,171) — new cohesive contract; let the API settle.
- `audit/checks/technical.py` (1,169) — cohesive; revisit if responsibilities diverge.
- `distil/train_piper.py`, `distil/build_piper_dataset.py` — Piper paused.
- `audit/pipeline.py`, `model/prune_text_vocab.py`, `model/build_compact_model.py`,
  `data/extract_audio.py`, and smaller modules — no demonstrated need.
- Keep the existing `eval/extended_audio.py`, `extended_common.py`, `extended_f0.py`,
  `extended_mos.py`, and `extended_speaker.py` intact; they are meaningful boundaries.

## `eval/extended.py` boundaries

Candidate destinations, not all required. Keep `mita/eval/extended.py` as the supported
facade/CLI and use flat `extended_*.py` siblings; do not replace it with a package.

| Destination | Symbols / responsibilities | Notes |
|---|---|---|
| `extended.py` | `build_parser`, `main`, `run_measure`, `run_compare`, output dir safety, `_write_outputs`, lazy `_load_audio_metrics_class` | Orchestration + CLI. |
| `extended_core.py` | `ExtendedError`, constants, numeric predicates, JSON/hash/statistics helpers | Dependency-light shared primitives. Do not use `extended_common.py` as a dumping ground; it imports NumPy and audit schema helpers. |
| `extended_text.py` | `_word_align`, `_text_flags`, `_char_levenshtein`, `_cer_counts` | Slice 1. Exact text flags, alignment, CER. |
| `extended_inputs.py` | `_validate_measure_inputs`, `_validate_result_identity`, `_recorded_sim_refs`, `_validate_refs` | Validation order, messages, hashes, dry-run preserved. |
| `extended_measure.py` | `_build_measurement_rows`, `_summarize_measure_rows`, timestamp checks, embedding encoding, measurement wrappers | Keep output parity. |
| `extended_profiles.py` | `_validate_profile_inputs`, profile signatures/grouping/rates, `_build_profiles_doc` | `_profiles_content_signature` callable by compare without audio initialization. |
| `extended_compare_inputs.py` | `_load_embedding_vectors`, `_load_compare_run`, synthesis/model/ref signatures, `_check_comparability`, `_check_identity_linkage` | Run loading and comparability checks. |
| `extended_compare.py` | `_run_summary`, `_flatten_summary`, profile differences, seed/embedding consistency, `_paired_comparison`, `_compare_runs`, aggregation | Comparison logic. |
| `extended_report.py` | `_render_report`, `_md_escape`, `_fmt_num`, `_fmt_count`, `_is_profile_report_metric`, `PROFILE_REPORT_ENERGY_METRICS` | Byte-identical Markdown. |

**Dependency direction:**

- facade → inputs → identity
- measure → text
- profiles
- compare → compare_inputs → identity
- report
- shared → core
- optional audio → existing `extended_audio.py` and siblings

No extracted module imports the facade. Keep lazy optional imports. Keep identity semantics in
`eval/identity.py` and extract only workflow glue; identity conflicts/drift/missing versus
strict comparability stay distinct.

**Compatibility traps:**

- Direct-script bootstrap (`if __package__ in (None, "")`).
- `build_parser` uses `description=__doc__`.
- Tests import `_cer_counts`, `_pct_or_none`, `_profile_text_rates`, `_text_flags`, and constants
  from `extended`.
- Tests patch `extended.FROZEN_ROOTS`, `extended._load_audio_metrics_class`, and optional audio
  modules. A re-exported variable does not redirect moved functions' global lookups; keep
  ownership at the facade or pass dependencies at the call site.
- No changes to schema, rounding, ordering, timestamps, hashes, output filenames, or CLI help.

## Other candidates

| Module | Candidate boundaries | Notes / risks |
|---|---|---|
| `audit/derive.py` | Policy/trailing punctuation; manual decisions/overrides; report rendering; serialization/run writing | Risks: override precedence, deterministic split ordering, journal interpretation, write-new-run. Extract report first. |
| `distil/generate_phrases.py` (deferred) | Phrase rules/pool; target allocation/selection; chat payload/parsing/transport; summaries | Tests patch `_urlopen`, `load_dotenv`, sleep. |
| `distil/prepare_data.py` (deferred) | Source selection/IDs; TTS request/cost; manifest/resume validation/durable writes; summaries | Tests patch `ROOT`, `_urlopen`, `atomic_write_bytes`. |
| `model/rebuild_models.py` | Source/base resolution; runtime/GGUF discovery; command planning; verification/provenance | Keep `execute` and rollback together; failure-injection tests patch probes, tool execution, removal, report. |
| `build/build_omnivoice_cpp.py` | MSVC/CUDA discovery; CMake/backend configuration; destructive-path guards; package metadata/checksums | — |
| `model/build_manifest.py` | Package/version/checksum inspection; legacy provenance; schema/topology validation | Keep import compatibility, incomplete/complete transitions, promoted-build protection, private manifest rules. |
| `audit/suites/stress.py` | Model specs/provenance; RUAccent rows; probe analysis; generation/listening templates | Keep orchestration, worker injection, skipped-r32 default, fail-fast behavior. |

Do not merge the two distillation clients into a shared transport abstraction merely because
their utilities look similar.

## Roadmap

Slices are independently shippable and revertible. Sizes describe review scope, not calendar
time.

| Slice | Work | Scope / risk | Status |
|---|---|---|---|
| 0 | Characterize CLI, deterministic outputs, and failure paths before moving code | S / low | **Authorized now** |
| 1 | Extract `extended_text.py` only: exact text flags, alignment, CER; facade imports; measure output parity | S / low | **Authorized now** |
| 2 | Shared numeric/core primitives | S / low | Later |
| 3 | `extended_report.py`, including report metric filtering; byte-identical Markdown across strict/non-strict/missing/identity cases | M / low | Later |
| 4 | Measure input validation + refs/identity adapter; validation order, messages, hashes, dry-run | M / medium | Later |
| 5 | Shared measurement wrappers, then profiles separately; signature/embedding/optional-dependency parity | M each / medium | Later |
| 6 | Measurement rows and summaries | M / medium | Later |
| 7 | Compare loading, then comparability/identity checks separately | M each / medium–high | Later |
| 8 | Compare summaries, deltas, and document assembly separately | M–L / medium–high | Later |
| 9 | Reassess; optionally audit derive report, then policy | S–M / medium | Later |

Slice 0 characterizes current behavior (baseline snapshots, negative cases, existing tests).
Reassess after slices 3 and 8. Later, revisit active build, model, and stress boundaries
individually. Stop when workflows have clear owners and changes are localized; a remaining
cohesive orchestrator over 1,000 lines is acceptable.

## Verification, rollback, and guardrails

Per slice:

- **Characterize before moving:** use synthetic fixtures, stubbed audio/network/tools, and fixed
  clocks/paths; compare the same invocation before and after.
- **Preserve observable behavior:** help text, stdout, stderr, exit codes, dry-run behavior,
  refusals, and deterministic bytes. For `extended`: `run.json`, `measurements.jsonl`,
  `profiles.json`, optional `embeddings.npy`, `comparison.json`, `report.md`.
- **Prove safety:** dry-run writes nothing and does not load unnecessary optional dependencies;
  protected, frozen, overlapping, and promoted targets are refused. No real API calls, model
  rebuilds, release changes, or frozen-asset updates.
- **Targeted tests:** `test_eval_extended*`, `test_eval_identity`, `test_eval_guard`,
  `test_eval_frozen_assets`; audit `test_audit_*`; distil tests when resumed;
  `test_rebuild_models`, `test_build_manifest`, `test_build_omnivoice_cpp`.
- **Full checks:** Ruff plus full project-venv pytest compared to the baseline
  `991 passed, 4 skipped, 3 known torch/NISQA failures`. No new failures or unexplained skips.
- **Hard constraints:** never install torch in the project venv, never weaken tests, mechanical
  moves only; no schema, CLI, or feature changes and no unrelated cleanup.
- **Rollback:** revert the single slice; no artifact migration is needed.

## Consequences and open items

**Consequences**

- Callers and CLI stay stable while responsibilities move into smaller sibling modules.
- Review stays scoped to one boundary per change, with a soft 1,000-line trigger replacing any
  hard lint gate.
- Some facades keep compatibility imports and large orchestrators until later slices; that is
  acceptable while boundaries stay clear.

**Open / deferred**

- Slice 0 and slice 1 implementation is authorized; later slices await reassessment.
- Piper distillation splits (`generate_phrases.py`, `prepare_data.py`) are deferred while Piper
  is paused.
- Conditional splits (`build_omnivoice_cpp.py`, `rebuild_models.py`, `build_manifest.py`,
  `stress.py`, and `audit/derive.py`) are not scheduled; revisit individually when churn or
  evidence justifies them.
- No code, tests, configs, or artifacts were changed by this ADR.
