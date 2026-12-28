"""Version 1 inference baseline phrases, baseline parameters and single-factor plan.

The phrases are independent from the frozen ``eval/`` assets. The baseline mirrors the
historical reference recipe (r16-2400, BF16, instruct ``mita``, ``ru``, 64 steps,
guidance 2.0, t_shift 0.1, seed 1234) and calls the production server generation path
with the seed passed literally (not the ``generate.py`` ``seed_base * 1000 + index`` formula).
Future factor comparisons are recorded in ``plan.json`` only; they are not run in V1.0.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from mita.audit.schema import DEFECT_CODES, VERDICTS

DATASET_ID = "inference-v1"
PLAN_ID = "inference-plan-v1"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

PHRASE_CATEGORIES = (
    "short",
    "interjection",
    "question",
    "consonant_clusters",
    "emotional",
    "numbers_names",
    "numbers",
    "long",
    "neutral",
)

LONG_PHRASE_TEXT = (
    "Сегодня утром я долго стояла у окна и смотрела, как медленно светает над старым парком. "
    "Город ещё спал, и только редкие машины проезжали по пустой улице, нарушая тишину. "
    "Я думала о том, что скоро всё изменится, и не знала, радоваться этому или немного бояться. "
    "На кухне тихо гудел холодильник, а чай в чашке давно остыл и покрылся тонкой плёнкой. "
    "Я взяла телефон, посмотрела на время и поняла, что уже опаздываю. "
    "Пришлось быстро собраться, надеть пальто и выбежать на улицу, где ветер сразу же ударил в лицо холодом. "
    "По дороге я вспомнила, что забыла зонт, но возвращаться было поздно. "
    "На автобусной остановке стояли несколько человек, и все они молча смотрели в одну сторону. "
    "Наконец автобус подъехал, двери открылись, и я шагнула внутрь, радуясь, что успела. "
    "Всю дорогу я смотрела в окно и улыбалась своим мыслям, а потом наконец решилась позвонить тебе "
    "и рассказать обо всём, что случилось за эти дни."
)


def builtin_phrases() -> list[dict[str, Any]]:
    """Return fresh copies of the inference-v1 phrase list."""
    rows = [
        ("inf-01", "Ага, понятно.", "short"),
        ("inf-02", "Ой! Да ладно?", "interjection"),
        ("inf-03", "Почему ты опять молчишь?", "question"),
        ("inf-04", "И как ты собираешься объяснить это маме?", "question"),
        ("inf-05", "Взгляд сквозь стекло встретил странный всплеск.", "consonant_clusters"),
        ("inf-06", "Шерсть пса вздрогнула от резкого скрипа.", "consonant_clusters"),
        ("inf-07", "Да как ты смеешь так со мной говорить?!", "emotional"),
        ("inf-08", "Ура, наконец-то ты пришла!", "emotional"),
        ("inf-09", "Позвони Марии в 18:45, ладно?", "numbers_names"),
        ("inf-10", "Мне нужно 25 рублей до вторника.", "numbers"),
        ("inf-11", LONG_PHRASE_TEXT, "long"),
        ("inf-12", "Хорошо, я подумаю до вечера и потом скажу тебе точно.", "neutral"),
    ]
    return [{"case_id": case_id, "text": text, "category": category} for case_id, text, category in rows]


def validate_phrases(phrases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(phrases, list) or not phrases:
        raise ValueError("phrase list is empty")
    seen: set[str] = set()
    for row in phrases:
        if not isinstance(row, dict):
            raise ValueError("phrase row must be a JSON object")
        case_id = row.get("case_id")
        if not isinstance(case_id, str) or not _SAFE_ID_RE.fullmatch(case_id) or ".." in case_id:
            raise ValueError(f"invalid phrase case_id: {case_id!r}")
        if case_id in seen:
            raise ValueError(f"duplicate phrase case_id: {case_id}")
        seen.add(case_id)
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{case_id}: text must be a non-empty string")
        category = row.get("category")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"{case_id}: category must be a non-empty string")
        if category not in PHRASE_CATEGORIES:
            raise ValueError(f"{case_id}: unknown category {category!r}")
    return phrases


def load_phrases_file(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read phrases file {source}: {exc}") from exc
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{source}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"{source}:{line_no}: expected a JSON object")
        rows.append(
            {
                "case_id": raw.get("case_id", raw.get("id")),
                "text": raw.get("text"),
                "category": raw.get("category", "neutral"),
            }
        )
    return validate_phrases(rows)


# --------------------------------------------------------------------------- #
#  Baseline recipe (historical reference; seed is the literal API seed)
# --------------------------------------------------------------------------- #

BASELINE: dict[str, Any] = {
    "model_label": "r16-2400",
    "model_path": "models",
    "dtype": "bfloat16",
    "runtime": "python",
    "mode": "instruct",
    "instruct": "mita",
    "language": "ru",
    "num_step": 64,
    "guidance_scale": 2.0,
    "t_shift": 0.1,
    "seed": 1234,
    "speed": 1.0,
    "duration": None,
    "denoise": True,
    "preprocess_prompt": True,
    "postprocess_output": True,
    "layer_penalty_factor": 5.0,
    "position_temperature": 5.0,
    "class_temperature": 0.0,
    "chunk_duration": 15.0,
    "chunk_threshold": 30.0,
    "batch": 1,
    "wav_subtype": "FLOAT",
    "wav_note": "uncompressed IEEE float32 WAV written directly from model float32 output (lossless vs model output)",
    "seed_note": (
        "literal seed passed as the /v1/audio/speech 'seed' field and fix_random_seed(seed); "
        "NOT the mita.runtime.generate seed_base*1000+index formula"
    ),
    "generation_path": (
        "mita.runtime.openai_protocol.parse_speech_request -> mita.runtime.openai_server.SpeechService._generate"
    ),
}


def build_plan() -> dict[str, Any]:
    """Return the single-factor comparison plan (baseline executed, rest planned)."""
    baseline_factors = {
        "model": "r16-2400",
        "num_step": 64,
        "guidance_scale": 2.0,
        "seed": 1234,
        "dtype": "bfloat16",
        "mode": "instruct",
        "runtime": "python",
    }
    factors = [
        {
            "factor": "model",
            "baseline": baseline_factors["model"],
            "variants": [
                {
                    "value": "r16-2400",
                    "role": "baseline",
                    "v1_0_status": "executed",
                    "notes": (
                        "current build full merged model dir loaded as bfloat16; instruct 'mita' "
                        "(whitelist patched in memory)"
                    ),
                },
                {
                    "value": "clean-base",
                    "role": "variant",
                    "v1_0_status": "planned",
                    "notes": (
                        "k2-fsa/OmniVoice snapshot 3fc979d1cd72492cd679c5ac2611e0d7ac047ba1; do NOT pass "
                        "unsupported instruct 'mita' — use a stock instruct (e.g. 'female, young adult') "
                        "or compare in a common clone mode with the same reference"
                    ),
                },
                {
                    "value": "r32-1200",
                    "role": "variant",
                    "v1_0_status": "planned",
                    "notes": (
                        "base snapshot + artifacts/runs/train/mita_clean_r32_run1/checkpoint-1200 "
                        "LoRA adapter merged locally"
                    ),
                },
            ],
        },
        {
            "factor": "num_step",
            "baseline": baseline_factors["num_step"],
            "variants": [
                {"value": step, "role": "baseline" if step == 64 else "variant",
                 "v1_0_status": "executed" if step == 64 else "planned"}
                for step in (16, 32, 48, 64)
            ],
        },
        {
            "factor": "guidance_scale",
            "baseline": baseline_factors["guidance_scale"],
            "variants": [
                {"value": scale, "role": "baseline" if scale == 2.0 else "variant",
                 "v1_0_status": "executed" if scale == 2.0 else "planned"}
                for scale in (1.5, 2.0, 2.5)
            ],
        },
        {
            "factor": "seed",
            "baseline": baseline_factors["seed"],
            "variants": [
                {"value": seed, "role": "baseline" if seed == 1234 else "variant",
                 "v1_0_status": "executed" if seed == 1234 else "planned"}
                for seed in (1234, 2345, 3456)
            ],
            "notes": "predefined fixed seeds; repeat a phrase across seeds to measure seed dependence",
        },
        {
            "factor": "dtype",
            "baseline": baseline_factors["dtype"],
            "variants": [
                {"value": "bfloat16", "role": "baseline", "v1_0_status": "executed"},
                {
                    "value": "float32",
                    "role": "variant",
                    "v1_0_status": "planned",
                    "notes": "only if it fits 8 GB VRAM (likely not for the full model); measure before running",
                },
            ],
        },
        {
            "factor": "mode",
            "baseline": baseline_factors["mode"],
            "variants": [
                {"value": "instruct", "role": "baseline", "v1_0_status": "executed"},
                {
                    "value": "clone",
                    "role": "variant",
                    "v1_0_status": "pending_decision",
                    "notes": (
                        "one shared owner-approved reference audio + transcript for all compared models; "
                        "see pending decision clone_reference (do not borrow frozen eval assets by default)"
                    ),
                },
            ],
        },
        {
            "factor": "runtime",
            "baseline": baseline_factors["runtime"],
            "variants": [
                {"value": "python", "role": "baseline", "v1_0_status": "executed"},
                {
                    "value": "gguf",
                    "role": "variant",
                    "v1_0_status": "planned",
                    "notes": "comparable GGUF build needs its own isolated tool env; planned only, not run in V1.0",
                },
            ],
        },
    ]
    comparisons = [
        {
            "comparison_id": f"{factor['factor']}_sweep",
            "factor": factor["factor"],
            "hold_constant": {key: value for key, value in baseline_factors.items() if key != factor["factor"]},
            "variants": [variant["value"] for variant in factor["variants"]],
            "status": "planned" if factor["factor"] not in ("mode", "runtime") else "pending_decision",
        }
        for factor in factors
    ]
    return {
        "schema_version": 1,
        "plan_id": PLAN_ID,
        "dataset_id": DATASET_ID,
        "baseline": dict(BASELINE),
        "v1_0_scope": {
            "executed": ["baseline: r16-2400, instruct, bfloat16, seed 1234, 12 independent phrases"],
            "planned_only": [factor["factor"] for factor in factors if factor["factor"] != "model"],
            "note": "only the baseline runs in V1.0; no factor sweep is executed",
        },
        "factors": factors,
        "comparisons": comparisons,
        "pending_decisions": [
            {
                "id": "clone_reference",
                "status": "pending",
                "question": "Which reference audio + transcript should all clone-mode comparisons share?",
                "options": [
                    "owner picks a clean reference clip (not a frozen eval asset)",
                    "owner approves reusing an existing eval reference for diagnostics only",
                ],
                "recommended": "owner picks one approved non-frozen reference clip and its verified transcript",
            },
            {
                "id": "gguf_runtime",
                "status": "pending",
                "question": "Which GGUF quantization/runtime matches Python output closely enough for comparison?",
                "recommended": "keep GGUF planned only until a Python-side baseline is categorized",
            },
            {
                "id": "fp32_memory",
                "status": "pending",
                "question": "Does fp32 fit the 8 GB local GPU or should the fp32 comparison run on CPU?",
                "recommended": "test memory footprint before scheduling; do not force fp32 on GPU",
            },
            {
                "id": "manual_listening",
                "status": "pending",
                "question": "Owner listens to inference/audio/*.wav and fills inference/listening.jsonl",
                "recommended": "review every baseline phrase for A/B/F/H with timestamps before factor sweeps",
            },
        ],
        "manual_steps": [
            "Listen to every WAV in inference/audio/ and mark verdict/defects/timestamps in inference/listening.jsonl.",
            "Record any A/B/F/H symptom with its position and the phrase id before changing factors.",
        ],
        "constraints": {
            "device": "local RTX 3060 Ti 8 GB",
            "one_heavy_process_at_a_time": True,
            "offline": True,
            "single_factor_changes": True,
            "full_cross_product_forbidden": True,
        },
    }


def validate_plan(plan: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(plan, dict):
        raise ValueError("plan must be a JSON object")
    for key in ("schema_version", "plan_id", "dataset_id", "baseline", "factors", "comparisons", "pending_decisions"):
        if key not in plan:
            raise ValueError(f"plan missing key {key!r}")
    factor_names = [entry.get("factor") for entry in plan["factors"]]
    expected = ["model", "num_step", "guidance_scale", "seed", "dtype", "mode", "runtime"]
    if factor_names != expected:
        raise ValueError(f"plan factors mismatch: {factor_names!r} != {expected!r}")
    baseline = plan["baseline"]
    for factor in plan["factors"]:
        name = factor["factor"]
        values = [variant.get("value") for variant in factor.get("variants", [])]
        if not values:
            raise ValueError(f"factor {name!r} has no variants")
        baseline_key = "model_label" if name == "model" else name
        if baseline.get(baseline_key) not in values:
            raise ValueError(f"baseline value for {name!r} missing from variants")
        if sum(1 for variant in factor["variants"] if variant.get("role") == "baseline") != 1:
            raise ValueError(f"factor {name!r} must mark exactly one baseline variant")
    if not plan["pending_decisions"]:
        raise ValueError("plan must record pending decisions")
    return plan


def listening_template_row(case_id: str, wav_relative: str) -> dict[str, Any]:
    """Empty manual listening row; verdicts/defect codes reuse the audit schema."""
    return {
        "case_id": case_id,
        "wav": wav_relative,
        "verdict": None,
        "verdict_options": list(VERDICTS),
        "defects": [],
        "defect_codes": list(DEFECT_CODES),
        "defect_schema": {"code": "A|B|F|H", "start_s": "float", "end_s": "float", "note": "string"},
        "comment": None,
        "listener": None,
        "reviewed_at": None,
    }
