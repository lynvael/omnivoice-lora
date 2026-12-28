"""Render ``report.md`` and snapshot decisions into report summaries."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from mita.audit.checks.text import DOROGOY_SENSE_KEYS, aggregate_text_statistics
from mita.audit.config import THRESHOLD_DEFS
from mita.audit.schema import CHECK_STATUSES, CHECKS, REVIEW_QUEUES, severity_priority

_DEFECT_LABELS = {
    "A": "металлический/роботизированный призвук (гипотеза)",
    "B": "треск/щелчок/цифровой шум (гипотеза)",
    "F": "смена тембра (гипотеза)",
    "H": "смена скорости/высоты (гипотеза)",
}


def _fmt_num(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _duration(clip: dict[str, Any]) -> float | None:
    for key in ("duration_actual_s", "duration_manifest_s"):
        value = clip.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return float(value)
    return None


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        cells = [str(cell).replace("|", "\\|").replace("\n", " ") for cell in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _latest_decisions(decisions: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for event in decisions:
        clip_id = event.get("clip_id")
        if not isinstance(clip_id, str):
            continue
        current = latest.get(clip_id)
        if current is None or int(event.get("revision", 0)) > int(current.get("revision", 0)):
            latest[clip_id] = event
    return latest


def _duplicate_groups(clips: list[dict[str, Any]], code: str) -> dict[tuple[str, ...], dict[str, Any]]:
    groups: dict[tuple[str, ...], dict[str, Any]] = {}
    for clip in clips:
        for flag in clip.get("flags", []):
            if flag.get("code") != code:
                continue
            details = flag.get("details") or {}
            related = details.get("related_clip_ids") or []
            ids = tuple(sorted({clip["clip_id"], *[str(item) for item in related]}))
            if ids not in groups:
                groups[ids] = details
    return groups


def _group_cross_split(ids: tuple[str, ...], clip_by_id: dict[str, dict[str, Any]]) -> bool:
    splits = {clip_by_id.get(clip_id, {}).get("split") for clip_id in ids}
    return len(splits) > 1


def build_report(
    *,
    clips: list[dict[str, Any]],
    run_meta: dict[str, Any],
    config: dict[str, Any],
    review_rows: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    measurements: list[dict[str, Any]] | None = None,
) -> str:
    del measurements  # reserved for future report sections
    thresholds = config["thresholds"]
    clip_by_id = {clip["clip_id"]: clip for clip in clips}
    total = len(clips)

    source_counts = Counter(str(clip.get("source")) for clip in clips)
    split_counts = Counter(str(clip.get("split")) for clip in clips)
    pool_counts = Counter(str(clip.get("pool")) for clip in clips)
    durations_by_source: dict[str, float] = defaultdict(float)
    clips_with_duration = 0
    total_duration_actual = 0.0
    total_duration_manifest = 0.0
    missing_duration = 0
    for clip in clips:
        manifest_d = clip.get("duration_manifest_s")
        if isinstance(manifest_d, (int, float)) and not isinstance(manifest_d, bool):
            total_duration_manifest += float(manifest_d)
        duration = _duration(clip)
        if duration is None:
            missing_duration += 1
            continue
        clips_with_duration += 1
        source = str(clip.get("source"))
        durations_by_source[source] += duration
        actual_d = clip.get("duration_actual_s")
        if isinstance(actual_d, (int, float)) and not isinstance(actual_d, bool):
            total_duration_actual += float(actual_d)

    # --- text metrics per clip ---
    text_metrics_by_clip: dict[str, dict[str, Any] | None] = {}
    for clip in clips:
        text_metrics_by_clip[clip["clip_id"]] = (
            ((clip.get("checks") or {}).get("text") or {}).get("metrics") or None
        )
    text_stats = aggregate_text_statistics(clips, text_metrics_by_clip)

    # --- statuses ---
    status_counts: dict[str, Counter[str]] = {check: Counter() for check in CHECKS}
    status_by_group: dict[str, dict[tuple[str, str], Counter[str]]] = {check: defaultdict(Counter) for check in CHECKS}
    for clip in clips:
        group = (str(clip.get("source")), str(clip.get("split")))
        checks = clip.get("checks") or {}
        for check in CHECKS:
            status = ((checks.get(check) or {}).get("status")) or "not_run"
            status_counts[check][status] += 1
            status_by_group[check][group][status] += 1

    # --- flags ---
    flag_by_code: Counter[str] = Counter()
    flag_by_severity: Counter[str] = Counter()
    flag_by_source: Counter[str] = Counter()
    candidate_counts: Counter[str] = Counter()
    candidate_null = 0
    clips_with_flags = 0
    clips_with_errors = 0
    for clip in clips:
        flags = clip.get("flags") or []
        if flags:
            clips_with_flags += 1
        if clip.get("errors"):
            clips_with_errors += 1
        for flag in flags:
            flag_by_code[str(flag.get("code"))] += 1
            flag_by_severity[str(flag.get("severity"))] += 1
            flag_by_source[str(clip.get("source"))] += 1
            candidate = flag.get("candidate_defect")
            if candidate in ("A", "B", "F", "H"):
                candidate_counts[candidate] += 1
            else:
                candidate_null += 1

    # --- duplicates ---
    exact_file_groups = _duplicate_groups(clips, "duplicate_exact_file")
    exact_pcm_groups = _duplicate_groups(clips, "duplicate_exact_pcm")
    near_pairs = _duplicate_groups(clips, "duplicate_near")
    text_groups = _duplicate_groups(clips, "duplicate_text")
    phrase_groups = _duplicate_groups(clips, "duplicate_phrase_id")

    def cross_count(groups: dict[tuple[str, ...], dict[str, Any]]) -> int:
        return sum(1 for ids in groups if _group_cross_split(ids, clip_by_id))

    # --- review queues ---
    queue_counts = Counter(int(row.get("queue", 0)) for row in review_rows)
    control_sources = Counter(
        str(row.get("source")) for row in review_rows if int(row.get("queue", 0)) == 4
    )

    # --- decisions ---
    latest_decisions = _latest_decisions(decisions)
    verdict_counts = Counter(str(event.get("verdict")) for event in latest_decisions.values())
    decision_defects: Counter[str] = Counter()
    for event in latest_decisions.values():
        for defect in event.get("defects") or []:
            decision_defects[str(defect.get("code"))] += 1

    lines: list[str] = []
    lines.append(f"# Аудит корпуса OmniVoice Mita — `{run_meta.get('run_id')}`")
    lines.append("")
    lines.append(f"- Создан (UTC): `{run_meta.get('created_at')}`")
    lines.append(f"- Статус запуска: `{run_meta.get('status')}` (профиль `{run_meta.get('profile')}`)")
    inputs = run_meta.get("inputs") or {}
    lines.append(
        f"- Манифест: `{inputs.get('manifest')}`; sha256 `{inputs.get('manifest_sha256')}` "
        f"(совпадает с ожидаемым: {_fmt_num(inputs.get('manifest_sha256_matches_expected'))})"
    )
    lines.append(
        f"- Клипов в отчёте: **{total}**; "
        f"ошибок целостности манифеста: {len(inputs.get('integrity_errors') or [])}"
    )
    lines.append("- Пороги: все `provisional` (см. раздел «Пороги»)")
    lines.append("")

    lines.append("## 1. Сводка")
    lines.append("")
    lines.append(
        f"- Всего клипов: **{total}**; с длительностью: {clips_with_duration}; без длительности: {missing_duration}."
    )
    lines.append(
        f"- Длительность: по декодированному аудио {total_duration_actual:.2f} с, "
        f"по манифесту {total_duration_manifest:.2f} с."
    )
    source_rows = []
    for source in sorted(source_counts):
        source_rows.append([
            source,
            source_counts[source],
            f"{durations_by_source.get(source, 0.0):.2f}",
            f"{100.0 * source_counts[source] / total:.1f}%" if total else "—",
        ])
    source_rows.append([
        "**итого**",
        f"**{total}**",
        f"**{sum(durations_by_source.values()):.2f}**",
        "**100.0%**" if total else "—",
    ])
    lines.append(_table(["source", "клипов", "длительность, с", "доля клипов"], source_rows))
    lines.append("")
    lines.append(_table(
        ["split", "клипов"],
        [[split, split_counts[split]] for split in sorted(split_counts)] + [["**итого**", f"**{total}**"]],
    ))
    lines.append("")
    lines.append(_table(
        ["pool", "клипов"],
        [[pool, pool_counts[pool]] for pool in sorted(pool_counts)] + [["**итого**", f"**{total}**"]],
    ))
    lines.append("")
    short_limit = float(config["review"]["short_original_s"])
    short_by_source = Counter()
    for clip in clips:
        duration = _duration(clip)
        if duration is not None and duration < short_limit:
            short_by_source[str(clip.get("source"))] += 1
    lines.append(
        f"- Короче {short_limit:g} с: "
        + ", ".join(f"{source}={short_by_source.get(source, 0)}" for source in sorted(source_counts))
        + f" (всего {sum(short_by_source.values())})."
    )
    lines.append(f"- Клипов с флагами: {clips_with_flags}; с ошибками обработки: {clips_with_errors}.")
    lines.append("")

    lines.append("## 2. Статусы проверок")
    lines.append("")
    for check in CHECKS:
        counts = status_counts[check]
        lines.append(f"### `{check}`")
        lines.append("")
        rows = []
        groups = sorted(status_by_group[check])
        for source, split in groups:
            group_counts = status_by_group[check][(source, split)]
            rows.append(
                [source, split]
                + [group_counts.get(status, 0) for status in CHECK_STATUSES]
                + [sum(group_counts.values())]
            )
        rows.append(
            ["**итого**", "**все**"]
            + [f"**{counts.get(status, 0)}**" for status in CHECK_STATUSES]
            + [f"**{sum(counts.values())}**"]
        )
        lines.append(_table(["source", "split", *CHECK_STATUSES, "total"], rows))
        lines.append("")

    lines.append("## 3. Флаги и гипотезы дефектов")
    lines.append("")
    lines.append(
        f"Всего флагов: **{sum(flag_by_code.values())}**; по выраженности: "
        + ", ".join(f"{severity}={flag_by_severity.get(severity, 0)}" for severity in ("high", "medium", "low"))
        + "; по источникам: "
        + ", ".join(f"{source}={flag_by_source.get(source, 0)}" for source in sorted(flag_by_source))
        + "."
    )
    lines.append("")
    lines.append(_table(
        ["код флага", "количество"],
        [[code, count] for code, count in sorted(flag_by_code.items(), key=lambda item: (-item[1], item[0]))]
        + [["**итого**", f"**{sum(flag_by_code.values())}**"]],
    ))
    lines.append("")
    lines.append("Гипотезы `candidate_defect` (это **не** подтверждённые дефекты):")
    lines.append("")
    lines.append(
        "| код | гипотеза | флагов |\n|---|---|---|\n"
        + "\n".join(
            f"| {code} | {_DEFECT_LABELS[code]} | {candidate_counts.get(code, 0)} |" for code in ("A", "B", "F", "H")
        )
        + f"\n| — | без привязки к A/B/F/H | {candidate_null} |"
    )
    lines.append("")

    lines.append("## 4. Дубликаты и повторы")
    lines.append("")
    lines.append(_table(
        ["тип", "групп/пар", "клипо-участий", "пересекают split"],
        [
            ["точное совпадение WAV-файла", len(exact_file_groups),
             sum(len(ids) for ids in exact_file_groups), cross_count(exact_file_groups)],
            ["точное совпадение PCM при разных контейнерах", len(exact_pcm_groups),
             sum(len(ids) for ids in exact_pcm_groups), cross_count(exact_pcm_groups)],
            ["близкие аудио (fingerprint + корреляция)", len(near_pairs),
             sum(len(ids) for ids in near_pairs), cross_count(near_pairs)],
            ["повтор нормализованного текста", len(text_groups),
             sum(len(ids) for ids in text_groups), cross_count(text_groups)],
            ["повтор phrase_id (тейки)", len(phrase_groups),
             sum(len(ids) for ids in phrase_groups), cross_count(phrase_groups)],
        ],
    ))
    lines.append("")
    if exact_file_groups or exact_pcm_groups or near_pairs:
        lines.append("Аудио-совпадения (первые 20):")
        lines.append("")
        audio_rows: list[list[Any]] = []
        for ids in sorted(exact_file_groups)[:20]:
            audio_rows.append(["exact_file", ", ".join(ids), _fmt_num(_group_cross_split(ids, clip_by_id))])
        for ids in sorted(exact_pcm_groups)[:20]:
            audio_rows.append(["exact_pcm", ", ".join(ids), _fmt_num(_group_cross_split(ids, clip_by_id))])
        for ids in sorted(near_pairs)[:20]:
            audio_rows.append(["near", ", ".join(ids), _fmt_num(_group_cross_split(ids, clip_by_id))])
        lines.append(_table(["тип", "clip_id", "cross_split"], audio_rows))
        lines.append("")
    cross_audio = (
        cross_count(exact_file_groups) + cross_count(exact_pcm_groups) + cross_count(near_pairs)
    )
    cross_text = cross_count(text_groups)
    lines.append(
        f"Совпадений между train/dev: аудио-групп {cross_audio}, текстовых групп {cross_text} "
        f"(подробности — в `clips.jsonl` и `review.csv`)."
    )
    lines.append("")

    lines.append("## 5. Лингвистическая статистика")
    lines.append("")
    totals = text_stats["totals"]
    lines.append(
        f"- Клипов с текстом: {totals['clips_with_text']}; словоупотреблений: {totals['word_tokens']}; "
        f"уникальных словоформ: {text_stats['unique_word_forms']}."
    )
    lines.append(
        f"- `ё`: клипов {totals['clips_with_yo']}, вхождений {totals['yo_occurrences']}; "
        f"`U+0301` (ручные ударения): клипов {totals['clips_with_combining_acute']}, "
        f"вхождений {totals['combining_acute_occurrences']}."
    )
    lines.append(
        f"- Числовые токены: {totals['number_tokens']}; аббревиатуры: {totals['abbreviation_tokens']}; "
        f"вопросы: {totals['questions']}; латинские токены: {totals['latin_tokens']}."
    )
    lines.append(
        f"- Клипов с необычными символами: {totals['clips_with_odd_chars']}; "
        f"с повтором слова подряд: {totals['clips_with_repeated_words']}."
    )
    lines.append(
        "- Типы реплик (правило: вопрос при наличии `?`, иначе короткий ответ при <= 4 словах, иначе повествование): "
        + ", ".join(f"{key}={value}" for key, value in text_stats["utterance_types"].items())
    )
    lines.append("")
    top_forms = text_stats["top_word_forms"][:15]
    if top_forms:
        lines.append("Топ словоформ (с сохранением `ё` и ударений):")
        lines.append("")
        lines.append(_table(["словоформа", "частота"], [[form, count] for form, count in top_forms]))
        lines.append("")
    if text_stats["names"]:
        lines.append(
            "Имена (словарь/эвристика): "
            + ", ".join(f"{name}={count}" for name, count in list(text_stats["names"].items())[:20])
        )
        lines.append("")
    lines.append("Омографы из §4.2 (значение по умолчанию — `unknown`, если нет уверенного контекста/ударения):")
    lines.append("")
    homograph_rows = []
    for word, info in text_stats["homographs"].items():
        senses = ", ".join(f"{sense}={count}" for sense, count in info["senses"].items())
        homograph_rows.append([word, info["count"], senses])
    if homograph_rows:
        lines.append(_table(["слово", "вхождений", "значения"], homograph_rows))
    else:
        lines.append("Совпадений со списком омографов нет.")
    lines.append("")
    dorogoy = text_stats["dorogoy_senses"]
    lines.append(
        "«дорогой» по значениям: "
        + ", ".join(f"{key}={dorogoy.get(key, 0)}" for key in DOROGOY_SENSE_KEYS)
        + "."
    )
    lines.append("")

    lines.append("## 6. Распределения game / teacher")
    lines.append("")
    dist_rows = []
    for source in sorted(source_counts):
        source_clips = [clip for clip in clips if clip.get("source") == source]
        source_duration = sum(_duration(clip) or 0.0 for clip in source_clips)
        metrics_list: list[dict[str, Any]] = []
        for clip in source_clips:
            clip_metrics = text_metrics_by_clip.get(clip["clip_id"])
            if isinstance(clip_metrics, dict):
                metrics_list.append(clip_metrics)
        questions = sum(1 for metrics in metrics_list if metrics.get("is_question"))
        narratives = sum(1 for metrics in metrics_list if metrics.get("utterance_type") == "narrative")
        shorts = sum(1 for metrics in metrics_list if metrics.get("utterance_type") == "short_answer")
        yo_clips = sum(1 for metrics in metrics_list if metrics.get("has_yo"))
        stress_clips = sum(1 for metrics in metrics_list if metrics.get("has_combining_acute"))
        flagged = sum(1 for clip in source_clips if clip.get("flags"))
        dist_rows.append([
            source,
            len(source_clips),
            f"{source_duration:.2f}",
            f"{source_duration / len(source_clips):.2f}" if source_clips else "—",
            sum(1 for clip in source_clips if (_duration(clip) or 1e9) < short_limit),
            questions,
            shorts,
            narratives,
            yo_clips,
            stress_clips,
            flagged,
        ])
    lines.append(_table(
        ["source", "клипов", "длит., с", "средняя, с", f"<{short_limit:g} с", "вопросы", "короткие",
         "повествование", "ё", "U+0301", "с флагами"],
        dist_rows,
    ))
    lines.append("")

    lines.append("## 7. Очередь прослушивания")
    lines.append("")
    queue_rows = [
        [queue_id, REVIEW_QUEUES.get(queue_id, "?"), queue_counts.get(queue_id, 0)]
        for queue_id in sorted(REVIEW_QUEUES)
    ]
    queue_rows.append(["**итого**", "", f"**{sum(queue_counts.values())}**"])
    lines.append(_table(["queue", "назначение", "строк"], queue_rows))
    lines.append("")
    lines.append(
        "Контрольная выборка (queue 4): "
        + ", ".join(f"{source}={control_sources.get(source, 0)}" for source in sorted(control_sources))
        + f" (seed={config['review']['seed']}, по {config['review']['control_per_source']} на источник)."
    )
    lines.append("")

    lines.append("## 8. Подозрительные записи")
    lines.append("")
    suspicious = [clip for clip in clips if clip.get("flags") or clip.get("errors")]
    suspicious.sort(key=lambda clip: (
        0 if any(err.get("stage") == "technical" for err in clip.get("errors") or []) else 1,
        min((severity_priority(flag.get("severity", "low")) for flag in clip.get("flags") or []), default=9),
        clip["clip_id"],
    ))
    if suspicious:
        lines.append(f"Показаны первые {min(50, len(suspicious))} из {len(suspicious)} клипов с флагами/ошибками:")
        lines.append("")
        suspicious_rows = []
        for clip in suspicious[:50]:
            flags = clip.get("flags") or []
            flag_summary = "; ".join(
                f"{flag.get('code')}"
                + (f"[{flag.get('candidate_defect')}]" if flag.get("candidate_defect") else "")
                + f"@{flag.get('start_s', 0):.2f}-{flag.get('end_s', 0):.2f}s"
                for flag in flags[:4]
            )
            error_summary = "; ".join(
                f"{error.get('code')}: {error.get('message')}" for error in (clip.get("errors") or [])[:2]
            )
            flag_codes = "; ".join(str(flag.get("code", "")) for flag in flags[:4]) or "—"
            reason = flag_summary or error_summary or "—"
            suspicious_rows.append([
                clip["clip_id"],
                clip.get("source"),
                clip.get("split"),
                flag_codes,
                error_summary or "—",
                reason[:160],
            ])
        lines.append(_table(["clip_id", "source", "split", "флаги", "ошибки", "причина/интервалы"], suspicious_rows))
    else:
        lines.append("Клипов с флагами или ошибками нет.")
    lines.append("")

    lines.append("## 9. Ручные решения")
    lines.append("")
    if decisions:
        lines.append(
            f"Событий в журнале: {len(decisions)}; клипов с решениями: {len(latest_decisions)}."
        )
        lines.append(
            "Последние вердикты по клипам: "
            + ", ".join(f"{verdict}={count}" for verdict, count in sorted(verdict_counts.items()))
            + "."
        )
        if decision_defects:
            lines.append(
                "Подтверждённые дефекты: "
                + ", ".join(f"{code}={count}" for code, count in sorted(decision_defects.items()))
                + "."
            )
    else:
        lines.append("Решений пока нет (`decisions.jsonl` пуст).")
    lines.append("")

    integrity_errors = inputs.get("integrity_errors") or []
    if integrity_errors:
        lines.append("## 10. Ошибки целостности манифеста")
        lines.append("")
        lines.append(_table(
            ["строка", "код", "сообщение"],
            [[item.get("line_no"), item.get("code"), item.get("message")] for item in integrity_errors[:100]],
        ))
        if len(integrity_errors) > 100:
            lines.append(f"\nПоказаны первые 100 из {len(integrity_errors)}.")
        lines.append("")

    lines.append("## Пороги (provisional)")
    lines.append("")
    threshold_rows = []
    for threshold_id, definition in THRESHOLD_DEFS.items():
        value = thresholds.get(threshold_id)
        threshold_rows.append([
            f"`{threshold_id}`",
            value,
            definition["unit"],
            definition["kind"],
            "provisional",
            definition["description"],
        ])
    lines.append(_table(["id", "значение", "единица", "тип", "калибровка", "описание"], threshold_rows))
    lines.append("")

    lines.append("## Версии и происхождение")
    lines.append("")
    versions = run_meta.get("versions") or {}
    lines.append(
        f"- Python {versions.get('python')}; numpy {versions.get('numpy')}; "
        f"FFmpeg `{versions.get('ffmpeg')}`; ffprobe `{versions.get('ffprobe')}`."
    )
    provenance = run_meta.get("provenance") or {}
    reuse_info = provenance.get("reuse") or {}
    lines.append(
        f"- Reuse: from `{provenance.get('reused_from')}`; technical reused={reuse_info.get('technical_reused')}, "
        f"computed={reuse_info.get('technical_computed')}; text reused={reuse_info.get('text_reused')}, "
        f"computed={reuse_info.get('text_computed')}."
    )
    checks_info = run_meta.get("checks") or {}
    lines.append(
        f"- Проверки: requested={checks_info.get('requested')}; executed={checks_info.get('executed')}; "
        f"skipped={checks_info.get('skipped')}."
    )
    lines.append("")

    lines.append("## Ограничения")
    lines.append("")
    lines.append(
        "- Метрики находят кандидатов и гипотезы, а не доказывают дефекты A/B/F/H; "
        "`candidate_defect` — гипотеза до прослушивания."
    )
    lines.append(
        "- Взрывные согласные — отрицательный контроль: импульсы и резкие края могут давать ложные "
        "срабатывания `impulse_click`, `abrupt_start`/`abrupt_end` и `energy_discontinuity`."
    )
    lines.append(
        "- Пороги `provisional` и не откалиброваны на прослушанной выборке; фиксированный процент "
        "не является обязательным браком."
    )
    lines.append(
        "- Статистические выбросы считаются относительно групп `source × duration × utterance_type` "
        "через медиану/MAD с иерархическим откатом для малых групп; при нулевом MAD используется IQR, "
        "затем mean absolute deviation; при нулевой дисперсии флаг не ставится."
    )
    lines.append(
        "- ASR-сверка не входит в V1.0 core (запланирована на V1.1); очередь queue 2 может быть неполной "
        "в части текстовых несоответствий."
    )
    lines.append(
        "- LUFS через FFmpeg `ebur128` считается только для клипов достаточной длительности; "
        "`null` означает отсутствие измерения, а не ноль."
    )
    lines.append(
        "- Кодек, inference и stress-тесты не входят в этот запуск (каталоги `codec/`, `inference/`, "
        "`stress/` ведут отдельные suites)."
    )
    lines.append("")

    lines.append("## Следующие решения")
    lines.append("")
    lines.append("1. Прослушать очередь `review.csv` (сначала queue 1, затем queue 2 и короткие оригиналы).")
    lines.append(
        "2. Зафиксировать вердикты в `decisions.jsonl` через локальный review-сервер "
        "(`review --run <run_id> --yes`)."
    )
    lines.append("3. Проверить спорные срабатывания (импульсы/края/спектральные изменения) и откалибровать пороги.")
    lines.append("4. Разобрать дубликаты (особенно между train/dev) и ошибки целостности манифеста.")
    lines.append("5. Запустить ASR-сверку и тесты ударений/кодека/inference отдельными этапами (V1.1+).")
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"
