# Аудит корпуса Миты — локальный инструмент V1.0

**Статус:** V1.0. Реализована локальная часть первого задания из [omnivoice-mita-v2-data-quality.md](omnivoice-mita-v2-data-quality.md): технический и текстовый аудит корпуса, очередь ручного прослушивания с веб-интерфейсом, стресс-тесты ударений (`stress-v1`), baseline инференса (`inference-v1`) и производное представление корпуса (`derive`). ASR-сверка, F0/просодия, WavLM-идентичность, реконструкция кодеком и контролируемые сравнения инференса — V1.1, в V1.0 не реализованы.

Инструмент — CLI `python -m mita.audit` в основном `.venv` (Python 3.12, без `torch`); запускается обёрткой `bash scripts/audit.sh ...` из корня репозитория. Читает канонический датасет `artifacts/inputs/dataset/` только на чтение, работает без сети, пишет результаты в `artifacts/runs/data_quality/<run_id>/` и не перезаписывает существующие запуски. `stress` и `inference` используют `vendor/OmniVoice/.venv`, а `stress` также `vendor/ruaccent/.venv`.

## Быстрый старт

Из корня репозитория (MSYS2 bash):

```bash
bash scripts/audit.sh doctor
bash scripts/audit.sh scan --profile core
bash scripts/audit.sh scan --profile core --yes
bash scripts/audit.sh review --run <run_id> --yes
bash scripts/audit.sh report --from <run_id> --yes
```

Обёртка `scripts/audit.sh` запускает `.venv\Scripts\python.exe -m mita.audit` из корня репозитория; относительные пути в аргументах считаются от корня. `scan`, `report`, `stress`, `inference` и `derive` по умолчанию dry-run: печатают план и ничего не пишут. `review` печатает URL вида `http://127.0.0.1:<port>/?token=...`; откройте его в браузере. Без `--yes` сервер `review` работает только на чтение.

## Команды

| Команда | Назначение |
|---|---|
| `doctor` | Read-only инвентаризация локальных возможностей |
| `scan` | Профиль `core`: проверки корпуса, очередь и отчёт |
| `review` | Локальный HTTP-сервер ручного прослушивания |
| `report` | Пересборка `report.md` и снимок с учётом решений |
| `stress` | `stress-v1`: разметка ударений, текстовый путь OmniVoice, RUAccent, опциональное демо-аудио |
| `inference` | `inference-v1`: baseline r16-2400 BF16 и план факторов |
| `derive` | Производное представление корпуса из прогона аудита по политике |

`--config FILE` (TOML-переопределения) есть у `doctor`, `scan`, `review`, `report`, `derive`; `--runs-dir DIR` (каталог запусков, по умолчанию `artifacts/runs/data_quality`) — у всех команд. `--yes` и явный dry-run (`--dry-run`, а у `review` — `--read-only`) взаимоисключающи. Полный список флагов — `bash scripts/audit.sh <команда> --help`; версия — `--version`.

### doctor

```text
bash scripts/audit.sh doctor [--json] [--config FILE] [--manifest FILE] [--runs-dir DIR]
```

Read-only проверка без сети и записей: Python 3.12+, numpy, FFmpeg (наличие фильтра `ebur128`), ffprobe, манифест (число строк, sha256 и совпадение с ожидаемым, ошибки целостности), читаемость каталогов `artifacts/inputs/dataset/` и `audio/`, доступность записи в `runs_dir`. `--json` выводит машиночитаемый отчёт. Код возврата `0`, если Python 3.12+, numpy и манифест читаются; расхождение sha256 с ожидаемым показывается в отчёте.

### scan

```text
bash scripts/audit.sh scan [--profile core] [--run-id ID] [--yes] [--dry-run] [--reuse RUN_ID] [--config FILE] [--manifest FILE] [--runs-dir DIR]
```

Профиль `core` — единственный в V1.0. Dry-run печатает хеш манифеста, запрошенные проверки, целевой `run_id` и таблицу порогов с пометкой `provisional`. `--yes` создаёт новый запуск `artifacts/runs/data_quality/<UTC>-core/` (при совпадении имени — суффикс `-2`, `-3`, ...) или `--run-id ID`; существующий запуск не перезаписывается. Статус запуска — `complete`, `partial` (ошибки целостности манифеста, отключённые проверки, недоступный LUFS) или `failed` при ошибке.

`--reuse RUN_ID` переиспользует совместимые измерения из другого запуска: технические — по ключу `audio_sha256` + версия алгоритма + параметры анализа; текстовые — по `text_sha256` + версия текстового алгоритма. Пороги применяются после переиспользования и не пересчитывают сырые измерения; изменение параметров анализа измерение пересчитывает.

### review

```text
bash scripts/audit.sh review --run RUN_ID [--port PORT] [--yes] [--read-only] [--config FILE] [--runs-dir DIR]
```

Поднимает локальный HTTP-сервер на `127.0.0.1` (по умолчанию случайный свободный порт, `--port 0`). Печатает URL с сессионным `?token=...`; токен также принимается в `X-Audit-Token` или `Authorization: Bearer` и при переходе по URL ставит HttpOnly-cookie `audit_session` (`SameSite=Strict`). Проверяются `Host` и `Origin`, CORS нет, статика локальная, CSP запрещает внешние запросы.

По умолчанию режим read-only: форма вердикта заблокирована, `POST /api/decisions` возвращает `403 read_only`. `--yes` разрешает запись решений в `decisions.jsonl`; `--yes` и `--read-only` взаимоисключающи.

Возможности интерфейса:

- очередь с фильтрами по тексту/`clip_id`, источнику, очереди, приоритету и вердикту/статусу;
- плеер Web Audio: «Целиком», «Участок с контекстом», «Повторить», «Пауза»; поле контекста `±` по умолчанию `0.5` с (диапазон 0–10 с);
- временная шкала с флагами и подтверждёнными дефектами, метрики проверок, ошибки обработки;
- форма вердикта: `keep`, `review`, `fix_text`, `regenerate`, `exclude_candidate`; `regenerate` и `exclude_candidate` — предложения, не действия;
- подтверждённые дефекты `A`/`B`/`F`/`H` с таймкодами `start_s`/`end_s`, комментарий, имя рецензента;
- горячие клавиши: `Space` — играть/пауза, `↑`/`↓` — соседний элемент очереди, `←`/`→` — сдвиг на 0.5 с, `1`–`5` — выбор вердикта, `Ctrl+Enter` — сохранить, `?` — справка.

Решения хранятся в append-only `decisions.jsonl`. Событие содержит `event_id`, `review_id`, `clip_id`, `wav_sha256`, `text_sha256`, `revision`, `supersedes`, `verdict`, `defects` (`code` A/B/F/H, `start_s`, `end_s`), `comment`, `reviewer`, `created_at`; в запросе вместо `revision`/`supersedes` передаётся `expected_revision` для проверки конфликтов. Повтор того же `event_id` с тем же содержимым идемпотентен (`200`, `created: false`), с другим — `409 event_id_conflict`. Конфликт ревизии — `409 revision_conflict`, несовпадение хешей клипа — `409 stale_hash`. Журнал перечитывается и валидируется при каждой операции; повреждённая строка не чинится и не обрезается. Рассчитан на одного локального писателя (блокировка внутри процесса).

HTTP API сервера:

| Метод и путь | Назначение |
|---|---|
| `GET /api/queue` | Очередь прослушивания, `read_only`, имена очередей |
| `GET /api/run` | Метаданные запуска и `read_only` |
| `GET /api/clips/<clip_id>` | Клип, его проверки/флаги/метрики и последнее решение |
| `GET /api/audio/<clip_id>` | WAV с поддержкой `Range` (`206 Partial Content`) |
| `GET /api/decisions/<clip_id>` | История решений по клипу |
| `POST /api/decisions` | Новое решение (только с `--yes`; JSON, `Content-Type: application/json`, тело ≤ 64 KiB) |

### report

```text
bash scripts/audit.sh report --from RUN_ID [--yes] [--dry-run] [--config FILE] [--runs-dir DIR]
```

Dry-run показывает сводку решений источника и целевой снимок. `--yes` создаёт новый запуск-снимок `<UTC>-report` (при совпадении — `-2`, ...) в `artifacts/runs/data_quality/`: копирует core-артефакты источника (`clips.jsonl`, `measurements/technical.jsonl`, `review.csv`, `decisions.jsonl`), пишет новый `run.json` с блоком `snapshot` (`source_run_id`, `source_run_dir`, `source_created_at`, `decision_events`) и пересобранный `report.md` с последними вердиктами по каждому клипу (по максимальной `revision`). Исходный запуск не меняется. Подпапки `stress/` и `inference/` в снимок не копируются. Источник должен содержать `run.json` с разрешённым конфигом (`config`), как у запуска `scan`.

### derive

```text
bash scripts/audit.sh derive --from RUN_ID --policy FILE [--run-id ID] [--yes] [--dry-run] [--runs-dir DIR] [--config FILE]
```

Dry-run печатает план и ничего не пишет. `--yes` создаёт новый каталог `artifacts/runs/data_quality/<UTC>-derived/` (или `--run-id ID`; существующий не перезаписывается) с `run.json`, `policy.json`, `manifest.jsonl`, `split.json`, `dispositions.jsonl`, `text_overrides.jsonl` и `report.md`. Исходный прогон, канонический `artifacts/inputs/dataset/` и WAV-файлы только читаются; аудио не копируется и не изменяется. Политика по умолчанию для владельца — `configs/audit_derive_policy.toml` (`audio_root = "artifacts/inputs/dataset"`).

### stress

```text
bash scripts/audit.sh stress [--cases FILE] [--run RUN_ID | --out DIR] [--yes] [--dry-run] [--with-audio] [--runs-dir DIR] [--base-snapshot DIR] [--r32-adapter DIR]
```

Dry-run печатает план и ничего не запускает. По умолчанию создаёт новый запуск `<UTC>-stress` в `artifacts/runs/data_quality/`; `--run RUN_ID` добавляет `stress/` в существующий запуск с `run.json` (не перезаписывая существующую папку), `--out DIR` создаёт standalone-запуск по указанному пути; `--run` и `--out` взаимоисключающи. `--base-snapshot DIR` задаёт путь чистой базы. `--r32-adapter DIR` необязателен и задаётся только явно: по умолчанию проба идёт по двум моделям (`r16-2400`, `clean-base`), а `r32-1200` пропускается. Если `--r32-adapter DIR` указан, каталог должен существовать, иначе команда завершается ошибкой до создания или записи целевого каталога; с существующим каталогом адаптера в пробу добавляется `r32-1200`. Пропуск фиксируется полями `skipped_models: ["r32-1200"]` и `skipped_models_note` (в тексте упомянут `--r32-adapter DIR`) в плане dry-run, в `stress/settings.json` и в `run.json` standalone-запуска; в `run.json` те же поля продублированы в `summary` вместе с `summary.probe_models`. Секция `probe.instruct_policy` и `manual_steps` в `settings.json` строятся по фактически включённым моделям.

Набор `stress-v1` — 36 кейсов: 10 контрастных пар омографов из §4.2 спецификации (20 кейсов), 4 дополнительных контекста «дорогой» по значениям и 12 кейсов словарных ударений. Встроенные разметки — черновики (`annotation_source: manual_draft`, `manually_verified: false`), требуют ручного подтверждения владельцем; вывод RUAccent никогда не заменяет ожидаемые ударения. Форматы разметки:

| Код | Формат |
|---|---|
| `A` | обычный текст без разметки |
| `B` | `U+0301` после ударной гласной целевого слова |
| `C` | `+` перед ударной гласной (`дорог+ой`) |
| `D` | ударная гласная заглавной |
| `E` | полная акцентуация всех многосложных слов |

Текстовый зонд проходит реальным путём текста OmniVoice (разбор API-запроса → препроцессинг → токенизация → вход conditioning) по двум моделям по умолчанию: `r16-2400` (`artifacts/models/<build-id>/models` из `artifacts/releases/current.json`; сейчас `artifacts/models/20261226T000208Z-r16-s2400/models`) и `clean-base` (чистый снапшот `k2-fsa/OmniVoice` `3fc979d1cd72492cd679c5ac2611e0d7ac047ba1`). Третья модель, `r32-1200` (база + LoRA-адаптер), добавляется только с `--r32-adapter DIR`. Параметры запроса: `language=ru`, `instructions=mita`, `seed=1234`, `num_step=64`, `guidance_scale=2.0`, `t_shift=0.1`; воркер `mita.audit.workers.omnivoice_probe` запускается в `vendor/OmniVoice/.venv` на CPU в `bfloat16`. Для всех моделей в памяти применяется тот же патч белого списка `patch_instruct('mita')`, что и в `mita/runtime`; строки `clean-base` (и `r32-1200`, когда включена) помечены `patched_instruct_mode: true` — это проверка текстового пути, а не поведение чистой базы и не акустическое сравнение. RUAccent сравнивается отдельно по каждому кейсу как кандидат-стрессор; ручная разметка приоритетна.

`--with-audio` дополнительно рендерит 10 демо-WAV (2 кейса омографа «дорогой» × 5 форматов) на `r16-2400` (полная модель текущей сборки, BF16, CUDA, seed 1234, lossless float32 WAV) и создаёт шаблон `listening.jsonl` для ручных меток.

Артефакты в `stress/`: `cases.jsonl`, `probe.jsonl`, `ruaccent.jsonl`, `settings.json`; с `--with-audio` также `generations.jsonl`, `listening.jsonl`, `audio/`. В standalone-режиме пишется `run.json` со статусом `complete`/`partial`/`failed`, провенансом моделей, сводками и списком проблем.

### inference

```text
bash scripts/audit.sh inference [--phrases FILE] [--run RUN_ID | --out DIR] [--yes] [--dry-run] [--runs-dir DIR]
```

Правила выбора цели те же: по умолчанию новый запуск `<UTC>-inference` в `artifacts/runs/data_quality/`, `--run RUN_ID` добавляет `inference/` в существующий запуск, `--out DIR` — standalone по указанному пути. `--phrases FILE` заменяет встроенный набор `inference-v1` (12 независимых от замороженного `eval/` фраз: категории `short`, `interjection`, `question`, `consonant_clusters`, `emotional`, `numbers_names`, `numbers`, `long`, `neutral`).

В V1.0 выполняется только baseline: `r16-2400` (полная модель текущей сборки из `artifacts/releases/current.json`), `bfloat16`, Python-рантайм, режим `instruct`, `instruct="mita"` (патч белого списка в памяти), `language="ru"`, `num_step=64`, `guidance_scale=2.0`, `t_shift=0.1`, фактический `seed=1234` (передаётся буквально, не формула `seed_base*1000+index`), `speed=1.0`, `chunk_duration=15.0`, `chunk_threshold=30.0`, `denoise/preprocess_prompt/postprocess_output=true`; WAV без потерь (float32). Генерация идёт производственным путём `mita.runtime.openai_protocol` → `mita.runtime.openai_server` через воркер `mita.audit.workers.omnivoice_tts` в `vendor/OmniVoice/.venv`.

`plan.json` содержит однофакторный план сравнений для факторов `model`, `num_step`, `guidance_scale`, `seed`, `dtype`, `mode`, `runtime` со статусами `executed`/`planned`/`pending_decision`; в V1.0 выполнен только baseline, остальные варианты не запускаются. Там же `pending_decisions`: выбор общего clone-референса, совместимый GGUF-runtime, возможность FP32 на 8 ГБ VRAM, ручное прослушивание baseline.

Артефакты в `inference/`: `phrases.jsonl`, `plan.json`, `generations.jsonl` (полные параметры, провенанс модели с sha256, runtime, seed), `audio/<case_id>.wav`, `listening.jsonl` (пустой шаблон ручных меток с кодами A/B/F/H и таймкодами), `settings.json`; в standalone-режиме также `run.json`. Следующий шаг после запуска — прослушать `audio/*.wav` и заполнить `listening.jsonl`.

## Профиль core: что проверяется

Проверки `scan`:

- **technical** — декодирование WAV, хеш, формат (частота, каналы, биты), длительность против манифеста; пик, RMS, DC offset, клиппинг; интегральная громкость LUFS через FFmpeg `ebur128` (если фильтр недоступен, LUFS помечается `not_run`, запуск получает `partial`); начальная/конечная/внутренняя тишина и оценка шума; резкие края; импульсы/щелчки (кандидат `B`), скачки энергии (кандидат `B`), спектральные изменения (кандидат `A`), избыток ВЧ; групповые выбросы громкости и RMS, а также темпа речи (кандидат `H` для темпа).
- **duplicates** — точные дубли файла и PCM, близкие дубли (отпечаток + корреляция со сдвигом), дубли текста и `phrase_id`, в том числе между `train` и `dev`.
- **text** — частоты словоформ, повторяющиеся соседние слова, `ё`/`U+0301`, числа, аббревиатуры, вопросы, длины и типы реплик, имена, омографы из §4.2, «дорогой» по значениям, темп речи.

Чего в V1.0 нет: автоматического флагурования дефекта `F` (смена тембра) и проверок из V1.1 (см. ниже). `F`, как и `A`/`B`/`H`, проставляется вручную в форме решения с таймкодами.

Общие правила статусов и значений:

- статус проверки клипа — `ok`, `suspect`, `not_applicable`, `not_run` или `error`;
- `null` в метрике означает «измерения нет», а не ноль и не норму;
- `candidate_defect` (`A`/`B`/`F`/`H`) у флага — гипотеза для прослушивания, не подтверждённый дефект;
- все пороги `provisional`: не откалиброваны прослушанной выборкой; текущие значения печатает dry-run `scan` и сохраняет `run.json`.

## Очередь прослушивания

`review.csv` и интерфейс `review` используют детерминированную очередь из четырёх частей:

| Очередь | Имя | Содержимое |
|---:|---|---|
| 1 | `technical` | Технические флаги и технические ошибки; сортировка по важности и величине метрики |
| 2 | `text_mismatch` | Текстовые флаги, дубли аудио/текста, длинные реплики (≥ 15 с) |
| 3 | `short_original` | Все оригинальные клипы `game` короче 1 с |
| 4 | `control` | Контрольная выборка чистых клипов без флагов и ошибок (все проверки `ok`): до 20 на источник, фиксированный seed |

Порог короткой реплики (`short_original_s`), порог длинной (`long_duration_s`), размер контрольной выборки, seed и `context_pad_s` задаются секцией `review` конфигурации. `review.context_pad_s` (по умолчанию `0.75` с) задаёт поля `context_start_s`/`context_end_s` в `review.csv`; в плеере поле «Контекст ±» по умолчанию `0.5` с.

## Артефакты запуска

```
artifacts/runs/data_quality/<run_id>/
  run.json                     метаданные, входы, конфиг, пороги, версии, счётчики, провенанс
  clips.jsonl                  по одной строке на clip_id: источник, split, текст, проверки, флаги, ошибки
  measurements/technical.jsonl сырые технические измерения с compute_key (для --reuse)
  review.csv                   очередь прослушивания
  decisions.jsonl              append-only журнал ручных решений
  report.md                    сводка запуска
  stress/                      артефакты stress-v1 (если запускался)
  inference/                   артефакты inference-v1 (если запускался)
```

Запуск `derive` создаёт отдельный каталог со своей раскладкой (`run.json`, `policy.json`,
`manifest.jsonl`, `split.json`, `dispositions.jsonl`, `text_overrides.jsonl`, `report.md`).

`run.json` фиксирует sha256 манифеста (фактический, ожидаемый и признак совпадения), ошибки целостности манифеста, конфигурацию и пороги с `calibration: provisional`, seed, версии Python/numpy/FFmpeg/ffprobe, выполненные и пропущенные проверки, счётчики по источникам/split/pool и провенанс переиспользования. `clips.jsonl` содержит по строке на каждый учтённый `clip_id` (включая записи с ошибками полей); нечитаемые строки манифеста перечислены в `run.json` → `inputs.integrity_errors`. У каждой записи есть `checks` (`technical`, `duplicates`, `text`), `flags` с интервалами и `errors`. `report.md` строит сводку по источникам и длительностям, распределения флагов и очередей, подозрительные записи, ограничения, решения и следующие шаги. `codec/` появится в V1.1.

## RUAccent

Кандидат-стрессор RUAccent вынесен в отдельное CPU-only окружение без `torch`: `vendor/ruaccent/.venv` (Python 3.12). Пины — в `requirements/ruaccent.txt`; установка и воспроизведение окружения:

```cmd
uv venv --python 3.12 vendor/ruaccent/.venv
uv pip install --no-config --python vendor/ruaccent/.venv/Scripts/python.exe -r requirements/ruaccent.txt
```

Ресурсы лежат в `vendor/ruaccent/resources/b78ae5ea1e62beaf138bed1865cd8c3b0b5ca855/` (репозиторий `ruaccent/accentuator`, ревизия `b78ae5ea1e62beaf138bed1865cd8c3b0b5ca855`, модель `turbo3.1`, `manifest.json` с размерами и sha256). Не устанавливайте эти зависимости в основной `.venv` или `vendor/OmniVoice/.venv`.

Воркер `mita/audit/workers/ruaccent.py` работает офлайн: до импорта сторонних библиотек выставляет `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`; до загрузки модели проверяет `manifest.json` и установленную копию `koziev` по sha256; загрузчики `HfFileSystem` и `hf_hub_download` заменены fail-closed заглушками.

```cmd
vendor\ruaccent\.venv\Scripts\python.exe -m mita.audit.workers.ruaccent --resources vendor\ruaccent\resources\b78ae5ea1e62beaf138bed1865cd8c3b0b5ca855 --check
vendor\ruaccent\.venv\Scripts\python.exe -m mita.audit.workers.ruaccent --resources vendor\ruaccent\resources\b78ae5ea1e62beaf138bed1865cd8c3b0b5ca855 --smoke
```

`--check` проверяет ресурсы и манифест без загрузки модели; `--smoke` загружает модель офлайн и размечает фиксированный список фраз. Штатный режим — JSONL на stdin/stdout: запрос `{"id": "...", "text": "..."}`, ответ `{"id": "...", "status": "ok", "annotated_text": "..."}`; ошибки приходят как `status` `error`/`not_run` с `code` и `message`, диагностика пишется только в stderr. RUAccent ставит `+` перед ударной гласной (`дорог+ой`). Известны ошибки на омографах: «Закрытый замок» → `з+амок`, «Шёлковый атлас» → `+атлас`. Поэтому его вывод — кандидат для сравнения, а не эталон; ручная разметка приоритетнее.

## Конфигурация и пороги

TOML-файл для `--config` может переопределять секции:

- `profile`, `runs_dir`, `dataset.manifest`;
- `checks.technical`, `checks.duplicates`, `checks.text` (булевы);
- `thresholds` — пороги из встроенного набора (неизвестные ключи отклоняются);
- `analysis` — окна и параметры расчёта (входят в ключ переиспользования измерений);
- `review` — `seed`, `control_per_source`, `context_pad_s`, `short_original_s`, `long_duration_s`, `reviewer`, `max_comment_chars`.

Все пороги в V1.0 предварительные (`provisional`). Неизвестные секции и ключи дают ошибку конфигурации; значения проверяются на типы и допустимые границы.

## V1.0 и V1.1

| Возможность | Статус |
|---|---|
| CLI `doctor`, `scan`, `review`, `report`, `stress`, `inference`; профиль `core` | V1.0, реализовано |
| Очередь прослушивания, веб-интерфейс, журнал решений, снимок отчёта | V1.0, реализовано |
| `stress-v1`: 36 кейсов, форматы A–E, текстовый путь OmniVoice, сравнение RUAccent, опциональные демо-WAV | V1.0, реализовано |
| `inference-v1`: baseline r16-2400 BF16 (12 фраз) и план факторов | V1.0, реализовано |
| Автофлагирование `F` (смена тембра) | не реализовано; `F` только вручную |
| ASR-сверка транскрипций (faster-whisper) | V1.1, не реализовано |
| F0/просодия | V1.1, не реализовано |
| WavLM/идентичность и сравнение тембровых эмбеддингов | V1.1, не реализовано |
| Реконструкция кодеком (`codec/`) | V1.1, не реализовано |
| Контролируемые сравнения инференса (sweep факторов, clone, GGUF, FP32) | V1.1, не реализовано; в `plan.json` только план |
| Производное представление корпуса (`derive`) | V1.0, реализовано; пишет только новый прогон, аудио не копирует |
| Расширение корпуса, обучение V2 | не входит в V1.0; только после согласования ручных решений |

## Ограничения

- Всё локально и офлайн: без сети, удалённых серверов и платных API.
- Канонический `artifacts/inputs/dataset/` читается без изменений; замороженный `eval/`, `artifacts/inputs/`, `artifacts/derived/`, `artifacts/releases/`, `artifacts/models/` (включая продвинутые сборки) и чекпоинты не изменяются.
- Запуски в `artifacts/runs/` не перезаписываются; новые результаты создаются в новых каталогах `artifacts/runs/data_quality/`. Пишущие инструменты (`scan`, `report`, `stress`, `inference`, `derive`, `review` с `--yes`) отказываются перезаписывать существующие каталоги и не трогают исторические прогоны.
- `torch` не ставится в основной `.venv`; инференс и `stress` с аудио используют `vendor/OmniVoice/.venv`. GPU-оценка V2 работает в отдельном `artifacts/cache/eval_v2/.venv` (см. [eval-extended.md](eval-extended.md)).
- Не публикуйте приватные тексты, аудио и отчёты с материалами корпуса.
- Окружение разработки — Windows + MSYS2; команды в примерах даны для bash из корня проекта через `bash scripts/audit.sh` (прямой эквивалент — `.venv\Scripts\python.exe -m mita.audit`).

## Проверка

Тесты аудита — `tests/test_audit_*.py`. Из корня проекта:

```bash
.venv/Scripts/python.exe -m pytest -q
ruff check .
pyright mita/audit
```
