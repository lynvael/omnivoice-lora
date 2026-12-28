# Расширенная оценка V2: `measure` и `compare`

Модуль `mita.eval.extended` добавляет к существующему `run_eval` измерения и парные сравнения. Он не меняет `eval/` и `artifacts/inputs/`: читает готовые result JSON, `generation_meta.json`, WAV и `phrases.jsonl`, а пишет только в новый каталог `artifacts/runs/eval/<name>`.

Обе команды по умолчанию работают в режиме dry-run: проверяют входы, печатают план и ничего не создают. `--write` создаёт новый каталог; существующий каталог и путь внутри `eval/` или входных данных отклоняются.

**Замороженный `eval/` только для чтения.** `measure`/`compare` не пишут в `eval/` и `artifacts/inputs/`; производный `baseline.json` создаётся в `<results_dir>/baseline.json` (по умолчанию `artifacts/runs/eval/results/baseline.json`), а не в `eval/`. Остальные писатели оценки (`run_eval`, `eval_gguf`, `make_baseline`, `speaker_sim`) используют `mita/eval/eval_guard.py`: проверяют имена вариантов как безопасные компоненты пути и отклоняют запись в замороженный `eval/`, `artifacts/inputs`, `artifacts/derived`, `artifacts/releases`, корень `artifacts/models` и продвинутые сборки, кодовые/отслеживаемые каталоги и файлы с именами секретов. `speaker_sim --make-refs` требует `--make-refs-out` вне `eval/` и не перезаписывает `eval/sim_refs.json` даже с `--force`; исторический `eval/sim_refs.json` хранит пути `data/raw/finetune/audio/...`, которые код разрешает при чтении в `artifacts/inputs/raw/...`, сохраняя исходную строку пути в `refs_sha256`.

**Статус (2026-12-28):** реальный GPU-прогон `measure --write` и `compare --write` выполнен на RTX 3060 Ti в `artifacts/cache/eval_v2/.venv` (torch/torchaudio `2.8.0+cu128`, CUDA доступна; speaker и NISQA на `cuda`, `cpu_fallback: false`, F0 — parselmouth; UTMOS намеренно исключён). Из `artifacts/runs/train/mita_clean_run1/eval20_step64` (20 фраз, seed 1234) измерены `lora-1200` → `artifacts/runs/eval/gpu_1200_step64/` и `lora-2400` → `artifacts/runs/eval/gpu_2400_step64/` (в каждом `run.json`, `measurements.jsonl` на 20 строк, `profiles.json`, `embeddings.npy` размерности 256). Оба прогона включают dev-профили (`--manifest artifacts/runs/data_quality/20261227T182906Z-derived/manifest.jsonl --audio-root artifacts/inputs/dataset`, статус `ok`, game 28/28, teacher 119/119 встроенных эмбеддингов). Единственные ошибки — по 20 на прогон `not_applicable:speaker:drift_short_duration` (клипы короче 6 с); `unavailable`, `error` и `other` — по 0. Итоговые метрики: WER/CER 0.0% у обоих; SIM best 0.672462 и 0.675467; NISQA 4.338823 и 4.167524. `compare --write` → `artifacts/runs/eval/gpu_1200_vs_2400/` (`comparison.json`, `report.md` 1377 строк): baseline `lora-1200`, `comparability.status: "ok"`, `strict: true`, `not_strict_reasons: []`, `n_pairs: 20`, `comparability.seeds: [1234]`. Дельты `lora-2400 − lora-1200`: WER/CER 0; SIM best +0.003005; SIM centroid −0.001674; NISQA −0.171299; F0 median +1.21345 Hz; темп речи +0.053995 wps; длительность −0.0425 с; LUFS −0.3; RMS −0.41045 dBFS; косинус к профилям game −0.009688, teacher −0.018554. Существующие каталоги `gpu_*` созданы на исторических result JSON без `evaluation_identity`, поэтому блоков идентичности (`evaluation_identity`, `identity_linkage`) в них нет.

**Исторический дрейф `--refs`.** Исторические result JSON из `eval20_step64` записаны 2026-12-24; их `sim.refs.sim_refs_sha256` (`f1e57e98...e0d928`) относится к `eval/sim_refs.json` до коммита `dd68c3f` (`data/finetune/...`). Коммит `dd68c3f` переписал 61 путь на `data/raw/...` и изменил SHA-256 замороженного файла (сейчас `c3b20585...e3d138`); сигнатурный `refs_sha256` тоже другой (`1c01016a...` в записях против `8d09f99d...` по текущим путям). Поэтому `measure --refs eval/sim_refs.json` на таких результатах завершается кодом 2: `refs file sha256 mismatch`. Замороженный `eval/` не переписывался (совпадает с HEAD), исторические result JSON тоже; реальный прогон выполнен без опционального `--refs` (как исторический `v1_2400`), а `compare` остаётся строгим по записанной подписи `sim_refs_recorded`. `--refs` применим только к результатам, записанным с текущим `eval/sim_refs.json`.

## Входные данные

Для `measure` уже должны существовать:

- `--result` — result JSON из `run_eval` (`wer.per_phrase`, `sim.per_phrase`, `variant`, `seed`, `phrases_sha256`, `instruct`, `n_phrases`, `generation`, опционально `evaluation_identity`);
- `--audio-dir` — каталог с `generation_meta.json` и `<id>.wav` для тех же фраз;
- `--phrases` — JSONL фраз, например `eval/phrases.jsonl`.

Проверяется точное совпадение: набор `id` в phrases, `wer.per_phrase`, `sim.per_phrase`, `generation_meta.per_phrase` и WAV-файлов; SHA-256 и размер каждого WAV; `phrases_sha256`; seed фразы (`seed * 1000 + индекс`); `instruct`, `model`, `lora_adapter`, `base_model`; `generation_meta.params.num_step`, `guidance_scale`, `t_shift`. Любое расхождение — ошибка с кодом выхода `2`, файлы не пишутся.

Если в result есть `evaluation_identity`, `measure` проверяет его структуру и соответствие `result.generation` до расчётов, в том числе в dry-run; невалидный или противоречивый блок либо отсутствие `generation` при наличии блока — ошибка с кодом выхода `2`, файлы не пишутся. Исторический result без этого ключа остаётся допустимым: `measure` работает как раньше и не добавляет блок в `run.json`.

Опционально:

- `--refs FILE` — сверяет записанные в result хеши SIM-референсов; несовпадение SHA-256 файла (или содержимого, когда его можно проверить) либо отсутствие блока `sim.refs` — ошибка (код 2). Файл `eval/sim_refs.json` заморожен и только читается; его исторические пути `data/raw/...` разрешаются при чтении в `artifacts/inputs/raw/...` без изменения хешей. Для старых result JSON, записанных до `dd68c3f`, флаг не работает: их `sim_refs_sha256` относится к прежней версии файла (см. «Исторический дрейф `--refs`» в начале документа).
- `--manifest FILE` (можно повторять) и `--audio-root DIR` — только вместе. Для dev-профилей: строки `split=train` пропускаются, `split=dev` должны иметь `clip_id` (или `id`), `source` `game` или `teacher`, путь `audio`/`audio_path` внутри `audio-root` и совпадающий SHA-256 (`wav_sha256`/`audio_sha256`/`sha256`). Группы `game` и `teacher` считаются раздельно.

Для dev-профилей из производного манифеста:

```bash
--manifest artifacts/runs/data_quality/20261227T182906Z-derived/manifest.jsonl \
--audio-root artifacts/inputs/dataset
```

## Идентичность оценки (`evaluation_identity`)

`mita/eval/identity.py` (только стандартная библиотека, ADR-0003 шаг 4) формирует необязательный верхнеуровневый блок `evaluation_identity` (`schema_version: 1`) в result JSON `run_eval` и `eval_gguf`. `measure` проверяет блок из входного result и копирует его в свой `run.json`; `compare` проверяет согласованность блоков. `measure` и `compare` не перечитывают исторические каталоги сборок: проверка идёт по `generation`, встроенному в result/`run.json`.

**`kind: "build"`** — оценивался файл внутри `artifacts/models/<build-id>/`:

```json
{
  "schema_version": 1,
  "kind": "build",
  "build_id": "20261226T000208Z-r16-s2400",
  "build_manifest_sha256": "<sha256 точных байтов build.json>",
  "build_status": "complete",
  "payload": {"model": "models/model.safetensors"}
}
```

`build_id` выводится только из пути под `artifacts/models/` (переопределения ярлыком нет). `build_status` — `complete` или `incomplete`: валидированный инвентаризованный `incomplete`-манифест допускается и записывается как есть. `payload` — роли и пути относительно каталога сборки: `model` (`models/model.safetensors` или `models_compact_pruned/model.safetensors`); для GGUF — `base_gguf` (`models_gguf/omnivoice-mita-base-{F16,Q8_0,Q4_K_M}.gguf`) и `codec_gguf` (`models_gguf/omnivoice-mita-tokenizer-F32.gguf`).

Разрешение build-идентичности проверяет валидный `build_id`, `build.json` через `validate_manifest_doc(..., require_complete=False)`, `build_manifest_sha256` по точным байтам манифеста и совпадение относительного пути, SHA-256 и размера оценённого файла с записью в `build.json.files`. `IdentityError` (явный отказ, без тихого fallback) — отсутствующий или невалидный манифест, файла нет в инвентаре, несовпадение хеша/размера, выход пути за пределы сборки, пара GGUF из разных сборок, смесь build-файла с внешним файлом, а также отсутствие `model_sha256`/`model_bytes` (или GGUF-отпечатков) у свежих метаданных для пути внутри `artifacts/models/`.

**`kind: "checkpoint"`** — оценивался LoRA-адаптер:

```json
{
  "schema_version": 1,
  "kind": "checkpoint",
  "adapter": {"path_resolved": "...", "sha256": "...", "bytes": 123},
  "base_model": {"model": "k2-fsa/OmniVoice", "sha256": "...", "bytes": 123}
}
```

`base_model` и поля `sha256`/`bytes`/`path_resolved` опциональны (попадают, только если записаны в `generation`). `build_id` в checkpoint-блоке запрещён.

**`kind: "standalone"`** — внешняя merged-модель или GGUF вне `artifacts/models/`, с отпечатками содержимого:

```json
{
  "schema_version": 1,
  "kind": "standalone",
  "payload": {"model": {"path": "...", "sha256": "...", "bytes": 123}}
}
```

Для GGUF роли `base_gguf`/`codec_gguf`; `build_id` отсутствует.

Блок не пишется, когда идентичность нельзя подтвердить: неявная upstream-база (`k2-fsa/OmniVoice` без локального файла), принятые WAV (`--adopt-wavs`), внешняя модель/GGUF без `model_sha256`/`model_bytes` (или GGUF-отпечатков), checkpoint без `adapter_sha256`, а также исторические reuse-метаданные без отпечатков (`run_eval --reuse-audio`, `eval_gguf --skip-render`/`--adopt-wavs`): для них `allow_missing_fingerprints=True` опускает непроверяемый блок, но не отключает проверки валидного build-манифеста. Ошибка разрешения идентичности — явный отказ: `run_eval` и `eval_gguf` завершаются с сообщением `evaluation identity failed: ...` (код 1) и не пишут result; `measure` отклоняет невалидный входной блок с кодом 2 до любых записей.

## Окружение

### Windows (MSYS2 bash, из корня проекта)

Изолированное GPU-окружение eval_v2 создаётся по `requirements/eval_v2.txt` (Python 3.12, torch/torchaudio `2.8.0+cu128` с официального индекса PyTorch cu128). **Нужна CUDA**: speaker и NISQA работают на CUDA и без неё завершаются ошибкой, тихого CPU-fallback нет.

```bash
export PYTHONPATH='C:\develop\omnivoice-lora;C:\develop\omnivoice-lora\vendor\OmniVoice'
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
PY=artifacts/cache/eval_v2/.venv/Scripts/python.exe
```

Модели: `--speaker-dir artifacts/cache/eval_v2/models/tts_eval_models`, `--nisqa-dir artifacts/cache/eval_v2/models/nisqa`. Проверка окружения: `artifacts/cache/eval_v2/PROVENANCE.md`.

### work-ai (Linux, исторический CPU reference)

```bash
REPO=/path/to/omnivoice-lora          # каталог с mita/
BASE=/deploy/train/omnivoice/eval_v2
export PYTHONPATH="$REPO:$BASE/speaker_cpu_check/vendor_omnivoice"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
PY="$BASE/.venv/bin/python"
```

Модели: `--speaker-dir "$BASE/models/tts_eval_models"`, `--nisqa-dir "$BASE/models/nisqa"`. Если используется изолированная серверная копия кода, замените `$REPO` на `$BASE/speaker_cpu_check/repo` (`PYTHONPATH="$BASE/speaker_cpu_check/repo:$BASE/speaker_cpu_check/vendor_omnivoice"`). Исторический reference на work-ai был CPU-only; для текущего кода с CUDA-требованием нужен GPU-инстанс или другой CUDA-хост.

## measure

```text
python -m mita.eval.extended measure \
  --audio-dir DIR --result FILE --phrases FILE --out NEW_DIR \
  [--refs FILE] [--manifest FILE ...] [--audio-root DIR] \
  [--f0] [--speaker-dir DIR] [--nisqa-dir DIR] [--write]
```

Без `--write` это dry-run: проверяются входы, профили и (при наличии) `evaluation_identity`, `AudioMetrics` не загружается, каталог не создаётся. С `--write` пишутся `run.json`, `measurements.jsonl`, `profiles.json`, а при наличии speaker-эмбеддингов — `embeddings.npy`. `run.json` содержит `outputs`, `generation` и, если он был во входном result, проверенный `evaluation_identity` (копия без изменений; для legacy result ключ отсутствует).

Пример для Windows (dry-run; для записи добавьте `--write` и новый `--out`; `--refs` необязателен и подходит только для результатов, записанных с текущим `eval/sim_refs.json`):

```bash
"$PY" -m mita.eval.extended measure \
  --audio-dir artifacts/runs/eval/audio/<variant> \
  --result artifacts/runs/eval/results/<variant>.json \
  --phrases eval/phrases.jsonl \
  --manifest artifacts/runs/data_quality/20261227T182906Z-derived/manifest.jsonl \
  --audio-root artifacts/inputs/dataset \
  --f0 \
  --speaker-dir artifacts/cache/eval_v2/models/tts_eval_models \
  --nisqa-dir artifacts/cache/eval_v2/models/nisqa \
  --out artifacts/runs/eval/<name>
```

Тот же вызов на work-ai:

```bash
"$PY" -m mita.eval.extended measure \
  --audio-dir artifacts/runs/eval/audio/<variant> \
  --result artifacts/runs/eval/results/<variant>.json \
  --phrases eval/phrases.jsonl \
  --manifest artifacts/runs/data_quality/20261227T182906Z-derived/manifest.jsonl \
  --audio-root artifacts/inputs/dataset \
  --f0 \
  --speaker-dir "$BASE/models/tts_eval_models" \
  --nisqa-dir "$BASE/models/nisqa" \
  --out artifacts/runs/eval/<name>
```

`--f0`, `--speaker-dir` и `--nisqa-dir` опциональны: без них соответствующие метрики остаются `null` с ошибкой `unavailable:...:disabled`. Профили считаются с `--f0` и `--speaker-dir`, без NISQA.

## Нормализованные записи и версии метрик

Result JSON `run_eval` и `eval_gguf` содержат аддитивную карту `records`: POSIX-пути файлов относительно каталога результатов.

- `run_eval`: `result` (`<variant>.json`), `wer` (`<variant>.wer.json`, если WER считался), `sim` (`<variant>.json` — result с встроенным `sim`, если SIM считался), `index` (`index.json`).
- `eval_gguf`: `result` (`<variant>.json`), `wer` (`<variant>.wer.json`, если WER считался), `sim` (`<variant>.json`, если SIM считался), `index` (`gguf_index.json`), `render_log` (`logs/<variant>.render.log`, только при обычном рендере; при `--skip-render`/`--adopt-wavs` ключа нет).

Версии метрик в новых результатах:

- WER JSON: `asr.faster_whisper_version` — фактически установленная версия дистрибутива `faster-whisper` (или `null`, если версию не удалось определить).
- SIM (в result JSON): `sim.sim_algo_version: "sim-ecapa-wavlm-v1"`, `sim.sim_model_id: "ECAPA_TDNN_WAVLM:wavlm_large_finetune"`.

Поля аддитивны: старые result JSON без `records` и новых полей версий остаются читаемыми; `measure`/`compare` их не требуют.

## compare

```text
python -m mita.eval.extended compare \
  --runs RUN_DIR [RUN_DIR ...] --baseline VARIANT --out NEW_DIR [--write]
```

`--runs` принимает один или несколько каталогов измерений (можно повторять `--runs`). `--baseline` — значение `variant` из `run.json`, а не путь. Для варианта можно передать несколько seed-прогонов; у всех вариантов наборы seed и `id` фраз должны совпадать. Дубликат пары `variant + seed` отклоняется.

```bash
"$PY" -m mita.eval.extended compare \
  --runs artifacts/runs/eval/<base_s1234> artifacts/runs/eval/<cand_s1234> \
  --baseline <base_variant> \
  --out artifacts/runs/eval/<comparison>
```

Без `--write` выводится только сводка. С `--write` создаются `comparison.json` и `report.md`.

Строгая сопоставимость требует совпадения `phrases_sha256` и `id` фраз, `audio_metrics` (версии и конфиг бэкендов, включая пути к моделям), фактического содержимого профилей, глобальных условий синтеза (`instruct`, `params`, `sampling_rate`), записанных хешей SIM-референсов и seed-наборов. Поэтому сравнивать прогоны из разных окружений или с разными путями к моделям нельзя — `compare` завершится ошибкой.

### Что означает `not_strict`

`comparability.status = "not_strict"` (и `strict: false`) не отменяет расчёт дельт. Он означает, что сравнение прошло по наборам фраз, seed, условиям синтеза, профилям и метаданным аудио, но не хватает требуемых content-хешей из upstream-результата: например, в result нет `sim.refs` с `refs_sha256`/`sim_refs_sha256`, либо у merged-модели/адаптера/базовой модели нет `model_sha256`/`adapter_sha256`/`base_model_sha256`. Причины перечислены в `comparability.not_strict_reasons`, статусы проверок — в `comparability.checks`. Если известные хеши конфликтуют, это ошибка, а не `not_strict`.

### Связка идентичности (`identity_linkage`)

`compare` проверяет `evaluation_identity` из `run.json` каждого прогона против встроенного `generation` и согласованность между seed-прогонами одного варианта; разные варианты не обязаны иметь общую идентичность. В `comparison.json` добавляются верхнеуровневый блок `identity_linkage` и `variants.<variant>.identity_linkage`, в `report.md` — раздел `## Evaluation identity linkage`.

Поля блока варианта: `status`, `available`, `complete`, `consistent`, `weights_consistent`, `conflicts`, `linkage_drift`, `missing`, `n_runs`, `runs` (записи `{seed, dir, evaluation_identity}`). Верхнеуровневый блок содержит `status`, `available`, `complete`, `consistent`, `weights_consistent` и `variants`.

- `ok` — идентичность есть у всех прогонов варианта и согласована;
- `partial` — идентичность есть не у всех; прогоны без неё перечислены в `missing`;
- `unavailable` — идентичности нет ни у одного прогона (исторические/legacy результаты);
- `drift` — тот же `build_id` и тот же оценённый payload (хеши/размеры весов совпадают), но отличаются байты `build.json`: запись в `linkage_drift` с кодом `build_manifest_changed` (возможное различие `build_status` указывается там же). Это не конфликт весов и не ошибка.

Общий статус: `drift`, если он есть хотя бы у одного варианта; `unavailable`, если все варианты `unavailable`; `ok`, если все `ok`; иначе `partial`.

Конфликты — ошибка с кодом выхода 2, `comparison.json` и `report.md` не пишутся: невалидный по структуре блок, противоречие `generation`, разные виды идентичности у одного варианта, разные `build_id`/роли/пути payload/хеши или размеры весов, несовпадение `adapter.sha256`/`bytes`/`path_resolved` или `base_model`, одинаковый `build_manifest_sha256` при разном `build_status`. Отсутствие идентичности конфликтом не считается.

`identity_linkage` не участвует в `comparability.not_strict_reasons`: наличие, неполнота или отсутствие идентичности не меняет `strict`/`not_strict` и правила строгой сопоставимости.

## Ссылка на запись оценки в релизе

Автоматического eval-гейта и валидатора нет: продвижение релиза остаётся ручным, а `evidence` в `artifacts/releases/<release-id>.json` — массив произвольных JSON-элементов (пустой тоже допустим). Необязательное соглашение: в `evidence` можно сослаться на запись оценки (например, `run.json` из `measure` или result JSON с `evaluation_identity`), указав репо-относительный путь записи, SHA-256 файла записи и `build_id`; сама запись несёт `build_manifest_sha256`. Например, элемент `evidence`:

```json
{
  "path": "artifacts/runs/eval/<name>/run.json",
  "sha256": "<sha256 файла записи>",
  "build_id": "<build-id>"
}
```

Имена полей — пример соглашения, код его не проверяет; произвольные элементы `evidence` остаются допустимыми.

## Как читать результаты

- Единого балла и рейтинга нет: каждая метрика отчитывается отдельно.
- `null` в JSON и `N/A` в `report.md` означают «измерения нет», а не ноль.
- Ошибки аудио — строки вида `<kind>:<component>:<reason>`: `unavailable` (бэкенд выключен, нет пакета/весов), `error` (сбой загрузки/инференса), `not_applicable` (например, клип слишком короткий для drift или NISQA). Счётчики по видам — в `errors_by_kind`.
- `measure`: WER micro и части S/D/I из result, CER micro по нормализованным ref/hyp без пробелов, SIM best/centroid (`mean`, `p05`, `min`, `max`), темп речи, аудио-метрики, флаги (кандидаты, не диагнозы), текстовые флаги (`extra_repetition`, `truncation`), проблемы таймкодов, распределения и расстояния к профилям.
- `compare`: парные дельты `variant - baseline` по одинаковым `id` и seed; строки с пропуском с одной стороны попадают в `missing` и не дают дельты. Есть разброс по seed, косинусная согласованность L2-нормированных эмбеддингов, расстояния до профилей `1 - cosine`, новые флаги и проблемы таймкодов.
- `compare`, `identity_linkage`: отдельный отчёт о связанности идентичности по seed-прогонам варианта. `unavailable`/`partial` не делают сравнение нестрогим, `drift` (`build_manifest_changed`) не является ошибкой.

## Ограничения и лицензии

- UTMOS не поддерживается: у `AudioMetrics` сигнатура `(f0, speaker_dir, nisqa_dir)`, флага `--utmos-dir` нет.
- Speaker и NISQA считаются на CUDA (torch/torchaudio `2.8.0+cu128` из `requirements/eval_v2.txt`), офлайн, без автозагрузок; при недоступной CUDA бэкенды возвращают `unavailable:<component>:cuda_unavailable`, а не тихий CPU-fallback. Speaker-бэкенду нужны пакеты `torch`, `torchaudio`, `s3prl`, `omnivoice` и локальные веса с закреплёнными SHA-256; NISQA — `torch`, `torchaudio`, `librosa`, `numpy`, `pandas`, `matplotlib`, `tqdm`, `scipy`, локальный код и веса с pinned SHA-256; F0 — `parselmouth`. Ресемплинг — только `torchaudio` (`sinc_interp_hann`), без fallback.
- Диапазоны применимости: F0 от 0.1 с, speaker drift только для клипов не короче 6 с (окна 4 с с шагом 2 с), NISQA может вернуть `not_applicable` на слишком коротком/длинном аудио. Значения в этих случаях остаются `null`.
- NISQA: код MIT, веса — **CC BY-NC-SA 4.0** (атрибуция, некоммерческое использование, share-alike). Не распространяйте веса NISQA и учитывайте некоммерческое ограничение при использовании метрик NISQA.
- Speaker-веса: `k2-fsa/TTS_eval_models` (Apache-2.0), WavLM Large (MIT).
