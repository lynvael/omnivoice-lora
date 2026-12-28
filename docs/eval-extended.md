# Расширенная оценка V2: `measure` и `compare`

Модуль `mita.eval.extended` добавляет к существующему `run_eval` измерения и парные сравнения. Он не меняет `eval/` и `artifacts/inputs/`: читает готовые result JSON, `generation_meta.json`, WAV и `phrases.jsonl`, а пишет только в новый каталог `artifacts/runs/eval/<name>`.

Обе команды по умолчанию работают в режиме dry-run: проверяют входы, печатают план и ничего не создают. `--write` создаёт новый каталог; существующий каталог и путь внутри `eval/` или входных данных отклоняются.

**Замороженный `eval/` только для чтения.** `measure`/`compare` не пишут в `eval/` и `artifacts/inputs/`; производный `baseline.json` создаётся в `<results_dir>/baseline.json` (по умолчанию `artifacts/runs/eval/results/baseline.json`), а не в `eval/`. Остальные писатели оценки (`run_eval`, `eval_gguf`, `make_baseline`, `speaker_sim`) используют `mita/eval/eval_guard.py`: проверяют имена вариантов как безопасные компоненты пути и отклоняют запись в замороженный `eval/`, `artifacts/inputs`, `artifacts/derived`, `artifacts/releases`, корень `artifacts/models` и продвинутые сборки, кодовые/отслеживаемые каталоги и файлы с именами секретов. `speaker_sim --make-refs` требует `--make-refs-out` вне `eval/` и не перезаписывает `eval/sim_refs.json` даже с `--force`; исторический `eval/sim_refs.json` хранит пути `data/raw/finetune/audio/...`, которые код разрешает при чтении в `artifacts/inputs/raw/...`, сохраняя исходную строку пути в `refs_sha256`.

**Статус:** реальный полный `measure --write`/`compare` на чекпоинтах локально не запускался; UTMOS намеренно исключён. На Windows (RTX 3060 Ti, `artifacts/cache/eval_v2/.venv`, torch/torchaudio `2.8.0+cu128`) проверены синтетический `AudioMetrics` на 6-секундном WAV (F0, NISQA, speaker; модели на CUDA, `errors: []`) и целевые тесты `tests/test_eval_extended.py` + `tests/test_eval_extended_audio.py` (73 passed). На work-ai (CPU, исторический reference) CLI проверен на синтетике, 70 тестов проходили до GPU-перевода; текущий код требует CUDA для speaker/NISQA.

## Входные данные

Для `measure` уже должны существовать:

- `--result` — result JSON из `run_eval` (`wer.per_phrase`, `sim.per_phrase`, `variant`, `seed`, `phrases_sha256`, `instruct`, `n_phrases`, `generation`);
- `--audio-dir` — каталог с `generation_meta.json` и `<id>.wav` для тех же фраз;
- `--phrases` — JSONL фраз, например `eval/phrases.jsonl`.

Проверяется точное совпадение: набор `id` в phrases, `wer.per_phrase`, `sim.per_phrase`, `generation_meta.per_phrase` и WAV-файлов; SHA-256 и размер каждого WAV; `phrases_sha256`; seed фразы (`seed * 1000 + индекс`); `instruct`, `model`, `lora_adapter`, `base_model`; `generation_meta.params.num_step`, `guidance_scale`, `t_shift`. Любое расхождение — ошибка с кодом выхода `2`, файлы не пишутся.

Опционально:

- `--refs eval/sim_refs.json` — сверяет записанные в result хеши SIM-референсов; несовпадение или отсутствие блока `sim.refs` — ошибка. Файл `eval/sim_refs.json` заморожен и только читается; его исторические пути `data/raw/...` разрешаются при чтении в `artifacts/inputs/raw/...` без изменения хешей.
- `--manifest FILE` (можно повторять) и `--audio-root DIR` — только вместе. Для dev-профилей: строки `split=train` пропускаются, `split=dev` должны иметь `clip_id` (или `id`), `source` `game` или `teacher`, путь `audio`/`audio_path` внутри `audio-root` и совпадающий SHA-256 (`wav_sha256`/`audio_sha256`/`sha256`). Группы `game` и `teacher` считаются раздельно.

Для dev-профилей из производного манифеста:

```bash
--manifest artifacts/runs/data_quality/20261227T182906Z-derived/manifest.jsonl \
--audio-root artifacts/inputs/dataset
```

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

Без `--write` это dry-run: проверяются входы и профили, `AudioMetrics` не загружается, каталог не создаётся. С `--write` пишутся `run.json`, `measurements.jsonl`, `profiles.json`, а при наличии speaker-эмбеддингов — `embeddings.npy`.

Пример для Windows (dry-run; для записи добавьте `--write` и новый `--out`):

```bash
"$PY" -m mita.eval.extended measure \
  --audio-dir artifacts/runs/eval/audio/<variant> \
  --result artifacts/runs/eval/results/<variant>.json \
  --phrases eval/phrases.jsonl \
  --refs eval/sim_refs.json \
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

## Как читать результаты

- Единого балла и рейтинга нет: каждая метрика отчитывается отдельно.
- `null` в JSON и `N/A` в `report.md` означают «измерения нет», а не ноль.
- Ошибки аудио — строки вида `<kind>:<component>:<reason>`: `unavailable` (бэкенд выключен, нет пакета/весов), `error` (сбой загрузки/инференса), `not_applicable` (например, клип слишком короткий для drift или NISQA). Счётчики по видам — в `errors_by_kind`.
- `measure`: WER micro и части S/D/I из result, CER micro по нормализованным ref/hyp без пробелов, SIM best/centroid (`mean`, `p05`, `min`, `max`), темп речи, аудио-метрики, флаги (кандидаты, не диагнозы), текстовые флаги (`extra_repetition`, `truncation`), проблемы таймкодов, распределения и расстояния к профилям.
- `compare`: парные дельты `variant - baseline` по одинаковым `id` и seed; строки с пропуском с одной стороны попадают в `missing` и не дают дельты. Есть разброс по seed, косинусная согласованность L2-нормированных эмбеддингов, расстояния до профилей `1 - cosine`, новые флаги и проблемы таймкодов.

## Ограничения и лицензии

- UTMOS не поддерживается: у `AudioMetrics` сигнатура `(f0, speaker_dir, nisqa_dir)`, флага `--utmos-dir` нет.
- Speaker и NISQA считаются на CUDA (torch/torchaudio `2.8.0+cu128` из `requirements/eval_v2.txt`), офлайн, без автозагрузок; при недоступной CUDA бэкенды возвращают `unavailable:<component>:cuda_unavailable`, а не тихий CPU-fallback. Speaker-бэкенду нужны пакеты `torch`, `torchaudio`, `s3prl`, `omnivoice` и локальные веса с закреплёнными SHA-256; NISQA — `torch`, `torchaudio`, `librosa`, `numpy`, `pandas`, `matplotlib`, `tqdm`, `scipy`, локальный код и веса с pinned SHA-256; F0 — `parselmouth`. Ресемплинг — только `torchaudio` (`sinc_interp_hann`), без fallback.
- Диапазоны применимости: F0 от 0.1 с, speaker drift только для клипов не короче 6 с (окна 4 с с шагом 2 с), NISQA может вернуть `not_applicable` на слишком коротком/длинном аудио. Значения в этих случаях остаются `null`.
- NISQA: код MIT, веса — **CC BY-NC-SA 4.0** (атрибуция, некоммерческое использование, share-alike). Не распространяйте веса NISQA и учитывайте некоммерческое ограничение при использовании метрик NISQA.
- Speaker-веса: `k2-fsa/TTS_eval_models` (Apache-2.0), WavLM Large (MIT).
