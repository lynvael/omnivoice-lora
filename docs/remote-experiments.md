# Удалённые эксперименты на `work-ai`

Runbook для запуска train-конфигов OmniVoice LoRA, оценки checkpoint-ов и работы с артефактами на сервере `work-ai` (H200). Вся серверная работа идёт только в `/deploy/train`: код, окружения, данные, прогоны, кэши и логи лежат там.

Локальный CLI — пять отдельных небольших команд из `mita/remote/`, запускаются из корня проекта в MSYS2 bash через проектный venv:

```bash
.venv/Scripts/python.exe -m mita.remote.deploy    [TARGET] [--host HOST] [--write]
.venv/Scripts/python.exe -m mita.remote.run_train CONFIG [--host HOST] [--root ROOT] [--write]
.venv/Scripts/python.exe -m mita.remote.run_eval  RUN_ID [--host HOST] [--root ROOT] [--write]
.venv/Scripts/python.exe -m mita.remote.run_pull  RUN_ID [--report | --checkpoints | --both] [--steps N,N,...] [--force] [--host HOST] [--root ROOT] [--write]
.venv/Scripts/python.exe -m mita.remote.run_clean RUN_ID [--report] [--discard-unexported] [--host HOST] [--root ROOT] [--write]
```

Все изменяющие команды по умолчанию работают как dry-run и что-либо меняют только с `--write`. У всех есть `--host` (по умолчанию `work-ai`); у всех, кроме `deploy`, есть `--root` (по умолчанию `/deploy/train`), у `deploy` вместо него позиционный `TARGET` (по умолчанию `/deploy/train`).

## Назначение и границы

Пять команд независимы и выполняют по одному действию. На сервере нет каталога экспериментов, `exp_id`, `--steps-cap`, конечного автомата стадий, индекса, baseline и автоматической цепочки train → eval: каждый следующий шаг запускает пользователь. Сравнение метрик с базовым конфигом или другими прогонами на сервере не выполняется — это делается локально по скачанным данным.

- Обучение и оценка — detached worker-ы на сервере. Одновременно выполняется не более одной GPU-задачи: глобальный лок `artifacts/runs/.gpu.lock` плюс лок прогона/вида `.train.lock` / `.eval.lock`. Если лок занят, worker не запускается, пишет `status: "lock_busy"` в соседний файл `<kind>.lock_busy.json` (`train.lock_busy.json` / `eval.lock_busy.json`) и не трогает прежний `<kind>.result.json`.
- Worker пишет лог в `artifacts/logs/<run-id>/train.log` или `eval.log` и итоговый JSON в `artifacts/runs/experiments/<run-id>/train.result.json` или `eval.result.json`. Команда запуска печатает PID, пути и команду мониторинга; следить за ходом можно через `ssh work-ai 'tail -f <log>'`. Завершение определяется по result-файлу: у обучения `status == "ok"`, у оценки `status == "ok"` и `overall_status == "ok"`.
- `deploy` — идемпотентная подготовка сервера: preflight, синхронизация кода/данных по allowlist, три окружения, HF-кэш и offline-проверка.
- `run_train` — подготовка каталога прогона, preflight и запуск обучения.
- `run_eval` — оценка всех ожидаемых checkpoint-ов обученного прогона по замороженному протоколу; только метрики, без сравнений и дельт.
- `run_pull` — скачивание отчёта + eval-пакета, checkpoint-ов или всего вместе с проверкой размера и SHA-256 и записью подтверждения экспорта на сервере.
- `run_clean` — удаление training-артефактов (по умолчанию checkpoint-ов) с проверкой экспорта; с `--report` также удаляет eval-пакет и каталог отчёта.

Что не делается: несколько экспериментов одновременно; автоматический выбор лучшего checkpoint-а; переобучение при повторном eval; изменение отслеживаемых `configs/`, замороженного `eval/` и `vendor/OmniVoice`; работа с чужими процессами и чужими каталогами `/deploy/*`; локальные вычисления, кроме скачивания и сверки файлов.

## Предпосылки и `deploy`

### Локальная машина (Windows + MSYS2)

- Запуск только из MSYS2 bash; относительные пути аргументов считаются от корня репозитория.
- Нужны `ssh` и `rsync`. Предпочтительны MSYS2-бинарники из `C:\msys64\usr\bin` (`ssh.exe`, `rsync.exe`) с fallback на `PATH`; несовместимая пара «MSYS2 rsync + Windows OpenSSH» отклоняется. На этой машине стоят MSYS2 openssh и MSYS2 rsync; ключи доступны через junction `C:\msys64\home\illenium\.ssh` → `C:\Users\illenium\.ssh`.
- Проектный `.venv` (`uv sync --locked`, Python 3.12, без torch) используется только для локального CLI; серверные окружения создаёт `deploy`.
- Явный POSIX `TARGET` можно передавать из MSYS2: оболочка может переписать `/deploy/train` вроде `C:/msys64/deploy/train`, но `normalize_root` снимает MSYS/Git-префиксы (`C:/msys64`, `C:/msys32`, `C:/msys`, `C:/Program Files/Git`) и возвращает `/deploy/train`. Произвольные Windows-пути вроде `C:/deploy/train` отклоняются.

### Preflight-проверки

`deploy` без `--write` выполняет только чтение: локальные проверки и серверный preflight, затем печатает план действий (`PLAN`) без выполнения. Preflight:

| Проверка | Условие прохождения |
|---|---|
| `ssh-access` | SSH без пароля (`BatchMode=yes`) отвечает, `uname -s` = `Linux` |
| `root-exists-writable` | `/deploy/train` существует и writable |
| `disk-free` | свободно ≥ 40 GB (`MIN_FREE_GB = 40.0`) |
| `gpu` | хотя бы на одной GPU свободно ≥ 20 GiB VRAM (`GPU_MIN_FREE_MIB = 20 * 1024` MiB); занятость чужих процессов не блокирует, если свободной памяти хватает, и чужие процессы не трогаются |
| `uv-executable` | `~/.local/bin/uv` исполняется (`--version`) |
| `hf-source-omnivoice` | в `~/.cache/huggingface/hub/models--k2-fsa--OmniVoice/snapshots/*` есть полный snapshot: `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, каталог `audio_tokenizer/` |
| `python3-version` | `~/.local/bin/python3.12` не найден в `PATH` (иначе fail); системный `python3` не запускается и не требуется |
| `server-tools` | есть `rsync`, `setsid`, `nohup`, `sh` |

Локальные проверки `deploy`: наличие `ssh` и `rsync`; allowlist-источники кода и артефактов; обязательные файлы `vendor/eval_models` (размер и SHA-256); метаданные `vendor/OmniVoice`; наличие train-конфигов и необходимость `Qwen/Qwen3-0.6B` (нужен, только если какой-то конфиг не задаёт `init_from_checkpoint`; все текущие конфиги его задают).

### Что делает `deploy --write`

Сначала те же preflight-проверки; при любой ошибке preflight шаги не выполняются. Дальше шаги идут по порядку и останавливаются на первой ошибке (остальные помечаются «not run»):

1. Создаёт каталоги под `/deploy/train` (`.runtime/*` и `omnivoice/*`).
2. Синхронизирует код по allowlist (`rsync`, для кода с `--delete` в пределах каталога, исключая `__pycache__`, `*.pyc`, `.venv`, `.git` и т. п.): `mita`, `scripts`, `configs`, `eval`, `requirements`, `vendor/OmniVoice`, а также `pyproject.toml`, `uv.lock`, `.python-version`.
3. Синхронизирует данные (без `--delete`): `artifacts/derived/omni_v2` (отревьюенный derived-корпус, 1505 клипов), `artifacts/inputs/dataset`, `artifacts/inputs/raw`, `artifacts/inputs/eval/random100.jsonl`, `artifacts/runs/data_quality/20261227T182906Z-derived/manifest.jsonl`, `artifacts/cache/eval_v2/models`, `vendor/eval_models`. Старый `artifacts/derived/omni` на сервер не синхронизируется.
4. Сверяет обязательные веса `vendor/eval_models` на сервере (существование, размер, SHA-256).
5. Сохраняет снимок stat-метаданных общих внешних путей (`~/.cache/uv`, `~/.local/share/uv`, `~/.config/uv`, `~/.local/bin/uv`, `~/.cache/huggingface`) в `.runtime/locks/external-state.before`.
6. Ставит managed Python 3.12 через `~/.local/bin/uv python install 3.12` в `.runtime/python`.
7. Создаёт три pinned-окружения и сохраняет freeze-файлы в `.runtime/locks/`:
   - `omnivoice/vendor/OmniVoice/.venv` — torch/torchaudio `2.8.0+cu128`, transformers `5.3.0`, peft, accelerate, omnivoice (editable), s3prl `0.4.18`; проверяет реальную CUDA-операцию;
   - `omnivoice/artifacts/cache/eval_v2/.venv` — по `requirements/eval_v2.txt` с PyTorch cu128; проверяет CUDA;
   - `omnivoice/.venv` — `uv sync --locked --python 3.12`; проверяет, что `torch` не попал в проектный venv.
8. Копирует HF snapshot `k2-fsa/OmniVoice` из `~/.cache/huggingface` (только чтение источника) в проектный кэш `omnivoice/artifacts/cache/hf/hub/models--k2-fsa--OmniVoice`, сверяя файлы и SHA-256.
9. Скачивает eval ASR-модель `Systran/faster-whisper-large-v3` в проектный HF-кэш (единственный обязательный сетевой шаг; `Qwen/Qwen3-0.6B` скачивается только при необходимости по конфигам). Дальше HF работает offline.
10. Проверяет WER-стек (ctranslate2 видит CUDA, `wer.load_asr` даёт `cuda/float16`) и offline-загрузку HF snapshot/tokenizer/ASR только из проектного кэша.
11. Сверяет внешние пути с сохранённым снимком (должны быть без изменений) и наличие freeze-файлов.

Повторный `deploy --write` идемпотентен. После `deploy` все серверные команды выполняются с `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1` и остальной изоляцией окружения внутри `/deploy/train`.

## Конфиги, данные и run id

### Данные обучения

Обучение идёт на отревьюенном derived-корпусе `artifacts/derived/omni_v2` через `configs/data_config.json`: 1505 клипов = 1359 train (1081 teacher + 278 game) + 146 dev (119 teacher + 27 game), 72.08 мин train / 8.44 мин dev. Тексты взяты из derived-манифеста (98 текстов изменены относительно канонического корпуса); 92 game-клипа из аудита остаются в pending и в обучение не входят; teacher 1200 включён целиком. Шарды: train — 10, dev — 5; verify 7/7 PASS, `errors.jsonl` пуст. Старый `artifacts/derived/omni` (1597 клипов, до ревью) — исторический, в обучении не используется и на сервер не синхронизируется.

Канонический `configs/data_config.json` проверяется на сервере в read-only режиме (`prepare` без `--write`); при подготовке (`--write`) в каталоге эксперимента генерируется Linux-конфиг `data_config.json` с абсолютными путями и `data.lst` (при нескольких манифестах — дополнительные `data_<split>.lst`).

### Конфиги

В `configs/` отслеживаются `train_config_smoke.json` и 13 v2-конфигов (`v2_base` + 12 вариантов, включая `v2_r64_a64_fb_lr5e-5`). Каталога-реестра у инструмента больше нет: запустить можно любой конфиг, прошедший контракт `TrainingConfig` (фиксированные ключи/значения и настраиваемые `learning_rate`, `lora_r`, `lora_alpha`, `lora_dropout`, `lora_modules_to_save`, `steps`, `logging_steps`, `eval_steps`, `save_steps`). `steps`, `save_steps`, `eval_steps`, `logging_steps` берутся из конфига буквально, без `--steps-cap` и без изменения конфига на сервере.

| № | Имя | Конфиг (`configs/`) | Изменение относительно `v2_base` | Шаги |
|---|---|---|---|---|
| 0 | `smoke` | `train_config_smoke.json` | технический smoke (r16/a32, 60 шагов, save/eval каждые 30, logging 1) | 60 |
| 1 | `v2_base` | `train_config_mita_v2_base.json` | baseline: r16, α32, lr 1e-4, dropout 0.05 | 4800 |
| 2 | `v2_r8_a16` | `train_config_mita_v2_r8_a16.json` | `lora_r` 16→8, `lora_alpha` 32→16 | 4800 |
| 3 | `v2_r32_a64` | `train_config_mita_v2_r32_a64.json` | `lora_r` 16→32, `lora_alpha` 32→64 | 4800 |
| 4 | `v2_r64_a128` | `train_config_mita_v2_r64_a128.json` | `lora_r` 16→64, `lora_alpha` 32→128 | 4800 |
| 5 | `v2_r16_a16` | `train_config_mita_v2_r16_a16.json` | `lora_alpha` 32→16 | 4800 |
| 6 | `v2_r16_a64` | `train_config_mita_v2_r16_a64.json` | `lora_alpha` 32→64 | 4800 |
| 7 | `v2_lr5e-5` | `train_config_mita_v2_lr5e-5.json` | `learning_rate` 1e-4→5e-5 | 4800 |
| 8 | `v2_dropout_0` | `train_config_mita_v2_dropout_0.json` | `lora_dropout` 0.05→0.0 | 4800 |
| 9 | `v2_dropout_0p1` | `train_config_mita_v2_dropout_0p1.json` | `lora_dropout` 0.05→0.1 | 4800 |
| 10 | `v2_freeze_audio_embeddings` | `train_config_mita_v2_freeze_audio_embeddings.json` | `lora_modules_to_save` → `["audio_heads"]` (audio_embeddings заморожены) | 4800 |
| 11 | `v2_freeze_audio_heads` | `train_config_mita_v2_freeze_audio_heads.json` | `lora_modules_to_save` → `["audio_embeddings"]` (audio_heads заморожены) | 4800 |
| 12 | `v2_freeze_audio_both` | `train_config_mita_v2_freeze_audio_both.json` | `lora_modules_to_save` → `[]` (заморожены оба) | 4800 |
| 13 | `v2_r64_a64_fb_lr5e-5` | `train_config_mita_v2_r64_a64_fb_lr5e-5.json` | `lora_r` 16→64, `lora_alpha` 32→64, `lora_modules_to_save` → `[]`, `learning_rate` 1e-4→5e-5 | 4800 |

У v2-конфигов `save_steps = 200`, `eval_steps = 100`, `logging_steps = 10`, планировщик cosine с горизонтом `steps`, `warmup_ratio = 0.05` (для 4800 это 240 шагов warmup). Ожидаемые checkpoint-ы: у v2 — 200, 400, …, 4800 (24 штуки), у `smoke` — 30 и 60 (2 штуки).

### Формат run id

`run_train` формирует run id так: очищенное имя конфига без суффикса `.json` и без ведущего `train_config_` (недопустимые символы заменяются на `_`) + `-<steps>-<UTC timestamp>` в формате `YYYYMMDDTHHMMSSZ`. Например, для `configs/train_config_mita_v2_dropout_0.json` при 4800 шагах получится `mita_v2_dropout_0-4800-20261229T153012Z`. Run id — имя каталога на сервере и позиционный аргумент `run_eval`, `run_pull`, `run_clean`. Повторный запуск того же конфига в ту же секунду с тем же числом шагов даст коллизию; на сервере занятый run id тоже отклоняется.

## `run_train`

```bash
.venv/Scripts/python.exe -m mita.remote.run_train configs/train_config_mita_v2_dropout_0.json
.venv/Scripts/python.exe -m mita.remote.run_train configs/train_config_mita_v2_dropout_0.json --write
```

Можно передать полный путь, путь относительно корня/cwd или одно имя файла (поиск также в `configs/`). Конфиг копируется на сервер в `config.json` каталога эксперимента; SHA-256 сверяется с локальным.

Dry-run: локально проверяет конфиг (JSON, контракт `TrainingConfig`, известные/обязательные ключи, типы, значения, positive steps/eval/save/logging, `lora_modules_to_save`, scheduler); по ssh вызывает `mita.remote.training.prepare` без `--write` — read-only проверку сервера (наличие venv/accelerate, совпадение SHA-256 серверного конфига, валидность `configs/data_config.json`, манифестов и шардов, свободен ли run id, предварительный прогноз диска, GPU) — и печатает план: run id, шаги, ожидаемые checkpoint-ы, строки/шарды данных, диск, GPU, пути, `BLOCKED`-проблемы. Ничего не записывается.

`--write` выполняет prepare на сервере (`mita.remote.training.prepare`): создаёт `artifacts/runs/experiments/<run-id>/`, копирует `config.json`, готовит Linux-конфиг и списки данных, пишет `run.json` (метаданные, шаги, ожидаемые checkpoint-ы, данные), запускает vendor preflight (`config`, `scheduler`, `checkpoints`, `data`, `lora`; отчёт в `preflight.json`, лог в `artifacts/logs/<run-id>/preflight.log`), проверяет диск и создаёт пустой `artifacts/runs/train/<run-id>/`. При ошибке prepare (readiness, preflight, диск, копирование) созданные им каталоги этого запуска (`experiments/<run-id>`, `runs/train/<run-id>`, новые `logs/<run-id>`) откатываются, чтобы повторный запуск не упирался в остатки метаданных; обучение не запускается. Затем запускается detached worker (`mita.remote.training.trainer`) под GPU-локом и per-run локом; команда печатает PID и `monitor: ssh work-ai 'tail -f <...>/train.log'`.

Worker запускает `accelerate launch --num_processes 1 -m mita.train.train_entry` с `config.json`, `data_config.json` и output `artifacts/runs/train/<run-id>/`, следит за диском и после выхода тренера проверяет завершение:

- exit code 0;
- присутствуют все ожидаемые checkpoint-ы (`save_steps`-кратные плюс финальный `steps`), нет лишних шагов; каждый полный: есть `adapter_config.json` (валидный JSON) и непустой `adapter_model.safetensors`;
- в `train.log` последний `Step <N> |` равен `(steps // logging_steps) * logging_steps` и не превышает `steps`.

Итог пишется в `artifacts/runs/experiments/<run-id>/train.result.json`: `status` (`ok`, `failed`, `error`), `exit_code`, `started_at`, `finished_at`, `run_id`, `kind`, `checkpoints`, `expected_steps`, `problems`, `error`. При занятом локе `train.result.json` не перезаписывается: `status: "lock_busy"` пишется в соседний `train.lock_busy.json`. Обучение считается успешным только при `status == "ok"`. Лог обучения — `artifacts/logs/<run-id>/train.log`.

Диск-гард: резерв 50 GB, прогноз `expected_checkpoints * 3.25 GB + 6 GB`. Precheck требует `free >= 50 GB` и `free - forecast >= 50 GB`, иначе prepare падает с `insufficient disk for experiment`. Во время обучения проверка идёт периодически (каждые 45 с) и сразу после появления нового полного checkpoint-а; прогноз пересчитывается по среднему фактическому размеру готовых checkpoint-ов. Если свободного места или прогноза после оставшегося роста не хватает до 50 GB, worker шлёт SIGTERM группе тренера, при необходимости SIGKILL; готовые checkpoint-ы сохраняются, в `train.result.json` пишется `status: "error"`, `error: "disk_guard"`, eval не запускается.

## `run_eval`

```bash
.venv/Scripts/python.exe -m mita.remote.run_eval <run-id>
.venv/Scripts/python.exe -m mita.remote.run_eval <run-id> --write
```

Аргумент только `RUN_ID`. Шаги и ожидаемые checkpoint-ы берутся из `run.json`/`config.json` прогона на сервере, а не из произвольного содержимого каталога. Dry-run по ssh читает метаданные, `train.result.json`, наличие checkpoint-ов и preflight и печатает план (шаги, SHA-256 и id фраз, base model, интерпретаторы, пути, план по шагам с пропусками неполных checkpoint-ов). Обязательны успешный `train.result.json` (`status == "ok"`) и все ожидаемые checkpoint-ы `complete`; отсутствующий/неполный checkpoint — ошибка без частичного успеха. Preflight проверяет замороженные фразы (`eval/phrases.jsonl` против `eval/frozen.json`), `eval/sim_refs.json`, dev-манифест и аудио, `vendor/eval_models`, модели eval_v2, offline HF snapshot и три интерпретатора.

`--write` запускает detached worker (`mita.remote.evaluation.worker`) под GPU/eval-локами; команда печатает `run_id`, `eval_log`, `pid_file`, `eval_result`, `report_dir` и `monitor: ssh work-ai 'tail -n 80 <...>/eval.log'`. Если метаданные/обучение не готовы или checkpoint-ы неполны, worker не оценивает частичный набор, а записывает failed-отчёт (по возможности) и failed-result. Worker последовательно оценивает все ожидаемые checkpoint-ы:

1. `run_eval` в vendor venv — замороженный протокол: 20 фраз `eval/phrases.jsonl`, `instruct="mita"`, язык `ru` (зафиксирован в генераторе), `num_step=64`, `guidance_scale=2.0`, `t_shift=0.1`, `seed=1234`, `device=cuda:0`, базовая модель из offline HF-кэша; WER через faster-whisper large-v3, SIM против 60 референсов `eval/sim_refs.json`. Вариант называется `<run-id>-s<step>`; аудио — `artifacts/runs/eval/<run-id>/run_eval/audio/<variant>/*.wav`, результат — `.../run_eval/results/<variant>.json`.
2. `measure` в eval_v2 venv (`mita.eval.extended measure`) — расширенные метрики: F0, speaker-дрейф, NISQA MOS, dev-профили/эмбеддинги, CER/WER/SIM; каталог `artifacts/runs/eval/<run-id>/measure/s<step>/` (`run.json`, `measurements.jsonl`, `profiles.json` и др.).

Логи стадий — в `artifacts/runs/eval/<run-id>/logs/` (`run_eval_s<step>.log`, `measure_s<step>.log`). На сервере не считаются baseline, compare и дельты: метрики только измеряются и сводятся в отчёт, сравнение делается локально по скачанным данным.

Повторный `run_eval` возобновляет работу: валидные существующие результаты (`run_eval` result + `generation_meta.json` + WAV с совпадающими хешами и параметрами протокола, `measure` outputs) переиспользуются (`reused`); частичные или невалидные артефакты переносятся в `artifacts/runs/eval/<run-id>/quarantine/<stage>-<name>.<UTC>` и пересоздаются. При ошибке стадии в отчёт попадают failures, а `overall_status` становится `failed` (частичный успех не маскируется).

Результаты: `report.md`, `summary.json`, `checkpoints.csv` в `artifacts/runs/experiments/<run-id>/report/` и `eval.result.json` в `artifacts/runs/experiments/<run-id>/`. `report.md` содержит таблицу по шагам: `step`, WER %, SIM best, SIM centroid, NISQA MOS, F0 median Hz, `speaker_drift_min_to_full_cos`, статусы `run_eval`/`measure`, статус checkpoint-а и ошибки; колонок baseline/дельт нет. `checkpoints.csv` содержит те же метрики и длительности стадий. Пустые ячейки означают отсутствие данных, числа не подставляются. `eval.result.json` содержит `status`, `overall_status`, `failures`, `report`, `steps`, `quarantine_count`, `error`; при занятом локе он не перезаписывается, `lock_busy` пишется в `eval.lock_busy.json`. Оценка успешна при `eval.result.json` `status == "ok"` и `overall_status == "ok"`.

## `run_pull`

```bash
.venv/Scripts/python.exe -m mita.remote.run_pull <run-id>
.venv/Scripts/python.exe -m mita.remote.run_pull <run-id> --write
.venv/Scripts/python.exe -m mita.remote.run_pull <run-id> --checkpoints --steps 200,400,2400 --write
.venv/Scripts/python.exe -m mita.remote.run_pull <run-id> --both --write
```

Выборки взаимоисключающие, по умолчанию `--report`:

| Флаг | Что скачивается |
|---|---|
| `--report` (по умолчанию) | report (`artifacts/runs/experiments/<run-id>/report/{report.md,summary.json,checkpoints.csv}`) + полный eval-пакет (`artifacts/runs/eval/<run-id>/`: WAV, результаты, measure, логи, quarantine) |
| `--checkpoints` | только полные каталоги `checkpoint-<step>` |
| `--both` | report + eval-пакет + checkpoint-ы |

`--steps N,N,...` допустим только с `--checkpoints` или `--both`; каждый шаг должен существовать и быть полным, иначе ошибка. Без `--steps` скачиваются все полные checkpoint-ы; неполные пропускаются и показываются в диагностике; отсутствующие ожидаемые шаги из `run.json` также выводятся. `--report` вместе с `--steps` недопустим. Команда отказывает, если у прогона активен train/eval job.

Сервер строит манифест экспорта с размером и SHA-256 каждого файла и fingerprint/digest групп (`report`, `eval`, `train-<step>`); dry-run показывает группы, файлы, объёмы, missing/mismatch, диагностику checkpoint-ов и `BLOCKED`-причины, ничего не скачивая. `--write`:

- скачивает каждую нужную группу `rsync` во временный каталог `artifacts/scratch/remote_pull/<run-id>/<stamp>-<pid>/<group>/`;
- проверяет размер и SHA-256 каждого скачанного файла, переносит на место, удаляет scratch;
- уже совпадающие локальные файлы пропускает; отличающиеся блокируют группу, пока не передан `--force` (перезапись); путь, занятый не регулярным файлом (каталог, symlink), блокирует группу и с `--force` — его нужно убрать вручную;
- при ошибке скачивания/проверки останавливается и не отмечает экспорт;
- только после успешной проверки записывает на сервере подтверждение экспорта (receipts с digest/fingerprint/files/bytes по группам) в `artifacts/runs/experiments/<run-id>/exports.json`; подтверждение привязано к манифесту, проверенному при pull (`manifest_sha256` и digest/fingerprint групп), и перед записью сервер заново сверяет с ним файлы — если они изменились после манифеста, экспорт не отмечается.

Локальная раскладка повторяет серверные относительные пути от корня репозитория:

```
artifacts/runs/train/<run-id>/checkpoint-<step>/   полные checkpoint-ы
artifacts/runs/eval/<run-id>/                      eval-пакет
artifacts/runs/experiments/<run-id>/report/        отчёт
```

Полный checkpoint — весь каталог `checkpoint-<step>` (`adapter_model.safetensors`, `adapter_config.json`, `model.safetensors`, `optimizer.bin`, `scheduler.bin`, `random_states_0.pkl`, `train_config.json`, `tokenizer*` и др.); ориентир объёма — ~2.7 ГБ на checkpoint (24 checkpoint-а 4800-шагового прогона ≈ 65 ГБ).

## `run_clean`

```bash
.venv/Scripts/python.exe -m mita.remote.run_clean <run-id>
.venv/Scripts/python.exe -m mita.remote.run_clean <run-id> --write
.venv/Scripts/python.exe -m mita.remote.run_clean <run-id> --report --write
```

По умолчанию очищается только `artifacts/runs/train/<run-id>` (все checkpoint-ы). С `--report` дополнительно удаляются весь eval-пакет `artifacts/runs/eval/<run-id>/` и каталог отчёта `artifacts/runs/experiments/<run-id>/report/`. Всегда сохраняются: control-метаданные (`run.json`, `config.json`, `data_config.json`, `data.lst`, `preflight.json`, `train.result.json`, `eval.result.json`, `exports.json`), логи `artifacts/logs/<run-id>/`, кэши/модели/замороженные ассеты и все локальные файлы.

Dry-run показывает цели (delete/keep, exists, файлы, байты), пути к удалению, таблицу checkpoint-ов (`step`, размер, `complete`, `exported`, совпадение fingerprint), статусы report/eval, освобождаемый объём, сохраняемые пути и `BLOCKED`-причины. `--write` удаляет выбранные каталоги и печатает освобождённые байты и removed-пути.

Безопасность:

- отказ при активном job этого прогона или активном глобальном GPU-локе;
- отказ на symlink в пути или внутри удаляемого дерева и на путь, выходящий за корень проекта; удаляются только каталоги;
- для `--report` report и eval-пакет требуют актуального подтверждения экспорта (receipts в `exports.json` и совпадение текущих fingerprint/digest); неэкспортированные или изменившиеся после экспорта группы блокируются (сообщение подсказывает `run_pull ... --write`); уже отсутствующие после экспорта пропускаются;
- checkpoint-ы требуют экспорта; неэкспортированные удаляются только с `--discard-unexported`; изменившийся после экспорта checkpoint блокируется всегда, даже с `--discard-unexported`;
- повторный clean уже очищенного прогона — idempotent no-op («already clean; no changes»).

## Раскладка на сервере

```
/deploy/train/
  .runtime/                              HOME, TMP, managed Python 3.12, кэши uv/pip/torch/cuda/triton, locks
  omnivoice/                             проект (код, configs, eval, requirements, vendor)
    .venv/                               проектный venv (без torch)
    vendor/OmniVoice/.venv/              vendor venv (torch cu128)
    artifacts/cache/eval_v2/             eval_v2 venv + models
    artifacts/cache/hf/                  проектный HF-кэш (OmniVoice, faster-whisper)
    artifacts/inputs/{raw,dataset,eval}/
    artifacts/derived/omni_v2/
    artifacts/runs/
      train/<run-id>/checkpoint-<step>/  checkpoint-ы
      eval/<run-id>/                     run_eval/{audio,results}/, measure/s<step>/, logs/, quarantine/
      experiments/<run-id>/              run.json, config.json, data_config.json, data.lst,
                                         preflight.json, train.result.json, eval.result.json,
                                         exports.json, report/{report.md,summary.json,checkpoints.csv}
      .gpu.lock                          глобальный слот GPU-задачи
      experiments/<run-id>/.train.lock   лок job-а прогона
      experiments/<run-id>/.eval.lock
    artifacts/logs/<run-id>/             train.log, eval.log, train.pid, eval.pid, preflight.log
```

- Все пути команд, кэши, venv и tmp задаются env-префиксом внутри `/deploy/train` (`HOME=.../.runtime/home`, `TMPDIR=.../.runtime/tmp`, `HF_HOME=.../artifacts/cache/hf`, `UV_PYTHON_INSTALL_DIR=.../.runtime/python` и т. д.). Пути вне корня отклоняются.
- Разрешённые внешние пути: `~/.local/bin/uv` — только запуск; `~/.cache/huggingface` — только чтение как источник копии `k2-fsa/OmniVoice`. `~/.local/bin/python3.12` запрещён.
- Чужие каталоги `/deploy/*` не читаются и не изменяются; чужие процессы не останавливаются и не перечисляются.
- HF после `deploy` работает offline; сетевые шаги при `deploy` явные: скачивание `Systran/faster-whisper-large-v3` в проектный кэш (и `Qwen/Qwen3-0.6B`, только если он нужен конфигам).
- `deploy` сверяет stat-метаданные общих внешних путей до и после, чтобы подтвердить, что они не изменены.
- Проектный venv специально проверяется на отсутствие `torch`; torch живёт только в vendor venv и eval_v2 venv.
- Старые артефакты серии на сервере и локально остаются историческими. Новые команды работают с новым форматом прогона (`run.json`, `train.result.json`, `eval.result.json`, `exports.json`); старые прогоны без этих файлов не оцениваются и не считаются подготовленными.

## Пример цикла

```bash
# 1. Подготовка сервера (один раз; dry-run, затем запись)
.venv/Scripts/python.exe -m mita.remote.deploy
.venv/Scripts/python.exe -m mita.remote.deploy --write
# при необходимости явный POSIX target:
# .venv/Scripts/python.exe -m mita.remote.deploy /deploy/train --write

# 2. Обучение
.venv/Scripts/python.exe -m mita.remote.run_train configs/train_config_mita_v2_dropout_0.json
.venv/Scripts/python.exe -m mita.remote.run_train configs/train_config_mita_v2_dropout_0.json --write
# в выводе: run_id, pid, monitor: ssh work-ai 'tail -f .../artifacts/logs/<run-id>/train.log'
# ждать artifacts/runs/experiments/<run-id>/train.result.json -> status "ok"

# 3. Оценка (после успешного обучения)
.venv/Scripts/python.exe -m mita.remote.run_eval <run-id>
.venv/Scripts/python.exe -m mita.remote.run_eval <run-id> --write
ssh work-ai 'tail -f /deploy/train/omnivoice/artifacts/logs/<run-id>/eval.log'
# ждать artifacts/runs/experiments/<run-id>/eval.result.json -> status "ok", overall_status "ok"

# 4. Скачать отчёт и eval-пакет (по умолчанию --report), при желании checkpoint-ы
.venv/Scripts/python.exe -m mita.remote.run_pull <run-id>
.venv/Scripts/python.exe -m mita.remote.run_pull <run-id> --write
.venv/Scripts/python.exe -m mita.remote.run_pull <run-id> --both --steps 200,2400 --write

# 5. Чистка на сервере: сначала checkpoint-ы, затем при необходимости eval/report
.venv/Scripts/python.exe -m mita.remote.run_clean <run-id>
.venv/Scripts/python.exe -m mita.remote.run_clean <run-id> --write
.venv/Scripts/python.exe -m mita.remote.run_clean <run-id> --report --write

# 6. Следующий эксперимент — с шага 2
```

Метрики для сравнения вариантов берите из скачанных `artifacts/runs/eval/<run-id>/run_eval/results/*.json`, `artifacts/runs/eval/<run-id>/measure/s<step>/run.json` или `artifacts/runs/experiments/<run-id>/report/checkpoints.csv`; сравнение и дельты считаются локально. Запуск только из MSYS2 bash; в `PATH` должны быть `ssh` и `rsync` (их наличие и совместимость проверяет `deploy`). Секретов в командах и документах нет; ключи SSH используются через обычный `ssh` (`BatchMode=yes`). В примерах используются плейсхолдеры `<run-id>`.
