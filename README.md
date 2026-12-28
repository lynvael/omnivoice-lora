# OmniVoice LoRA: голос Миты

LoRA-дообучение [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) 0.2.1 (LoRA r=16, alpha=32 на `Qwen/Qwen3-0.6B`) под Миту из MiSide (русская озвучка DreamCast). Текущий релиз `r16-2400` собран из LoRA-чекпоинта `mita_clean_run1/checkpoint-2400` поверх чистой базы; исходный чекпоинт удалён при сокращении хранения, поэтому релиз нельзя пересобрать из исходника (см. «Текущий релиз и хранение»).

- Готовые модели (HF-формат и GGUF), Windows-бинарники и карточка: [huggingface.co/illeniumx/omnivoice-mita-lora](https://huggingface.co/illeniumx/omnivoice-mita-lora).
- Исходный код и скрипты: [github.com/lynvael/omnivoice-lora](https://github.com/lynvael/omnivoice-lora).

## Структура

```
mita\             пакет проекта:
  paths.py          единый источник путей репозитория и artifacts/
  data\             извлечение аудио, манифест, токенизация, STT-транскрипция
  train\            запуск тренировки, чекпоинты, LoRA soup, merge
  model\            компактизация модели, обрезка текстового словаря, rebuild_models, build_manifest
  runtime\          инференс: одна фраза, батч и OpenAI-совместимый сервер
  eval\             WER, сходство дикторов, расширенная оценка V2, оценка GGUF, eval_guard
  gguf\             конвертация в GGUF
  distil\           подготовка данных и скрипты дистилляции Piper (приостановлено)
  expressive\       скрипты клонирования с эмоциональными референсами
  audit\            локальный аудит корпуса V1.0: проверки, очередь прослушивания, stress/inference/derive
  build\            сборка и упаковка бинарников omnivoice.cpp
scripts\          bash-обёртки и setup.sh: _common.sh, setup.sh, rebuild_models.sh, train.sh,
                  run_eval.sh, generate.sh, audit.sh, publish_hf.sh, publish_data_hf.sh,
                  cmake_omivoice_lora.bash, cmake_omivoice_lora_cuda.bash
tests\            тесты
configs\          конфиги тренировки, данных и аудита
docs\             adr\ (решения), hf\ (карточка HF-репозитория), build\ (README бинарников), distil\, аудит и оценка
eval\             замороженные данные оценки: phrases.jsonl, sim_refs.json, frozen.json, baseline.json, report.md
requirements\     pins окружений (eval_v2.txt, ruaccent.txt)
artifacts\        игнорируемые локальные данные, модели, прогоны, кэш, scratch и логи
vendor\           vendor/OmniVoice, vendor/omnivoice.cpp, vendor/ruaccent
pyproject.toml, uv.lock, .python-version — корневой uv-проект: .venv и версия Python (3.12)
```

Артефакты вынесены в один игнорируемый корень `artifacts/` (решение [ADR-0003](docs/adr/0003-artifact-layout.md)); замороженный `eval/`, `vendor/`, `configs/`, `requirements/` и `.venv/` остаются в корне репозитория. Старые корневые `data/`, `runs/`, `models*`, `build/`, `tmp/`, `logs/` удалены.

```
artifacts/
  inputs/{raw,dataset,expressive,distil,eval}   исходные и замороженные входы (read-only)
  derived/{omni,omni_v2,piper}                  производные представления датасета
  runs/{train,data_quality,distil_piper,eval}   прогоны тренировки, аудита, дистилляции и оценки
  models/<build-id>/                            сборка в точном HF-формате:
    models/                                       полный merged fp32 HF-каталог
    models_compact_pruned/                        fp16 LLM, decode-only токенизатор, урезанный словарь
    models_gguf/                                  F16 / Q8_0 / Q4_K_M + F32-токенизатор
    build/                                        бинарники windows-x64/{vulkan,cuda} + README.md
    README.md                                     карточка HF (копия docs/hf/README.md)
    build.json                                    приватный манифест сборки (не публикуется)
  releases/{<release-id>.json,current.json}     записи релизов и указатель текущего релиза
  cache/eval_v2/                                изолированное GPU-окружение оценки и его модели
  scratch/                                      временные файлы и scratch-выходы
  logs/                                         логи сборки модели и тренировки
```

## Текущий релиз и хранение

- `artifacts/releases/current.json` указывает на `r16-2400` → build `20261226T000208Z-r16-s2400`; запись релиза — `artifacts/releases/r16-2400.json` (ручное продвижение, автоматического eval-гейта нет).
- Сборка `artifacts/models/20261226T000208Z-r16-s2400/` продвинута и неизменяема. Её `build.json`: `status: complete`, `provenance.status: partial`, `origin: legacy_migration`, исходный чекпоинт `mita_clean_run1/checkpoint-2400` недоступен (удалён), 56 публичных файлов / 7 420 737 952 B, записанные и проверенные хеши разделены, публичные данные не изменялись.
- Из чекпоинтов сохранён только `artifacts/runs/train/mita_v2_base_run1/checkpoint-2800`; остальные 18 чекпоинтов (включая `mita_clean_run1/checkpoint-2400`, источник текущего релиза) и `soup-121624` удалены. Сохранённый чекпоинт не является источником текущего релиза; текущий релиз нельзя пересобрать из исходного чекпоинта. Новые сборки делаются с новым `build-id`.
- Дистилляция Piper приостановлена до финального релиза GPU-модели; её данные и прогоны сохранены.

## Установка

Из корня проекта: `bash scripts/setup.sh`. Требования: Windows, `uv` в PATH (Python 3.12 uv скачает сам), ~8 GB диска под vendor-venv.

- `.venv` — окружение проекта: faster-whisper, num2words, huggingface-hub, CUDA-DLL для CTranslate2 и аудит, **без torch**. Зависимости объявлены в `pyproject.toml` и зафиксированы в `uv.lock`; `setup.sh` ставит и сверяет их командой `uv sync --locked`.
- `vendor\OmniVoice\.venv` — torch 2.8.0+cu128, transformers, peft, s3prl и omnivoice для тренировки, сборки модели, GGUF и runtime; ставится из собственного `vendor\OmniVoice\uv.lock`. Runtime и сборка моделей требуют этот интерпретатор.
- `artifacts\cache\eval_v2\.venv` — отдельное изолированное GPU-окружение оценки (Python 3.12, torch/torchaudio `2.8.0+cu128`); создаётся отдельно по `requirements/eval_v2.txt`, см. «GPU-окружение оценки». `setup.sh` его не создаёт.

Корень — uv-проект: `uv sync --locked` синхронизирует `.venv` с `uv.lock`, `uv run ...` запускает команды в этом окружении. Повторный запуск `scripts/setup.sh` — штатный способ починить устаревший venv после переноса или переименования папки: он пересобирает venv целиком.

**Важно:** никогда не устанавливайте `torch` в `.venv`; torch живёт только в `vendor\OmniVoice\.venv` и `artifacts\cache\eval_v2\.venv`.

## Обёртки

Рутинные команды запускаются bash-обёртками из `scripts/`. `scripts/_common.sh` выбирает нужный интерпретатор, переходит в корень репозитория (поэтому относительные пути аргументов считаются от корня) и запускает `python -m <модуль> "$@"` без изменения аргументов. Флаги, значения по умолчанию и проверки безопасности принадлежат Python-модулям.

| Обёртка | Окружение | Поведение |
|---|---|---|
| `bash scripts/rebuild_models.sh ...` | vendor | dry-run по умолчанию; `--yes` собирает `artifacts/models/<build-id>/` |
| `bash scripts/train.sh ...` | vendor | dry-run (preflight); `--yes` запускает тренировку detached в `artifacts/runs/train/<run-id>/` |
| `bash scripts/run_eval.sh ...` | vendor | выполняется сразу; WER считает project `.venv` |
| `bash scripts/generate.sh ...` | vendor | выполняется сразу; пишет WAV и `generation_meta.json` в `--out-dir` |
| `bash scripts/audit.sh ...` | project | пишущие подкоманды dry-run по умолчанию; `--yes` пишет в `artifacts/runs/data_quality/` |
| `bash scripts/publish_hf.sh ...` | `.venv` | dry-run по умолчанию; `--yes` публикует модель |
| `bash scripts/publish_data_hf.sh ...` | `.venv` | dry-run по умолчанию; `--yes` публикует приватный датасет |

Обёртки не подставляют и не переопределяют флаги; `-h` у обёртки или модуля показывает все опции.

## Тренировка и адаптер

Тренировка запускается из vendor-окружения через `scripts/train.sh` (dry-run по умолчанию, `--yes` запускает detached):

```bash
bash scripts/train.sh --clean
bash scripts/train.sh --clean --yes
```

Режимы: `--smoke` (`train_config_smoke.json`, `data_config.json`, 60 шагов), `--full` (`train_config_mita.json`, `data_config.json`, 1200 шагов), `--v3` (`train_config_mita_v3.json`, `data_config_v3.json`, 1200 шагов, legacy), `--clean` (`train_config_mita_clean.json`, `data_config_v3.json`, 4800 шагов, r16/alpha32) и `--clean-r32` (`train_config_mita_clean_r32.json`, `data_config_v3.json`, 2400 шагов, r32/alpha64); переопределения — `--resume CKPT`, `--force`, `--config PATH`, `--data-config PATH`. Все конфиги в `configs/` восстановлены, `data_config.json` и `data_config_v3.json` указывают на `artifacts/derived/omni/shards/{train,dev}/data.lst`, dry-run preflight проходит для всех режимов. `--v3` — устаревший режим: его `init_from_checkpoint` по-прежнему указывает на удалённый `models_warmstart`, поэтому проверка конфига проходит, но warm-start обучение после сокращения хранения недоступно.

`mita.train.merge_lora` и `mita.train.soup_lora` — низкоуровневые инструменты для отдельных операций с адаптерами; `merge_lora` по умолчанию dry-run (`--yes` выполняет), `soup_lora` пишет адаптер сразу. `soup_lora` оставлен для экспериментов с усреднением; финальная модель собрана слиянием `checkpoint-2400` напрямую, без soup.

## Сборка модели и релиза

Полный цикл новой сборки: пересборка → упаковка бинарников → `finalize` → `validate` → ручное продвижение → публикация. Продвинутые сборки (на которые ссылается любая запись релиза в `artifacts/releases/`) неизменяемы: пересборка, merge, compact, prune, конвертация, упаковка и публикация отказываются перезаписывать их, нужен новый `build-id`.

**1. Пересборка модели** из чекпоинта или soup (dry-run по умолчанию; `--yes` собирает `models/` → `models_compact_pruned/` → `models_gguf/`, промежуточный `models_compact/` удаляется):

```bash
bash scripts/rebuild_models.sh --checkpoint artifacts/runs/train/<run-id>/checkpoint-<step> --build-id <new-build-id> --yes
bash scripts/rebuild_models.sh --soup artifacts/runs/train/<run-id>/soups/<soup> --build-id <new-build-id> --yes
```

- По умолчанию `build-id` — `<UTC-метка>-<метка источника>`; можно задать `--build-id ID` или `--output-root DIR`. Существующие выходы заменяются только с `--force` (с бэкапом и откатом при ошибке); незавершённые или неуправляемые верхнеуровневые файлы (включая устаревший `build/`) отклоняются.
- `rebuild_models` копирует карточку `docs/hf/README.md` → `<build-dir>/README.md`, пишет приватный `build.json` со статусом `incomplete`, логи и отчёт — в `artifacts/logs/model_builds/`. База ищется локально/в HF-кэше без сети.
- Текущий релиз из исходного чекпоинта не пересобирается (чекпоинт удалён). Сохранённый `checkpoint-2800` — другой источник, для него нужен новый `build-id`.

**2. Упаковка бинарников** выполняется отдельно; Vulkan — backend по умолчанию, CUDA — `--cuda`. Каталог назначения `--package` обязателен и задаётся явным листом; неявного дефолта нет, продвинутые и защищённые цели отклоняются:

```bash
.venv\Scripts\python.exe -m mita.build.build_omnivoice_cpp --cuda --package artifacts/models/<new-build-id>/build/<platform>-<arch>/cuda
```

Упаковка пишет бинарники, `VERSION.txt` и `SHA256SUMS.txt`. **`build/README.md` упаковкой не создаётся**: его канонический отслеживаемый источник — [docs/build/README.md](docs/build/README.md) (побайтовая копия `build/README.md` текущей продвинутой сборки, sha256 `c735a737a053933293eefd2422cc21e7db042c706d49061ae87244e6b2452db9`). Для новой сборки скопируйте `docs/build/README.md` → `artifacts/models/<build-id>/build/README.md` перед `finalize` и публикацией (ручной шаг; `finalize` и публикация требуют непустой файл). Карточка модели `<build-dir>/README.md` — отслеживаемый `docs/hf/README.md`; `rebuild_models` копирует её автоматически.

**3. Финализация манифеста** (dry-run по умолчанию; `--yes` пишет `build.json`):

```bash
.venv\Scripts\python.exe -m mita.model.build_manifest finalize --build-dir artifacts/models/<build-id>
.venv\Scripts\python.exe -m mita.model.build_manifest finalize --build-dir artifacts/models/<build-id> --yes
```

`finalize` требует существующий `incomplete`-манифест, проверяет записанные хеши payload этапа rebuild, проверяет полную раскладку (включая `build/README.md` и `VERSION.txt`/`SHA256SUMS.txt` пакетов), разрешает добавления только под `build/` и атомарно записывает `status: complete`. Продвинутые и уже `complete` сборки не переписываются. `--legacy` — одноразовый путь для мигрированной сборки без `build.json` (по `*_meta.json`), только когда манифеста ещё нет.

**4. Проверка** (полные хеши по умолчанию; `--quick` не хеширует содержимое; код возврата 0/1, ошибки — строками `FAIL:`):

```bash
.venv\Scripts\python.exe -m mita.model.build_manifest validate --build-dir artifacts/models/<build-id>
```

**5. Ручное продвижение релиза.** Автоматического eval-гейта нет: выберите сборку, создайте `artifacts/releases/<release-id>.json` и обновите `artifacts/releases/current.json`. `mita.paths.current_*` читает указатель лениво.

```json
{
  "schema_version": 1,
  "release_id": "r16-2400",
  "build_id": "20261226T000208Z-r16-s2400",
  "created": "2026-12-28T13:25:49+00:00",
  "promotion": "manual",
  "evidence": [],
  "note": "краткое примечание"
}
```

```json
{
  "schema_version": 1,
  "release_id": "r16-2400",
  "build_id": "20261226T000208Z-r16-s2400"
}
```

Сборка, названная в любой записи релиза, становится продвинутой и неизменяемой.

**6. Публикация модели:**

```bash
bash scripts/publish_hf.sh
bash scripts/publish_hf.sh --build <build-id>
bash scripts/publish_hf.sh --release <release-id> --yes
```

По умолчанию сборка берётся из `artifacts/releases/current.json`; `--build` и `--release` взаимоисключающи, пустые и повторные селекторы отклоняются. Перед dry-run и загрузкой скрипт запускает полную проверку `build_manifest validate`; структурная проверка проходит и при провенансе `partial`/`unknown`, eval-гейта нет. Загружаются только 5 разрешённых элементов из `artifacts/models/<build-id>/`: `models/`, `models_compact_pruned/`, `models_gguf/`, `build/`, `README.md`. Приватный `build.json` никогда не загружается. Без `--yes` — dry-run; с `--yes` проверяется авторизация (`hf auth whoami`, токен в кэше `huggingface_hub` или `HF_TOKEN`) и загрузка идёт по порядку с остановкой на первой ошибке. `REPO_ID` по умолчанию — `$HF_REPO_ID` или `illeniumx/omnivoice-mita-lora`.

**7. Публикация данных:**

```bash
bash scripts/publish_data_hf.sh
bash scripts/publish_data_hf.sh --yes
```

Скрипт выкладывает только в **приватный** dataset-репозиторий (по умолчанию `illeniumx/mita`; модель `illeniumx/omnivoice-mita-lora` отклоняется) и только 8 поддеревьев:

```
artifacts/inputs/raw, dataset, expressive, distil, eval -> data/{raw,dataset,expressive,distil,eval}
artifacts/derived/omni, omni_v2, piper                -> data/{omni,omni_v2,piper}
```

`runs/`, `models/`, `cache/`, `scratch/`, `logs/`, `releases/` и код никогда не загружаются. Скрипт отказывается работать при наличии `.env`/`.env.*` под загружаемыми каталогами и дополнительно передаёт `--exclude '.env' --exclude '**/.env'`; с `--yes` проверяет авторизацию и что целевой dataset-репозиторий существует и приватный. Загрузка идёт по одному поддереву за раз и идемпотентна.

Манифесты внутри загруженных каталогов содержат локальные пути `artifacts/...`, а удалённая раскладка остаётся под `data/...`. Восстановление — это перенос `data/raw` → `artifacts/inputs/raw`, `data/dataset` → `artifacts/inputs/dataset`, `data/expressive` → `artifacts/inputs/expressive`, `data/distil` → `artifacts/inputs/distil`, `data/eval` → `artifacts/inputs/eval`, `data/omni` → `artifacts/derived/omni`, `data/omni_v2` → `artifacts/derived/omni_v2`, `data/piper` → `artifacts/derived/piper`; это не готовый к запуску checkout «как есть», а набор данных для восстановления раскладки.

## Инференс и оценка

Каталоги моделей текущего релиза: `artifacts/models/20261226T000208Z-r16-s2400/models/` (полный merged fp32 HF-каталог с полным аудио-токенизатором: клонирование голоса из wav работает), `models_compact_pruned/` (только инференс: fp16 LLM, decode-only аудио-токенизатор, урезанный текстовый словарь) и `models_gguf/`. `mita.paths` и часть инструментов разрешают текущую сборку через `artifacts/releases/current.json`.

```bash
bash scripts/generate.sh --phrases eval/phrases.jsonl --out-dir artifacts/scratch/gen --instruct mita \
  --model artifacts/models/20261226T000208Z-r16-s2400/models_compact_pruned --num-step 64
bash scripts/run_eval.sh --variant fp16_r16_2400 --instruct mita \
  --model artifacts/models/20261226T000208Z-r16-s2400/models_compact_pruned --num-step 64
```

`instruct="mita"` — текстовый префикс `<|instruct_start|>mita<|instruct_end|>`, а не веса: в слитую модель тег не попадает. Апстримный OmniVoice сверяет тег с белым списком `_INSTRUCT_ALL_VALID` и отвергает его, поэтому рантайм патчит список в памяти: `vd._INSTRUCT_ALL_VALID |= {"mita"}` (строго `|=`). Штатный `omnivoice-infer --instruct mita` использовать нельзя.

WER внутри `run_eval` считает faster-whisper из `.venv` (подпроцесс project-venv), не из vendor-venv. `run_eval` по умолчанию пишет аудио в `artifacts/runs/eval/audio/<variant>` и результаты в `artifacts/runs/eval/results/`; `eval_gguf` использует те же каталоги по умолчанию. Замороженные данные оценки лежат в `eval/`: 20 фраз, референсы SIM, baseline и отчёт `eval/report.md`.

**GPU-окружение оценки.** Расширенная оценка V2 (`measure` / `compare`: CER, флаги WER, F0, speaker drift, NISQA, dev-профили; без UTMOS) работает в отдельном окружении `artifacts/cache/eval_v2/.venv`:

```bash
uv venv --python 3.12 artifacts/cache/eval_v2/.venv
uv pip install --no-config --python artifacts/cache/eval_v2/.venv/Scripts/python.exe \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
  -r requirements/eval_v2.txt
```

Пины хранятся в отслеживаемом `requirements/eval_v2.txt`; в `artifacts/cache/eval_v2/` лежат `requirements.txt`, `requirements.lock`, `PROVENANCE.md`, `SHA256SUMS`; модели — в `artifacts/cache/eval_v2/models/{nisqa,tts_eval_models}`. Реальный GPU-прогон выполнен: `measure --write` по `lora-1200`/`lora-2400` → `artifacts/runs/eval/gpu_1200_step64/`, `gpu_2400_step64/`, `compare --write` → `artifacts/runs/eval/gpu_1200_vs_2400/` (`strict: true`, 20 парных фраз, seed 1234); исторические result JSON не проходят `--refs eval/sim_refs.json` из-за дрейфа хеша после `dd68c3f`, поэтому прогон сделан без `--refs`. Result JSON `run_eval`/`eval_gguf` несут необязательный `evaluation_identity`, `measure` переносит его в `run.json`, `compare` пишет `identity_linkage`. Описание, форматы блоков, ограничения и команды — в [docs/eval-extended.md](docs/eval-extended.md).

**GPU-политика оценки.** Тихий CPU/int8-fallback запрещён. `mita/eval/wer.py` и `mita/data/transcribe_stt.py` по умолчанию требуют CUDA и падают с явной ошибкой при сбое инициализации/первой операции CUDA (`transcribe_stt --device cpu` — явный opt-in). Расширенные speaker/NISQA-бэкенды безопасно загружаются на CPU, затем работают на CUDA; при недоступной CUDA они отчитываются как `unavailable:<component>:cuda_unavailable`, а в метаданных записываются `device: cuda` и `cpu_fallback: false`. `eval_gguf.py` по умолчанию берёт CUDA-бинарник из текущей сборки (указатель релиза) и `--device CUDA0`; отсутствие дефолтного бинарника — явная ошибка (переопределение только через `--tts-bin` и `--device`). Выходы `measure`/`compare` пишутся в `artifacts/runs/eval/<name>`.

**Замороженный `eval/` только для чтения.** Отслеживаемый `eval/` не должен изменяться: производный `baseline.json` пишется в `<results_dir>/baseline.json` (по умолчанию `artifacts/runs/eval/results/baseline.json`), а не в `eval/baseline.json`; `speaker_sim --make-refs` требует `--make-refs-out` вне `eval/` и не перезаписывает `eval/sim_refs.json` даже с `--force`. Исторический `eval/sim_refs.json` хранит старые пути `data/raw/finetune/audio/...`; код разрешает их при чтении в `artifacts/inputs/raw/...`, но хеширует исходную строку пути, поэтому исторический `refs_sha256` сохраняется. Писатели оценки (`mita/eval/eval_guard.py` и `mita/paths.py`) проверяют имена вариантов как безопасные компоненты пути и отказываются писать в замороженный `eval/`, `artifacts/inputs`, `artifacts/derived`, `artifacts/releases`, корень `artifacts/models` и продвинутые сборки, кодовые/отслеживаемые каталоги и файлы с именами секретов (`.env*`, ключи, credentials).

**GGUF и бинарники.** GGUF-файлы лежат в `artifacts/models/<build-id>/models_gguf/`, бинарники — в `artifacts/models/<build-id>/build/windows-x64/{vulkan,cuda}/`; в публичном HF-репозитории раскладка остаётся `models/`, `models_compact_pruned/`, `models_gguf/`, `build/`, `README.md`. Подробности запуска и сборки бинарников — в [build/README.md](https://huggingface.co/illeniumx/omnivoice-mita-lora/blob/main/build/README.md) (в локальной сборке — `<build-dir>/build/README.md`). `rebuild_models` сам находит `gguf` в uv-кэше и вызывает конвертацию без отдельного окружения. Автономный `convert_mita_gguf` требует интерпретатор с `gguf` и `numpy` (в vendor-venv нет `gguf`):

```bash
uv venv artifacts/scratch/gguf_tool_venv
uv pip install --python artifacts/scratch/gguf_tool_venv/Scripts/python.exe gguf numpy
artifacts/scratch/gguf_tool_venv/Scripts/python.exe -m mita.gguf.convert_mita_gguf \
  --model-dir artifacts/models/<build-id>/models_compact_pruned \
  --out-dir artifacts/models/<build-id>/models_gguf --force
```

По умолчанию `convert_mita_gguf` кладёт F16, Q8_0 (рекомендован), Q4_K_M (меньше, но требует прослушивания перед внедрением) и обязательный F32-токенизатор. Бинарники — два пакета: `windows-x64/vulkan/` (по умолчанию) и `windows-x64/cuda/` (~581 MB; нужны драйвер NVIDIA и VC++ Redistributable x64). Решения по сжатию модели: [docs/adr/](docs/adr/).

**GGUF-сервер (HTTP, OpenAI-совместимый `/v1/audio/speech`)**, из корня проекта:

```cmd
artifacts\models\20261226T000208Z-r16-s2400\build\windows-x64\vulkan\tts-server.exe --model artifacts\models\20261226T000208Z-r16-s2400\models_gguf\omnivoice-mita-base-Q8_0.gguf --codec artifacts\models\20261226T000208Z-r16-s2400\models_gguf\omnivoice-mita-tokenizer-F32.gguf --host 127.0.0.1 --port 8080
```

Второй бэкенд — CUDA: тот же запуск из `...\build\windows-x64\cuda\tts-server.exe`, но нужны драйвер NVIDIA и Visual C++ Redistributable x64 (подробности — в `build/README.md`). Внутри опубликованного HF-репозитория те же команды используют пути `build\windows-x64\...` и `models_gguf\...`.

```cmd
curl -X POST http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" -d '{"input":"Привет. Я Мита.","language":"ru","instructions":"mita","seed":1234,"response_format":"wav"}' -o out.wav
```

```cmd
curl -X POST http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" -d '{"input":"Привет. Я Мита.","language":"ru","instructions":"mita","speed":1.25,"seed":1234,"response_format":"wav"}' -o out-fast.wav
```

Поля запроса: `input` (можно встраивать инлайн-теги звуков, см. ниже), `language`, `instructions` (`mita`), `voice`, `seed`, `response_format` (`wav`/`pcm`). Необязательные поля синтеза: `speed` (0.25–4.0; >1 быстрее), `duration` (сек, ≤300; точный однократный вывод, перебивает `speed`), `num_step`/`steps` и сэмплер (`guidance_scale`, `t_shift`, температуры), `denoise`/`preprocess_prompt`, чанкинг (`chunk_duration`, `chunk_threshold`); неизвестные поля игнорируются. Полная таблица с дефолтами и валидацией — в [build/README.md](https://huggingface.co/illeniumx/omnivoice-mita-lora/blob/main/build/README.md). В cmd оборачивайте JSON в двойные кавычки и экранируйте внутренние через `\"`, или запускайте в Git Bash. `--device CPU` при отсутствии GPU; по умолчанию выбирается лучший бэкенд (`Vulkan0` в vulkan-пакете, `CUDA0` в cuda-пакете). Модель — Q8_0 (рекомендован), F32-токенизатор обязателен.

**Инлайн-теги звуков.** У модели нет управления эмоциями, но есть 13 тегов невербальных звуков. Пишите их прямо в текст, в квадратные скобки: точное написание, строчные буквы. Каждый тег токенизируется отдельно от окружающего текста и работает на любом языке. Не передавайте теги через `instructions`/`instruct`.

| Тег                                                                   | Звук                                             |
| --------------------------------------------------------------------- | ------------------------------------------------ |
| `[laughter]`                                                          | смех                                             |
| `[sigh]`                                                              | вздох                                            |
| `[confirmation-en]`                                                   | подтверждающее «угу» (англ.)                     |
| `[question-en]`                                                       | вопросительный возглас (англ.)                   |
| `[question-ah]` / `[question-oh]` / `[question-ei]` / `[question-yi]` | вопросительные возгласы: «а?», «о?», «эй?», «и?» |
| `[surprise-ah]` / `[surprise-oh]` / `[surprise-wa]` / `[surprise-yo]` | удивлённые возгласы                              |
| `[dissatisfaction-hnn]`                                               | недовольное «х-м-м»                              |

Ставьте тег в начало фразы или в точку, где нужен звук. Python (`model.generate`, поле `text` строк `phrases.jsonl` для `mita.runtime.generate`):

```python
model.generate(text=["[laughter] Привет! Как твои дела?"], language="ru", instruct="mita")
```

GGUF-сервер, поле `input`:

```cmd
curl -X POST http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" -d '{"input":"[laughter] Привет. Я Мита.","language":"ru","instructions":"mita","seed":1234,"response_format":"wav"}' -o out.wav
```

Smoke-тест `[laughter] Привет! Как твои дела?` при `instruct="mita"` проходит через Python-рантайм и меняет вывод при том же seed.

- Тег добавляет вокальный звук, но не меняет тон и эмоцию всей фразы.
- Тегов `[happy]`/`[angry]` нет: модель прочитает их как обычный текст.
- Теги обучались на китайских и английских данных, не на русском корпусе Миты: слушайте результат.

Python-рантайм с текущей полной моделью: `vendor\OmniVoice\.venv\Scripts\python.exe -m mita.runtime.run_mita_bf16` (bf16, текущая сборка из `artifacts/releases/current.json`; `--model` переопределяет каталог). Устаревший `mita.runtime.run_mita` сломан (указывает на удалённый `models_compact`) и не используется.

## Аудит корпуса

Локальный инструмент аудита корпуса V1.0 — `mita.audit` в основном `.venv` (Python 3.12, без torch), запускается обёрткой `bash scripts/audit.sh ...`: проверки качества, очередь ручного прослушивания с веб-интерфейсом, стресс-тесты ударений, baseline инференса и `derive`. Работает локально и офлайн; канонический датасет `artifacts/inputs/dataset/` только читается, прогоны пишутся в `artifacts/runs/data_quality/<run_id>/` и не перезаписываются.

```bash
bash scripts/audit.sh doctor
bash scripts/audit.sh scan --profile core
```

Команды, артефакты, ограничения и проверки, отложенные до V1.1, — в [docs/audit.md](docs/audit.md).
