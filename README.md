# OmniVoice LoRA: голос Миты

LoRA-дообучение [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) 0.2.1 (LoRA r=16, alpha=32 на `Qwen/Qwen3-0.6B`) под Миту из MiSide (русская озвучка DreamCast). Финальная модель собрана из LoRA-чекпоинта `checkpoint-2400` (runs\mita_clean_run1) поверх чистой базы.

- Готовые модели (HF-формат и GGUF), Windows-бинарники и карточка: [huggingface.co/illeniumx/omnivoice-mita-lora](https://huggingface.co/illeniumx/omnivoice-mita-lora).
- Исходный код и скрипты: [github.com/lynvael/omnivoice-lora](https://github.com/lynvael/omnivoice-lora).

## Структура

```
mita\             пакет проекта:
  data\             извлечение аудио, манифест, токенизация, STT-транскрипция
  train\            запуск тренировки, чекпоинты, LoRA soup, merge
  model\            компактизация модели, обрезка текстового словаря
  runtime\          инференс: одна фраза и батч
  eval\             WER, сходство дикторов, оценка GGUF
  gguf\             конвертация в GGUF
  audit\            локальный аудит корпуса V1.0: проверки, очередь прослушивания, stress/inference
  build\            сборка бинарников omnivoice.cpp
scripts\          bash-скрипты: setup.sh, cmake_omivoice_lora.bash, cmake_omivoice_lora_cuda.bash, publish_hf.sh
tests\            тесты
configs\          конфиги тренировки и данных
docs\             adr\ (решения), hf\ (карточка HF-репозитория)
eval\             замороженные данные оценки: фразы, референсы SIM, отчёт
build\            README.md + windows-x64\ подпапки vulkan\ и cuda\ (готовые бинарники; локально + HF)
pyproject.toml, uv.lock, .python-version — корневой uv-проект: зависимости .venv и версия Python (3.12)
```

Артефакты (`data\`, `runs\`, `logs\`, `models\`, `models_compact_pruned\`, `models_gguf\`, `tmp\`, `vendor\`, `.venv\`) лежат рядом с кодом и не коммитятся.

Цепочка артефактов: `runs\mita_clean_run1\checkpoint-2400` → `models\` (полный merged fp32 HF-каталог) → `models_compact_pruned\` (fp16 LLM, decode-only токенизатор, урезанный текстовый словарь) → `models_gguf\` (F16 / Q8_0 / Q4_K_M + F32-токенизатор). Промежуточный `models_compact\` удаляется при сборке.

## Установка

Из корня проекта: `bash scripts/setup.sh`. Требования: Windows, `uv` в PATH (Python 3.12 uv скачает сам), ~8 GB диска под vendor-venv.

- `.venv` — faster-whisper и CUDA-DLL для WER, без torch. Зависимости объявлены в `pyproject.toml` и зафиксированы в `uv.lock`; `setup.sh` ставит и сверяет их командой `uv sync --locked`.
- `vendor\OmniVoice\.venv` — torch и omnivoice для тренировки и инференса; ставится из собственного `vendor\OmniVoice\uv.lock`.

Корень — uv-проект: `uv sync --locked` синхронизирует `.venv` с `uv.lock`, `uv run ...` запускает команды в этом окружении.

Повторный запуск скрипта — штатный способ починить устаревший venv после переноса или переименования папки: он пересобирает venv целиком.

## Пайплайн

Команды выполняются из корня проекта интерпретатором vendor-venv:

```cmd
set PY=vendor\OmniVoice\.venv\Scripts\python.exe
```

**Тренировка и адаптер.** `launch_train` и `merge_lora` по умолчанию dry-run, `--yes` выполняет; `soup_lora` пишет адаптер сразу. Режимы `launch_train`: `--smoke`, `--full`, `--v3`, `--clean`, `--clean-r32`. Финальный чекпоинт получен в чистом прогоне `--clean` (чистая база, LoRA r=16/alpha=32, `runs\mita_clean_run1\checkpoint-2400`); режим `--clean-r32` тоже доступен в `launch_train`.

```cmd
%PY% -m mita.train.launch_train --smoke
%PY% -m mita.train.launch_train --smoke --yes
%PY% -m mita.train.launch_train --full --yes
%PY% -m mita.train.launch_train --v3
%PY% -m mita.train.launch_train --v3 --yes
%PY% -m mita.train.launch_train --clean-r32
%PY% -m mita.train.launch_train --clean-r32 --yes
%PY% -m mita.train.soup_lora --name soup-1200-2400 --steps 1200 2400 --run-dir runs\mita_clean_run1
%PY% -m mita.train.merge_lora --checkpoint runs\mita_clean_run1\checkpoint-2400 --out-dir models --yes --force
%PY% -m mita.model.build_compact_model --src models --dst models_compact --force
%PY% -m mita.model.prune_text_vocab --src models_compact --dst models_compact_pruned --force
```

Финальная модель собрана слиянием `checkpoint-2400` напрямую, без soup; `soup_lora` оставлен для экспериментов с усреднением чекпоинтов. `build_compact_model` и `prune_text_vocab` — низкоуровневые шаги: `models_compact` здесь промежуточный каталог, `rebuild_models` его удаляет.

**Пересборка всех артефактов** из checkpoint или soup одной командой (dry-run по умолчанию; `--yes` собирает `models` → `models_compact_pruned` → `models_gguf`, промежуточный `models_compact` удаляется; существующие артефакты заменяются только с `--force`, старые бэкапятся и восстанавливаются при ошибке):

```cmd
%PY% -m mita.model.rebuild_models --checkpoint runs\mita_clean_run1\checkpoint-2400 --force
%PY% -m mita.model.rebuild_models --checkpoint runs\mita_clean_run1\checkpoint-2400 --force --yes
%PY% -m mita.model.rebuild_models --soup runs\mita_clean_run1\soups\soup-1200-2400 --force --yes
```

Финальные артефакты на 2026-12-26 пересобраны из `runs\mita_clean_run1\checkpoint-2400` командой `--checkpoint ... --force --yes`.

**Инференс и оценка.** `models_compact_pruned\` — только инференс: fp16 LLM, decode-only аудио-токенизатор, урезанный текстовый словарь. `models\` — полный merged fp32 HF-каталог с полным аудио-токенизатором: клонирование голоса из wav работает.

```cmd
%PY% -m mita.runtime.generate --phrases eval\phrases.jsonl --out-dir tmp\gen --instruct mita --model models_compact_pruned --num-step 64
%PY% -m mita.eval.run_eval --variant fp16_r16_2400 --instruct mita --model models_compact_pruned --num-step 64
```

`instruct="mita"` — текстовый префикс `<|instruct_start|>mita<|instruct_end|>`, а не веса: в слитую модель тег не попадает. Апстримный OmniVoice сверяет тег с белым списком `_INSTRUCT_ALL_VALID` и отвергает его, поэтому рантайм патчит список в памяти: `vd._INSTRUCT_ALL_VALID |= {"mita"}` (строго `|=`). Штатный `omnivoice-infer --instruct mita` использовать нельзя.

WER внутри `run_eval` считает faster-whisper из `.venv` (подпроцесс project-venv), не из vendor-venv. Данные оценки заморожены в `eval\`: 20 фраз, референсы SIM, baseline и отчёт `eval\report.md`.

Расширенная оценка V2 (`measure` / `compare`: CER, флаги WER, F0, speaker drift, NISQA, dev-профили; без UTMOS) — в [docs/eval-extended.md](docs/eval-extended.md).

**GGUF и бинарники** (Vulkan по умолчанию; CUDA — `--cuda` у хелпера) подробнее в [build/README.md](https://huggingface.co/illeniumx/omnivoice-mita-lora/blob/main/build/README.md): папка `build\` в GitHub-репозитории не входит, бинарники и README публикуются на HF.

```cmd
%PY% -m mita.build.build_omnivoice_cpp --package
%PY% -m mita.build.build_omnivoice_cpp --cuda --package
bash scripts/cmake_omivoice_lora.bash
bash scripts/cmake_omivoice_lora_cuda.bash
```

`convert_mita_gguf` требует интерпретатор с `gguf` и `numpy` (в vendor-venv нет `gguf`). Автономный запуск — в отдельном tool-окружении:

```cmd
uv venv tmp/gguf_tool_venv
uv pip install --python tmp/gguf_tool_venv/Scripts/python.exe gguf numpy
tmp/gguf_tool_venv/Scripts/python.exe mita/gguf/convert_mita_gguf.py --model-dir models_compact_pruned --out-dir models_gguf --force
```

`rebuild_models` сам находит `gguf` в uv-кэше и вызывает конвертацию без этого окружения. По умолчанию `convert_mita_gguf` берёт `--model-dir models_compact_pruned` и `--out-dir models_gguf` и кладёт туда F16, Q8_0 (рекомендован), Q4_K_M (меньше, но требует прослушивания перед внедрением) и обязательный F32-токенизатор. Бинарники — два пакета: `build\windows-x64\vulkan\` (по умолчанию) и `build\windows-x64\cuda\` (~581 MB; нужны драйвер NVIDIA и VC++ Redistributable x64). Решения по сжатию модели: [docs/adr/](docs/adr/).

**GGUF-сервер (HTTP, OpenAI-совместимый `/v1/audio/speech`)**, из корня проекта:

```cmd
build\windows-x64\vulkan\tts-server.exe --model models_gguf\omnivoice-mita-base-Q8_0.gguf --codec models_gguf\omnivoice-mita-tokenizer-F32.gguf --host 127.0.0.1 --port 8080
```

Второй бэкенд — CUDA: тот же запуск из `build\windows-x64\cuda\tts-server.exe`, но нужны драйвер NVIDIA и Visual C++ Redistributable x64 (подробности — в build/README.md на HF).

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

`bash scripts/publish_hf.sh` выкладывает артефакты на HF: по умолчанию dry-run, `--yes` выполняет публикацию.

## Аудит корпуса

Локальный инструмент аудита корпуса V1.0 — `python -m mita.audit` в основном `.venv` (Python 3.12, без torch): проверки качества, очередь ручного прослушивания с веб-интерфейсом, стресс-тесты ударений и baseline инференса. Работает локально и офлайн, `data\dataset\` только читает, прогоны пишет в `runs\data_quality\<run_id>\` и не перезаписывает их.

```cmd
.venv\Scripts\python.exe -m mita.audit doctor
.venv\Scripts\python.exe -m mita.audit scan --profile core
```

Команды, артефакты, ограничения и проверки, отложенные до V1.1, — в [docs/audit.md](docs/audit.md).
