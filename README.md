# OmniVoice LoRA: голос Миты

LoRA-дообучение [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) 0.2.1 (LoRA r=16 на `Qwen/Qwen3-0.6B`) под Миту из MiSide (русская озвучка DreamCast). Датасет (612 клипов: 582 train + 30 dev) и soup-адаптер уже собраны.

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
  build\            сборка бинарников omnivoice.cpp
scripts\          bash-скрипты: setup.sh, cmake_omivoice_lora.bash, cmake_omivoice_lora_cuda.bash, publish_hf.sh
tests\            тесты
configs\          конфиги тренировки и данных
docs\             adr\ (решения), hf\ (карточка HF-репозитория)
eval\             замороженные данные оценки: фразы, референсы SIM, отчёт
build\            README.md + windows-x64\ подпапки vulkan\ и cuda\ (готовые бинарники; локально + HF)
pyproject.toml, uv.lock, .python-version — корневой uv-проект: зависимости .venv и версия Python (3.12)
```

Артефакты (`data\`, `runs\`, `logs\`, `models\`, `models_compact\`, `models_compact_pruned\`, `models_gguf\`, `tmp\`, `vendor\`, `.venv\`) лежат рядом с кодом и не коммитятся.

Цепочка артефактов: `runs\mita_v1\checkpoint-*` → `runs\mita_v1\soup-345` (уже лежит) → `models\` → `models_compact\`.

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

**Данные.** Канонический датасет уже собран в `data\dataset\`: `manifest.jsonl` (1597 клипов: 1437 train / 160 dev, split по фразам, eval-фразы исключены; поля `clip_id`, `phrase_id`, `take`, `split`, `pool`, `source`, `text`, `audio` → `audio\<clip_id>.wav`, `duration_s`, `sample_rate`, `wav_sha256`), `audio\` (WAV 22050 Гц mono PCM_16), `phrases.jsonl`, `split.json`, `report.json`. Вьюхи для моделей строятся из него (только stdlib: годится project `.venv` или `uv run`); по умолчанию dry-run, `--yes` пишет 5 файлов вьюх и проверяет схему/id/sha аудио/WAV-заголовки/split/утечку eval-фраз:

```cmd
.venv\Scripts\python.exe -m mita.data.build_views
.venv\Scripts\python.exe -m mita.data.build_views --yes
```

- `data\omni\` — OmniVoice-вьюха: `manifest_{train,dev}.jsonl` (абсолютные `audio_path` на `data\dataset\audio\`); сюда же `tokenize_shards` пишет шарды в `shards\`.
- `data\piper\` — Piper-вьюха: `metadata_train.csv` / `metadata_val.csv` (`filename|text`) и `report.json`; аудио не копируется, Piper читает `data\dataset\audio`.

Токенизация шардов идёт из vendor-venv, `--dataset-dir` по умолчанию `data\omni`; если sha канонического манифеста расходится с `data\omni\report.json`, выводится `STALE SHARDS` с командой пересборки:

```cmd
%PY% -m mita.data.tokenize_shards --calibrate
%PY% -m mita.data.tokenize_shards --split all
%PY% -m mita.data.tokenize_shards --split all --force
```

Тренер Piper (`mita.distil.train_piper`) по умолчанию берёт `--dataset-dir data\piper` и `--audio-dir data\dataset\audio`. `mita.data.extract_audio` и `mita.data.build_finetune_manifest` относятся к старой раскладке (`data\raw\finetune`, `data\raw\audio\ru`, `data\raw\manifest*.jsonl`, `data\raw\transcripts`); старый `data\distil\piper` удалён; сырьё (игровые исходники, финтюн-манифесты, транскрипты, отчёты извлечения) лежит в `data\raw\` (`data\raw\finetune` — 612 клипов и `manifest_{train,dev}.jsonl`, `data\raw\audio\ru`, `data\raw\transcripts`, `data\raw\manifest*.jsonl`, `data\raw\extract_report.*`) и текущим пайплайном не читается, но оставлено для происхождения и старых инструментов; замороженный `eval\sim_refs.json` теперь ссылается на `data\raw\finetune\audio` (2026-12-26: обновлены только пути), исторические sha-хэши в `eval\report.md` относятся к референсам до переноса; извлечение из игры и пересборка канонического датасета — отдельная ручная операция.

**Тренировка и адаптер.** `launch_train` и `merge_lora` по умолчанию dry-run, `--yes` выполняет.

```cmd
%PY% -m mita.train.launch_train --smoke
%PY% -m mita.train.launch_train --smoke --yes
%PY% -m mita.train.launch_train --full --yes
%PY% -m mita.train.launch_train --v3
%PY% -m mita.train.launch_train --v3 --yes
%PY% -m mita.train.soup_lora --name soup-345 --steps 300 400 500
%PY% -m mita.train.merge_lora --checkpoint runs\mita_v1\soup-345 --out-dir models --yes
%PY% -m mita.model.build_compact_model --src models --dst models_compact
%PY% -m mita.model.prune_text_vocab --src models_compact --dst models_compact_pruned
```

**Пересборка всех артефактов** из checkpoint или soup одной командой (dry-run по умолчанию; `--yes` собирает `models` → `models_compact_pruned` → `models_gguf`, промежуточный `models_compact` удаляется; существующие артефакты заменяются только с `--force`, старые бэкапятся и восстанавливаются при ошибке):

```cmd
%PY% -m mita.model.rebuild_models --checkpoint runs\mita_clean_run1\checkpoint-2400 --force
%PY% -m mita.model.rebuild_models --checkpoint runs\mita_clean_run1\checkpoint-2400 --force --yes
%PY% -m mita.model.rebuild_models --soup runs\mita_v1\soup-345 --force --yes
```

**Инференс и оценка.**

```cmd
%PY% -m mita.runtime.run_mita
%PY% -m mita.runtime.generate --phrases eval\phrases.jsonl --out-dir tmp\gen --instruct mita --model models_compact --num-step 32
%PY% -m mita.eval.run_eval --variant merged --instruct mita --model models_compact --num-step 32
```

WER внутри `run_eval` считает faster-whisper из `.venv` (подпроцесс project-venv), не из vendor-venv.

**GGUF и бинарники** (Vulkan по умолчанию; CUDA — `--cuda` у хелпера) подробнее в [build/README.md](https://huggingface.co/illeniumx/omnivoice-mita-lora/blob/main/build/README.md): папка `build\` в GitHub-репозитории не входит, бинарники и README публикуются на HF.

```cmd
%PY% -m mita.gguf.convert_mita_gguf
%PY% -m mita.build.build_omnivoice_cpp --package
%PY% -m mita.build.build_omnivoice_cpp --cuda --package
bash scripts/cmake_omivoice_lora.bash
bash scripts/cmake_omivoice_lora_cuda.bash
```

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

Smoke-тест `[laughter] Привет! Как твои дела?` при `instruct="mita"` проходит через Python-рантайм и меняет вывод: 2.40 с против 2.12 с без тега, тот же seed.

- Тег добавляет вокальный звук, но не меняет тон и эмоцию всей фразы.
- Тегов `[happy]`/`[angry]` нет: модель прочитает их как обычный текст.
- Теги обучались на китайских и английских данных, не на русском корпусе Миты: слушайте результат.

`bash scripts/publish_hf.sh` выкладывает артефакты на HF: по умолчанию dry-run, `--yes` выполняет публикацию.

## Ключевые факты

- `instruct="mita"` — текстовый префикс `<|instruct_start|>mita<|instruct_end|>`, а не веса: в слитую модель тег не попадает. Апстримный OmniVoice сверяет тег с белым списком `_INSTRUCT_ALL_VALID` и отвергает его, поэтому рантайм патчит список в памяти: `vd._INSTRUCT_ALL_VALID |= {"mita"}`. Штатный `omnivoice-infer --instruct mita` использовать нельзя.
- `models_compact\` (fp16, ~1.33 GB) — только для инференса; `models_compact_pruned\` — то же с урезанным текстовым словарём.
- GGUF: Q8_0 рекомендован; Q4_K_M меньше, послушайте перед внедрением.
- Бинарники: два пакета — `build\windows-x64\vulkan\` (Vulkan, по умолчанию) и `build\windows-x64\cuda\` (CUDA, ~581 MB; нужны драйвер NVIDIA и VC++ Redistributable x64).
- Данные оценки заморожены в `eval\`: 20 фраз, референсы SIM, baseline, отчёт.
- Решения по сжатию модели: [docs/adr/](docs/adr/).
