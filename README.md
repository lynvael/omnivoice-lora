# OmniVoice LoRA: голос Миты

Код для дообучения [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice), синтеза и оценки русской речи голосом Миты из MiSide (озвучка DreamCast).

**Чтобы озвучить текст, клонировать этот репозиторий не нужно.** На [Hugging Face](https://huggingface.co/illeniumx/omnivoice-mita-lora) есть готовые модели, программы для Windows x64 и примеры для CLI, HTTP и Python. Для первого запуска рекомендуем GGUF Q8_0 с токенизатором F32 и сборку Vulkan.

## Установка для разработки

Нужны Windows x64, Git Bash или MSYS2 и [uv](https://docs.astral.sh/uv/). Для примера ниже нужна видеокарта NVIDIA с поддержкой BF16. Для извлечения аудио дополнительно нужен `ffmpeg`.

1. Поместите исходники OmniVoice 0.2.1 с `pyproject.toml` и `uv.lock` в `vendor/OmniVoice/`. Каталог `vendor/` не входит в Git, а установщик не скачивает исходники.
2. Из корня проекта запустите `bash scripts/setup.sh`. Скрипт установит Python 3.12 и синхронизирует два окружения.

| Окружение | Для чего |
| --- | --- |
| `.venv` | Аудит, WER, удалённые эксперименты и упаковка бинарников. Не устанавливайте сюда `torch`. |
| `vendor/OmniVoice/.venv` | Синтез, обучение и сборка моделей с PyTorch и CUDA. |

Расширенная оценка использует [отдельное GPU-окружение](docs/eval-extended.md) в `artifacts/cache/eval_v2/.venv`. Установщик его не создаёт.

## Синтез в Python

Скачайте [полную модель](https://huggingface.co/illeniumx/omnivoice-mita-lora/tree/main/models) в `artifacts/scratch/models/` и выполните:

```bash
vendor/OmniVoice/.venv/Scripts/python.exe -m mita.runtime.run_mita_bf16 \
  --model artifacts/scratch/models --text "Привет. Я Мита." \
  --out artifacts/scratch/mita.wav
```

Без `--model` команда ищет полную модель по локальному указателю `artifacts/releases/current.json`. Рантайм сам разрешает тег `mita`, который стандартный `omnivoice-infer` не принимает.

Для пакетного синтеза используйте JSONL с фразами:

```bash
bash scripts/generate.sh --model artifacts/scratch/models --instruct mita \
  --phrases eval/phrases.jsonl --out-dir artifacts/scratch/gen --num-step 64
```

## Обучение и оценка

Обёртки в `scripts/` выбирают окружение и разрешают пути от корня проекта. Список параметров каждой команды доступен через `-h`. Данные, модели и результаты хранятся локально в `artifacts/` и не входят в Git.

| Задача | С чего начать |
| --- | --- |
| Проверить корпус | `bash scripts/audit.sh doctor`, затем [аудит и подготовка данных](docs/audit.md) |
| Проверить локальное обучение | `bash scripts/train.sh --smoke` проверяет настройки без запуска. Добавьте `--yes`, чтобы запустить 60 шагов в фоне. |
| Сравнить конфигурации v2 | [Удалённые эксперименты](docs/remote-experiments.md): обучение и расчёт метрик на сервере, сравнение локально |
| Оценить модель | `bash scripts/run_eval.sh -h` для WER и сходства голоса; [расширенная оценка](docs/eval-extended.md) для F0, NISQA и сравнения прогонов |
| Собрать релиз | [Сборка, проверка и публикация](docs/release.md) · [Бинарники и HTTP API](docs/build/README.md) |

Локальный запуск поддерживает только `--smoke`. Ему нужны подготовленные списки `artifacts/derived/omni_v2/shards/{train,dev}/data.lst` из [конфигурации данных](configs/data_config.json). Одних весов с Hugging Face для обучения недостаточно.

Для оценки нужны CUDA и локальные аудиореференсы. Набор [eval/](eval/) используется только для чтения, результаты записываются в `artifacts/runs/eval/`.

## Воспроизводимость релиза

В `r16-2400` адаптер LoRA (`r=16`, `alpha=32`) слит с базой на шаге 2400 без усреднения. Исходный чекпоинт удалён. Сохранённый `checkpoint-2800` относится к другому запуску и не воспроизводит этот релиз. Для новой сборки используйте новый `build-id`.

Проект фанатский, для личного некоммерческого использования. [Условия использования весов](https://huggingface.co/illeniumx/omnivoice-mita-lora#лицензия).
