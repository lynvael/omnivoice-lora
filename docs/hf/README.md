---
license: cc-by-nc-4.0
language:
- ru
pipeline_tag: text-to-speech
base_model: k2-fsa/OmniVoice
tags:
- omnivoice
- tts
- russian
- mita
- lora
- gguf
---

# OmniVoice Mita — синтез русской речи

Модель озвучивает текст голосом Миты из MiSide (русская озвучка DreamCast). Для синтеза укажите язык `ru` и голос `mita`. На Windows x64 можно получить WAV без Python.

## Быстрый старт на Windows

Скачайте только три компонента, сохранив структуру каталогов:

1. [Модель Q8_0](https://huggingface.co/illeniumx/omnivoice-mita-lora/resolve/main/models_gguf/omnivoice-mita-base-Q8_0.gguf) → `models_gguf/`.
2. [Токенизатор F32](https://huggingface.co/illeniumx/omnivoice-mita-lora/resolve/main/models_gguf/omnivoice-mita-tokenizer-F32.gguf) → туда же. Он нужен для всех вариантов GGUF.
3. [Пакет Vulkan](https://huggingface.co/illeniumx/omnivoice-mita-lora/tree/main/build/windows-x64/vulkan) целиком, включая DLL → `build/windows-x64/vulkan/`. Нужен драйвер с поддержкой Vulkan.

Если у вас установлен `hf`, все три компонента можно скачать одной командой:

```cmd
hf download illeniumx/omnivoice-mita-lora --include "models_gguf/omnivoice-mita-base-Q8_0.gguf" "models_gguf/omnivoice-mita-tokenizer-F32.gguf" "build/windows-x64/vulkan/*" --local-dir .
```

Откройте **cmd.exe** в папке с `build` и `models_gguf`. Первая команда включает UTF-8, вторая создаёт файл с примером текста, третья записывает `out.wav` (24 кГц, моно).

```cmd
chcp 65001
echo Привет. Я Мита.>text.txt
build\windows-x64\vulkan\omnivoice-tts.exe --model models_gguf\omnivoice-mita-base-Q8_0.gguf --codec models_gguf\omnivoice-mita-tokenizer-F32.gguf --lang ru --instruct mita --steps 64 --seed 1234 -o out.wav < text.txt
```

Для NVIDIA можно вместо Vulkan скачать [пакет CUDA](https://huggingface.co/illeniumx/omnivoice-mita-lora/tree/main/build/windows-x64/cuda) и заменить `vulkan` на `cuda` в командах. Нужны драйвер NVIDIA и Visual C++ Redistributable x64. Для вычислений на процессоре добавьте `--device CPU`.

## Локальный HTTP API

Запустите сервер в том же каталоге:

```cmd
build\windows-x64\vulkan\tts-server.exe --model models_gguf\omnivoice-mita-base-Q8_0.gguf --codec models_gguf\omnivoice-mita-tokenizer-F32.gguf --host 127.0.0.1 --port 8080
```

Во втором окне **cmd.exe** отправьте запрос на совместимый с OpenAI эндпоинт. В JSON голос задаётся полем `instructions`, а в CLI — флагом `--instruct`.

```cmd
chcp 65001
curl.exe http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" -d "{\"input\":\"Привет. Я Мита.\",\"language\":\"ru\",\"instructions\":\"mita\",\"seed\":1234,\"response_format\":\"wav\"}" -o speech.wav
```

Для ускорения речи добавьте `"speed": 1.25`. Если указать `duration` в секундах, сервер проигнорирует `speed`. Громкость WAV может отличаться от CLI: сервер не нормализует пиковый уровень. [Все параметры CLI и API](https://huggingface.co/illeniumx/omnivoice-mita-lora/blob/main/build/README.md).

## Как выбрать модель

| Каталог | Когда использовать | Референс в WAV |
| --- | --- | --- |
| `models_gguf/` | CLI и сервер из `build/`. Q8_0 — для начала, F16 — без квантизации, Q4_K_M — для экономии памяти с возможной потерей качества. | Нет |
| `models_compact_pruned/` | Синтез в Python с меньшим расходом памяти: FP16 и сокращённый словарь. | Нет |
| `models/` | Полная модель FP32 для Python с энкодером и декодером аудио. | Да |

GGUF рассчитаны на [форк omnivoice.cpp](https://github.com/lynvael/omnivoice.cpp/tree/mita), а не на `llama-server`. В GGUF и компактной модели нет аудиоэнкодера. Для них референс нужно заранее преобразовать в RVQ-коды; в CLI передайте `--ref-rvq` и `--ref-text` вместо `--ref-wav`.

## Python

Скачайте весь каталог `models_compact_pruned/` или `models/`. Пример для CUDA требует `omnivoice` 0.2.1 и `soundfile`. Стандартный OmniVoice не распознаёт `mita`, поэтому перед генерацией добавьте тег в список разрешённых значений.

```python
import omnivoice.utils.voice_design as vd
import soundfile as sf
from omnivoice.models.omnivoice import OmniVoice

vd._INSTRUCT_ALL_VALID |= {"mita"}
model = OmniVoice.from_pretrained("models_compact_pruned", device_map="cuda", dtype="auto")
audio = model.generate(
    text=["Привет. Я Мита."], language="ru", instruct="mita",
    num_step=64, guidance_scale=2.0, t_shift=0.1, postprocess_output=True,
)
sf.write("out.wav", audio[0], 24000)
```

Для компактной модели предупреждение об отсутствующих весах энкодера ожидаемо. Для полной замените путь на `"models"`.

## Произношение и ограничения

- Модель рассчитана на один русский голос. Если ударение неверное, поставьте знак ударения после гласной: `за́мок` или `замо́к`.
- `[laughter]` и `[sigh]` добавляют смех и вздох. Вставляйте их в текст, а не в `instructions`. Они не задают эмоцию всей фразы.
- Если фраза обрывается или слышен шум, смените `seed` или переформулируйте текст.

## Основа модели

[OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) 0.2.1, Qwen3-0.6B и аудиокодек Higgs Audio v2. Адаптер LoRA (`r=16`, `alpha=32`) слит с базой на шаге 2400 без усреднения. Отдельно загружать адаптер не нужно. [Исходный код и скрипты](https://github.com/lynvael/omnivoice-lora).

## Лицензия

Только для личного некоммерческого использования. В карточке базовой модели указана CC BY-NC без версии; здесь она трактуется как [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

Это фанатский проект, не связанный с создателями MiSide или актёрами озвучки и не одобренный ими. Не используйте синтез для мошенничества, выдачи себя за другого человека или создания вводящих в заблуждение записей.
