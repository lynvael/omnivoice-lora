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

# OmniVoice Mita: русская озвучка Миты из MiSide

Личная некоммерческая дообученная модель OmniVoice: говорит по-русски голосом Миты из MiSide (русская озвучка DreamCast). Один диктор, один instruct-тег `mita`, язык `ru`. Модели в форматах HF и GGUF, готовые бинарники для Windows x64 (Vulkan и CUDA).

Исходный код и скрипты: [github.com/lynvael/omnivoice-lora](https://github.com/lynvael/omnivoice-lora). Модели и карточка: [huggingface.co/illeniumx/omnivoice-mita-lora](https://huggingface.co/illeniumx/omnivoice-mita-lora).

## Модель

База: [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) 0.2.1 (снимок `3fc979d`) — LLM-бэкбон Qwen3-0.6B и аудиокодек Higgs Audio v2 (24 кГц). Дообучение: LoRA r=16, alpha=32 на чистой базе; финальный чекпоинт 2400 слит с базой без усреднения чекпоинтов.

`instruct="mita"` — текстовый префикс `<|lang_start|>ru<|lang_end|><|instruct_start|>mita<|instruct_end|>`, не отдельный токен и не веса. Апстримный OmniVoice сверяет тег с закрытым белым списком и отвергает `mita`, поэтому рантайм патчит список в памяти: Python — `vd._INSTRUCT_ALL_VALID |= {"mita"}` (строго `|=`, не `=`), C++ — доработка вшита в бинарники из `build/`. Митой делает слияние только тег `mita`; любой другой instruct-тег даёт не-Миту.

## Содержимое репозитория

| Путь | Размер | Что внутри |
| --- | --- | --- |
| `models/` | 3.267 GB | HF-формат: полный merged fp32 LLM + полный аудио-токенизатор (энкодер и декодер) |
| `models_compact_pruned/` | 1.232 GB | fp16 LLM, decode-only аудио-токенизатор, урезанный текстовый словарь |
| `models_gguf/` | 2.197 GB | GGUF для omnivoice.cpp: F16 / Q8_0 / Q4_K_M + F32-токенизатор |
| `build/` | — | Бинарники форка Windows x64 (Vulkan, CUDA) и [`build/README.md`](build/README.md) |

`models/`: полный merged fp32 каталог — LLM в fp32 и полный аудио-токенизатор (энкодер и декодер); `encode()` работает, клонирование голоса из wav доступно. Файл `LICENSE` токенизатора лежит внутри `audio_tokenizer/`.

`models_compact_pruned/`: LLM в fp16, аудио-токенизатор урезан до decode-пути. Энкодер (HuBERT/DAC) удалён: `encode()` недоступен, референсное аудио модель не кодирует; заранее закодированный RVQ-промт принимается. Текстовый словарь урезан со 151 676 до 106 438 токенов (кириллица, латиница, ASCII, пунктуация, 33 специальных токена); строки эмбеддингов скопированы перестановкой, без арифметики.

`models_gguf/`: F16 (опорный, без квантизации), Q8_0 (рекомендуемый по умолчанию), Q4_K_M (самый маленький, послушайте перед внедрением) и F32-токенизатор (обязателен, decode-only). Базовые GGUF конвертированы из `models_compact_pruned/` и несут урезанный словарь (106 438 токенов) внутри себя. Файлы рассчитаны на форк [lynvael/omnivoice.cpp](https://github.com/lynvael/omnivoice.cpp) (ветка `mita`; база апстрима — [ServeurpersoCom/omnivoice.cpp](https://github.com/ServeurpersoCom/omnivoice.cpp)), а не на обычный llama.cpp/llama-server: там нет архитектуры OmniVoice, а рантайм из `build/` принимает `mita` и decode-only токенизатор. Утилита `quantize` не кванризует `omnivoice-tokenizer` по-настоящему (получается лишь F32→F16-каст), поэтому токенизатор отдаётся только в F32; квантизации подвергаются базовые GGUF.

## Быстрый старт (Windows)

Нужны Windows x64. Vulkan-пакет (`build\windows-x64\vulkan\`) работает на рантайме из драйвера видеокарты (`vulkan-1.dll` ставит драйвер NVIDIA/AMD/Intel). CUDA-пакет (`build\windows-x64\cuda\`, ~581 MB) дополнительно требует драйвер NVIDIA и Visual C++ Redistributable x64; CUDA-библиотеки уже лежат в пакете. Команды ниже — для Vulkan-пакета; для CUDA-пакета в пути замените `vulkan` на `cuda`. Выполняются из корня репозитория, текст в WAV подаётся через stdin в UTF-8.

```
build\windows-x64\vulkan\omnivoice-tts.exe --model models_gguf\omnivoice-mita-base-Q8_0.gguf --codec models_gguf\omnivoice-mita-tokenizer-F32.gguf --lang ru --instruct mita --steps 64 --seed 1234 -o out.wav < text.txt
```

`--steps`: по умолчанию 32 (быстрее), в примере выше — 64 (медленнее). `--device`: по умолчанию лучший доступный бэкенд (`Vulkan0` в vulkan-пакете, `CUDA0` в cuda-пакете); без GPU укажите `--device CPU`.

HTTP-сервер (OpenAI-совместимый `/v1/audio/speech`):

```
build\windows-x64\vulkan\tts-server.exe --model models_gguf\omnivoice-mita-base-Q8_0.gguf --codec models_gguf\omnivoice-mita-tokenizer-F32.gguf --host 127.0.0.1 --port 8080
```

```
curl -X POST http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" -d '{"input":"Привет. Я Мита.","language":"ru","instructions":"mita","seed":1234,"response_format":"wav"}' -o out.wav
```

В cmd оборачивайте JSON в двойные кавычки и экранируйте внутренние через `\"`. CLI нормализует пик выхода к 0.5; сервер этой нормализации не делает, громкость у двух путей может отличаться.

Сервер принимает и необязательные поля синтеза: `speed` (0.25–4.0; больше 1 — быстрее; добавьте `"speed": 1.25` в тело запроса), `duration` (секунды, ≤300; точный однократный вывод, перебивает скорость), `num_step`/`steps` и параметры сэмплера (`guidance_scale`, `t_shift`, температуры), а также шумоподавление и чанкинг. В CLI то же через `--speed`, `--duration`, `--steps` и другие флаги. Полная таблица полей, дефолтов и валидации — в [`build/README.md`](build/README.md).

## Python (models/ и models_compact_pruned/)

Нужен апстримный пакет `omnivoice` 0.2.1. Работает и с `models/`, и с `models_compact_pruned/`.

```python
import omnivoice.utils.voice_design as vd
vd._INSTRUCT_ALL_VALID |= {"mita"}  # патч белого списка, строго |=

import soundfile as sf
from omnivoice.models.omnivoice import OmniVoice

model = OmniVoice.from_pretrained("models_compact_pruned", device_map="cuda", dtype="auto")
audio = model.generate(text=["Привет. Я Мита."], language="ru", instruct="mita",
                       num_step=64, guidance_scale=2.0, t_shift=0.1, postprocess_output=True)
sf.write("out.wav", audio[0], 24000)
```

`models/` — полный каталог: `encode()` работает, клонирование голоса из wav доступно. `models_compact_pruned/` decode-only: голый `from_pretrained` напечатает ожидаемое предупреждение о недостающих весах энкодера (они удалены намеренно). Клонирование голоса из wav там недоступно: используйте `models/` или заранее закодированный RVQ-промт (`--ref-rvq` вместе с `--ref-text`). GGUF-бинарники из `build/` принимают только заранее закодированный RVQ, не сырой wav: токенизатор decode-only, `--ref-wav` не кодирует.

## Ограничения

- Один диктор, только русский язык; единственный instruct-тег — `mita`.
- Q4_K_M меньше, но может терять качество; проверяйте на слух.
- Модель может давать неудачные фразы: обрыв, лишний шум. Меняйте сид и переформулируйте.

## Лицензия

Веса — производная от [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice): в апстрим-карте указан CC-BY-NC без версии, здесь трактуем его как CC-BY-NC-4.0, только некоммерческое и личное использование. Проект личный: он не аффилирован с правообладателями MiSide и не одобрен ими. Датасет и аудио из игры в репозиторий не входят.

## Disclaimer

Мита это персонаж игры MiSide (разработчики AiHA Games / Soviet Games), и права на голос персонажа принадлежат их правообладателям. Проект фанатский и личный: он не аффилирован с создателями игры и не одобрен ими, равно как и актёрами озвучки. Не используйте модель для выдавания себя за другого человека, мошенничества и обманных записей.
