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

Личная некоммерческая дообученная модель OmniVoice, которая говорит по-русски голосом Миты из MiSide (русская озвучка DreamCast). Один диктор, один instruct-тег `mita`, язык `ru`. Репозиторий содержит модели в трёх форматах (HF, GGUF) и готовые бинарники для Windows x64.

Исходный код, скрипты и патчи: [github.com/lynvael/omnivoice-lora](https://github.com/lynvael/omnivoice-lora) (дообучение, оценка, конвертация GGUF, сборка бинарников).

## Модель

База: [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) 0.2.1: LLM-бэкбон Qwen3-0.6B и аудиокодек Higgs Audio v2 (токенизатор речи, 24 кГц). Дообучение: LoRA r=16, слитая с базой (усреднение чекпоинтов 300/400/500, `soup-345`). Данные: 612 клипов с репликами Миты, 16.47 минуты (582 train + 30 dev).

Промпт-префикс, который получает модель:

```
<|lang_start|>ru<|lang_end|><|instruct_start|>mita<|instruct_end|>
```

`mita` не является специальным токеном: токенизатор разбирает его на `mit` + `a`. Апстримный OmniVoice проверяет `instruct` по закрытому белому списку и отвергает этот тег, поэтому рантайму нужен патч:

- Python: `vd._INSTRUCT_ALL_VALID |= {"mita"}` в памяти до генерации. Ровно `|=`: он мутирует общий объект множества; обычное `=` перепривяжет имя, и патч не сработает.
- C++ (форк omnivoice.cpp): вшито в бинарники из `build/`.

После слияния любой другой instruct-тег даёт не-Миту.

## Содержимое репозитория

| Путь | Размер | Что внутри |
| --- | --- | --- |
| `models_compact/` | 1.327 GB | HF-формат: fp16 LLM + decode-only аудио-токенизатор |
| `models_compact_pruned/` | 1.232 GB | То же, но с урезанным текстовым словарём |
| `models_gguf/` | ~2.19 GB | GGUF для omnivoice.cpp: F16 / Q8_0 / Q4_K_M + токенизатор |
| `build/` | — | Пропатченные бинарники Windows x64 и сборка из исходников: [`build/README.md`](build/README.md) |

### models_compact/ и models_compact_pruned/

`models_compact/`: LLM сохранена в fp16, аудио-токенизатор урезан до decode-пути (`acoustic_decoder`, `fc2`, RVQ-квантайзер). Encoder-часть (HuBERT/DAC-энкодер) удалена: кодировать референсное аудио модель не умеет, `encode()` бросает исключение; clone-промт с заранее готовыми RVQ-кодами по-прежнему принимается. Перевод в fp16 звук не изменил: все 20 wav оценочного набора совпадают с fp32-слиянием по sha256. Внутри `audio_tokenizer/` лежит файл `LICENSE` токенизатора.

`models_compact_pruned/`: то же, но текстовый словарь урезан со 151 676 до 106 438 токенов (кириллица, латиница, ASCII, пунктуация, 33 специальных токена). Строки эмбеддингов скопированы перестановкой, без арифметики; перетокенизация 2 625 строк дала 0 расхождений; на оценочном наборе 20/20 wav совпали с `models_compact/` по sha256. Подробности в `prune_meta.json`.

### models_gguf/

| Файл | Размер | Примечание |
| --- | --- | --- |
| `omnivoice-mita-base-F16.gguf` | 1.136 GB | Опорный, без квантизации |
| `omnivoice-mita-base-Q8_0.gguf` | 605 MB | **Рекомендуемый** |
| `omnivoice-mita-base-Q4_K_M.gguf` | 367 MB | Самый маленький, см. оговорку ниже |
| `omnivoice-mita-tokenizer-F32.gguf` | 88 MB | Decode-only токенизатор, обязателен |

Готовые наборы: Q8_0 + F32-токенизатор = 693 MB, Q4_K_M + F32-токенизатор = 455 MB. Базовые GGUF конвертированы из `models_compact_pruned/` и несут урезанный словарь (106 438 токенов) внутри себя.

Файлы рассчитаны на пропатченный форк [ServeurpersoCom/omnivoice.cpp](https://github.com/ServeurpersoCom/omnivoice.cpp) (архитектуры `omnivoice-lm` и `omnivoice-tokenizer`). В обычный llama.cpp и llama-server их не загрузить: там нет архитектуры OmniVoice. Пропатченный рантайм лежит в `build/`: он принимает `mita` в instruct-списке и умеет грузить decode-only токенизатор (ключ `omnivoice.tokenizer.decode_only` в GGUF). Непатченный omnivoice.cpp отвергает и то и другое.

Про квантизацию: утилита `quantize` не кванризует архитектуру `omnivoice-tokenizer` по-настоящему (вместо квантизации получается просто F32→F16-каст), поэтому токенизатор отдаётся только в F32. Ручной F16-каст на оценочном наборе дал те же 20/20 идентичных wav, но в поставку он не входит.

## Быстрый старт (Windows)

Нужны Windows x64 и Vulkan-рантайм из драйвера видеокарты (`vulkan-1.dll` ставит драйвер NVIDIA/AMD/Intel). Команды ниже выполняются из корня репозитория.

Текст в WAV (текст подаётся через stdin в UTF-8):

```
build\windows-x64\omnivoice-tts.exe --model models_gguf\omnivoice-mita-base-Q8_0.gguf --codec models_gguf\omnivoice-mita-tokenizer-F32.gguf --lang ru --instruct mita --steps 64 --seed 1234 -o out.wav < text.txt
```

- `--steps`: по умолчанию 32 (быстрее); 64 проверен оценкой.
- `--device`: если не указать, выбирается лучший доступный бэкенд (Vulkan0 при наличии GPU); без GPU укажите `--device CPU`.

HTTP-сервер (OpenAI-совместимый `/v1/audio/speech`):

```
build\windows-x64\tts-server.exe --model models_gguf\omnivoice-mita-base-Q8_0.gguf --codec models_gguf\omnivoice-mita-tokenizer-F32.gguf --host 127.0.0.1 --port 8080
```

```
curl -X POST http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" -d '{"input":"Привет. Я Мита.","language":"ru","instructions":"mita","seed":1234,"response_format":"wav"}' -o out.wav
```

В cmd оборачивайте JSON в двойные кавычки и экранируйте внутренние через `\"`. CLI нормализует пик выхода к 0.5; сервер этой нормализации не делает, громкость у двух путей может отличаться.

## Оценка

Замороженный набор из 20 русских фраз, 64 шага, сид `1234*1000+i` по фразе, `ru`/`mita`, Vulkan0. WER считал faster-whisper large-v3; SIM: WavLM+ECAPA-головка против якоря из 60 клипов Миты, `sim_best` это максимум косинусов.

| Вариант | WER | sim_best | sim_centroid | Заметки |
| --- | --- | --- | --- | --- |
| `gguf_ref_pytorch` (PyTorch, `models_compact_pruned/`) | 0.00 % | 0.6820 ± 0.0524 | 0.7377 | Опорный прогон |
| `gguf_q8_0` | 0.00 % (pass) | 0.6818 ± 0.0591 | 0.7381 | Паритет с опорой |
| `gguf_q4_k_m` | 0.89 % (pass) | 0.6594 ± 0.0490 | 0.7083 | Послушайте перед внедрением |

- Нетренированная база с тем же тегом `mita` даёт `sim_best` 0.272: сам тег голос не клонирует, это работа LoRA.
- WER здесь право вето, а не рейтинг: 19 фраз из 20 уже имеют 0.00 %. Ранжируем по `sim_best`.
- Q4_K_M: единственная ошибка WER это замена имени в p01 («Мита» → «Нита»), самое большое падение SIM в p13 (−0.11). Ни WER, ни SIM не слышат артефакты квантизации (щелчки, жужжание), поэтому Q4 берите только после прослушивания.
- 20 фраз это малая выборка; считайте числа ориентиром, а не приговором.

## Python (models_compact*)

Нужен апстримный пакет `omnivoice` 0.2.1. Работает и с `models_compact/`, и с `models_compact_pruned/`.

```python
import omnivoice.utils.voice_design as vd
vd._INSTRUCT_ALL_VALID |= {"mita"}  # патч белого списка, строго |=

import soundfile as sf
from omnivoice.models.omnivoice import OmniVoice

model = OmniVoice.from_pretrained("models_compact_pruned", device_map="cuda", dtype="auto")
audio = model.generate(
    text=["Привет. Я Мита."],
    language="ru",
    instruct="mita",
    num_step=64,
    guidance_scale=2.0,
    t_shift=0.1,
    postprocess_output=True,
)
sf.write("out.wav", audio[0], 24000)
```

`models_compact*` decode-only: голый `from_pretrained` напечатает предупреждение о недостающих весах энкодера, это ожидаемо, они удалены намеренно. Clone-голос из wav здесь недоступен: используйте GGUF-бинарники из `build/` или заранее закодированный RVQ-промт.

## Ограничения

- Один диктор, только русский язык.
- У `models_compact*` единственный instruct-тег: `mita`.
- Q4_K_M меньше, но чуть хуже; решение за слухом, не за метриками.
- Модель может давать неудачные фразы: обрыв, лишний шум. Меняйте сид и переформулируйте.

## Лицензия

Веса это производная от [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice): в апстрим-карте указан CC-BY-NC без версии, здесь трактуем его как CC-BY-NC-4.0, только некоммерческое и личное использование. Проект личный: он не аффилирован с правообладателями MiSide и не одобрен ими (подробности в «Disclaimer»). Датасет и аудио из игры в репозиторий не входят.

## Disclaimer

Мита это персонаж игры MiSide (разработчики AiHA Games / Soviet Games), и права на голос персонажа принадлежат их правообладателям. Проект фанатский и личный: он не аффилирован с создателями игры и не одобрен ими, равно как и актёрами озвучки. Не используйте модель для выдавания себя за другого человека, мошенничества и обманных записей.