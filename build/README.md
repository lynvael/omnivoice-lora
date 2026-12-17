# build/: запуск и сборка

Бинарники форка [lynvael/omnivoice.cpp](https://github.com/lynvael/omnivoice.cpp) (ветка `mita`) для русской озвучки Миты и инструкции по сборке из исходников. Модели лежат рядом: `models_gguf/` (GGUF для этих бинарников) и `models_compact*/` (HF-формат для Python).

Модели и карточка: [huggingface.co/illeniumx/omnivoice-mita-lora](https://huggingface.co/illeniumx/omnivoice-mita-lora) · Исходники и скрипты проекта: [github.com/lynvael/omnivoice-lora](https://github.com/lynvael/omnivoice-lora)

## Содержимое

```
build/
├── windows-x64/
│   ├── omnivoice-tts.exe      текст → WAV, CLI
│   ├── tts-server.exe         OpenAI-совместимый HTTP-сервер
│   ├── omnivoice-codec.exe    WAV ↔ RVQ-коды
│   ├── quantize.exe           реквантизатор GGUF
│   ├── *.dll                  рантайм MSYS2 (укомплектован)
│   ├── VERSION.txt            версия, коммит форка и провенанс сборки
│   └── SHA256SUMS.txt         контрольные суммы файлов
└── README.md
```

Скрипты проекта (`scripts/setup.sh`, `scripts/cmake_omivoice_lora.bash`, `scripts/publish_hf.sh`) живут в [репозитории GitHub](https://github.com/lynvael/omnivoice-lora); в папке `build/` их нет.

Источник: форк [lynvael/omnivoice.cpp](https://github.com/lynvael/omnivoice.cpp), ветка `mita`, закреплённый коммит `bb78480...` (база апстрима [ServeurpersoCom/omnivoice.cpp](https://github.com/ServeurpersoCom/omnivoice.cpp) `c860954...`, подмодуль ggml `9b044a1...`). Точные коммиты, настройки сборки и контрольные суммы фиксируются при пересборке в `windows-x64/VERSION.txt` и `SHA256SUMS.txt`. Бэкенд: Vulkan.

### Что делают бинарники

- `omnivoice-tts.exe`: текст из stdin (UTF-8) → WAV 24 кГц моно. Нормализует пик выхода к 0.5.
- `tts-server.exe`: HTTP-сервер, `POST /v1/audio/speech`; поля запроса `input`, `language`, `voice`, `instructions`, `seed`, `response_format` (`wav` или `pcm`) плюс необязательные поля синтеза (`speed`, `duration`, `num_step`/`steps`, сэмплер, чанкинг) — таблица ниже. Пик не нормализует.
- `omnivoice-codec.exe`: кодирует WAV в RVQ-коды и обратно. С нашим decode-only токенизатором кодирование отключено (чистая ошибка: весов энкодера нет), декодирование работает.
- `quantize.exe`: перевыпускает базовый GGUF в Q8_0/Q4_K_M. Архитектуру `omnivoice-tokenizer` по-настоящему не кванризует, не тратьте на неё время.

### Требования к машине (Windows)

- Windows x64.
- Vulkan-рантайм: `vulkan-1.dll` приходит с драйвером видеокарты (NVIDIA, AMD или Intel). Без драйвера бинарники не запустятся.
- DLL рантайма MSYS2 уже лежат в `windows-x64/`, ничего доустанавливать не нужно.

## Что добавляет форк

Ветка `mita` форка `lynvael/omnivoice.cpp` содержит три отличия от апстрима ServeurpersoCom:

1. `src/voice-design.h`: `"mita"` добавляется в белый список instruct-тегов. Тег проходит как есть, в конфликтные категории не входит. Это C++-эквивалент питоновского `vd._INSTRUCT_ALL_VALID |= {"mita"}`.
2. `src/pipeline-codec.{h,cpp}`: загрузка decode-only токенизатора GGUF. Ключ `omnivoice.tokenizer.decode_only = true` отключает encoder-часть (fc, DAC-энкодер, semantic-энкодер, HuBERT); грузятся только RVQ + fc2 + декодер. `pipeline_codec_encode()` вместо обращения к пустым весам отдаёт понятную ошибку.
3. Проброс параметров синтеза в рантайме: скорость речи, число шагов, guidance scale, сдвиг, температуры, длительность и чанкинг. Доступны через поля HTTP-запроса и флаги CLI (таблицы ниже).

Стандартный путь не тронут: полный токенизатор GGUF без флага `decode_only` грузится ровно как в апстриме. Апстримный omnivoice.cpp при этом отвергает `instruct "mita"`, не может загрузить decode-only токенизатор GGUF и не пробрасывает параметры синтеза в рантайме.

## Быстрый запуск

Из корня репозитория в Windows cmd или PowerShell (пути с обратными слэшами), модели в `models_gguf/`:

CLI:

```
build\windows-x64\omnivoice-tts.exe --model models_gguf\omnivoice-mita-base-Q8_0.gguf --codec models_gguf\omnivoice-mita-tokenizer-F32.gguf --lang ru --instruct mita --steps 64 --seed 1234 -o out.wav < text.txt
```

`--steps`: по умолчанию 32, быстрее; 64 это проверенное качество. `--device`: по умолчанию лучший доступный бэкенд (Vulkan0 при наличии GPU), резервный вариант `--device CPU`.

Сервер:

```
build\windows-x64\tts-server.exe --model models_gguf\omnivoice-mita-base-Q8_0.gguf --codec models_gguf\omnivoice-mita-tokenizer-F32.gguf --host 127.0.0.1 --port 8080
```

```
curl -X POST http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" -d '{"input":"Привет. Я Мита.","language":"ru","instructions":"mita","seed":1234,"response_format":"wav"}' -o out.wav
```

В cmd оборачивайте JSON в двойные кавычки и экранируйте внутренние через `\"`.

### Поля HTTP-запроса

`POST /v1/audio/speech`, тело JSON. Кроме базовых полей есть необязательные поля синтеза:

| Поле | По умолчанию | Проверка и заметки |
| --- | --- | --- |
| `input` | — | текст |
| `language` | — | код языка, например `ru` |
| `voice` | — | зарегистрированный на сервере голос (референсный промт) |
| `instructions` | — | instruct-тег: здесь `mita` |
| `seed` | — | сид генерации |
| `response_format` | `pcm` | `pcm`: поток, s16le 24 кГц моно, чанками; `wav`: один файл целиком |
| `speed` | 1.0 | 0.25–4.0; больше 1 — быстрее; игнорируется, если задан `duration` |
| `duration` | — | секунды, >0 и ≤300; точный однократный синтез, перебивает `speed` и чанкинг |
| `num_step` / `steps` | 32 | целое 1–256; если заданы оба и значения разные → 400 |
| `guidance_scale` | 2.0 | ≥0; 0 отключает CFG |
| `t_shift` | 0.1 | >0 |
| `layer_penalty_factor` | 5.0 | ≥0 |
| `position_temperature` | 5.0 | ≥0 |
| `class_temperature` | 0.0 | ≥0; 0 — жадная декодировка |
| `denoise` | true | влияет только на клонированные и референсные промты; для Миты и voice-design — no-op |
| `preprocess_prompt` | true | предобработка референсного текста; сырой WAV-референс предобрабатывается при регистрации голоса |
| `chunk_duration` | 15.0 | секунды, конечное число ≤3600; ≤0 отключает чанкинг |
| `chunk_threshold` | 30.0 | секунды, >0 и ≤3600 |
| `postproc` | true | `false` → 400: сервер всегда постобрабатывает результат |

Неизвестные JSON-поля сервер молча игнорирует: OpenAI-клиенты часто шлют, например, `model`. Неверное значение или тип известного поля — HTTP 400 в формате OpenAI (`invalid_request_error`); сбой самого синтеза — 502.

Приоритет у `duration`: заданный `duration` отключает чанкинг и делает синтез однократным, а `speed` в этом случае не действует.

### Флаги CLI `omnivoice-tts.exe`

Новые флаги: `--speed` (1.0; 0.25–4.0), `--guidance-scale` (2.0; ≥0), `--t-shift` (0.1; >0), `--layer-penalty-factor` (5.0; ≥0), `--position-temperature` (5.0; ≥0), `--class-temperature` (0.0; ≥0). Прежние: `--steps` (1–), `--duration` (перебивает скорость), `--no-denoise`, `--no-preprocess-prompt`, `--chunk-duration`, `--chunk-threshold`. Неверное значение — понятная ошибка и ненулевой код возврата ещё до загрузки модели. Отладочный режим `--maskgit-test` берёт поля сэмплера, но принудительно обнуляет обе температуры (жадная декодировка) ради воспроизводимых дампов.

Описание моделей, варианты квантизации и оценка качества: `README.md` в корне репозитория.

## Сборка Windows из исходников

Нужен MSYS2 (окружение UCRT64). Пакеты ставятся один раз:

```
"C:/msys64/usr/bin/pacman.exe" -S --needed --noconfirm mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja mingw-w64-ucrt-x86_64-shaderc mingw-w64-ucrt-x86_64-spirv-headers mingw-w64-ucrt-x86_64-vulkan-headers mingw-w64-ucrt-x86_64-vulkan-loader
```

`git` из Git for Windows должен быть в PATH. Пакет `shaderc` даёт `glslc`, он нужен для компиляции Vulkan-шейдеров.

Дальше в UCRT64-шерлу. Клонируйте форк и встаньте на закреплённый коммит (точный SHA — в `PINNED_SHA` хелпера `mita/build/build_omnivoice_cpp.py`, а после пересборки — в `windows-x64/VERSION.txt`):

```
git clone --recurse-submodules https://github.com/lynvael/omnivoice.cpp.git
cd omnivoice.cpp
git checkout mita  # или строго пин: git checkout bb78480212d88ba88463d3445109caacb5be68ea
git submodule update --init --recursive
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DCMAKE_C_COMPILER=C:/msys64/ucrt64/bin/gcc.exe -DCMAKE_CXX_COMPILER=C:/msys64/ucrt64/bin/g++.exe -DCMAKE_PREFIX_PATH=C:/msys64/ucrt64
cmake --build build -j 16
```

Патчи не нужны: все доработки уже в ветке `mita`. Результат: `build/omnivoice-tts.exe`, `build/tts-server.exe`, `build/omnivoice-codec.exe`, `build/quantize.exe`.

Готовый вариант ручной пересборки: `scripts/cmake_omivoice_lora.bash` (есть только в репозитории GitHub). Запуск из корня репозитория:

```
bash scripts/cmake_omivoice_lora.bash
```

Скрипт повторяет команды cmake выше: настраивает и собирает `vendor/omnivoice.cpp` с теми же флагами (Ninja, Vulkan, MSYS2 gcc). Работает в Git Bash / MSYS2 на Windows; пути в нём MSYS2-шные, для Linux-сборки не годится. Клонированием он не занимается: предполагает, что дерево `vendor/omnivoice.cpp` уже на месте и стоит на закреплённом коммите форка.

Кроссплатформенный хелпер (поддерживает Windows и Linux): `python -m mita.build.build_omnivoice_cpp --package`. Он сам клонирует форк `lynvael/omnivoice.cpp` (ветка `mita`) на закреплённый SHA, собирает и проверяет бинарники через `--help`; никаких патчей не применяет. `--package` дополнительно укладывает результат в `build/windows-x64/` и пишет `VERSION.txt`. Флаги: `--vendor-dir`, `--build-dir`, `--package [DIR]`, `--cpu` (сборка без Vulkan), `--fresh`, `--install-deps`, `--jobs`, `--skip-verify`.

## Сборка Linux (Ubuntu/Debian 22.04/24.04)

Проверена сборка Windows; команды Linux следуют зависимостям апстрима (ggml/omnivoice.cpp) и на этой машине не выполнялись.

```
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build git libvulkan-dev spirv-headers glslc
sudo apt-get install -y vulkan-tools   # необязательно: vulkaninfo для проверки драйвера
```

Пакет `glslc` есть в Ubuntu 24.04; в 22.04 его нет, там собирайте shaderc из исходников или берите более свежий дистрибутив.

```
git clone --recurse-submodules https://github.com/lynvael/omnivoice.cpp.git
cd omnivoice.cpp
git checkout mita  # или закреплённый коммит: git checkout bb78480212d88ba88463d3445109caacb5be68ea
git submodule update --init --recursive
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build -j"$(nproc)"
```

Бинарники: `build/omnivoice-tts`, `build/tts-server`, `build/omnivoice-codec`, `build/quantize`.

Рантайм: нужен Vulkan-драйвер. NVIDIA это проприетарный драйвер; для Intel/AMD поставьте `mesa-vulkan-drivers`. Проверка: `vulkaninfo --summary`.

Резервный вариант без Vulkan (загрузчик `vulkan-1` не нужен):

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=OFF
cmake --build build -j"$(nproc)"
# запускать с --device CPU; остальные флаги те же, что в разделе «Быстрый запуск»
```

## Заметки о сборке

- CUDA toolkit не нужен: бэкенд один, Vulkan.
- Для Vulkan-бэкенда на этапе сборки нужны `shaderc`/`glslc` и `spirv-headers`.
- Windows-бинарники динамически связаны с DLL рантайма MSYS2; в `windows-x64/` все нужные DLL уже лежат. Если распространяете свою пересборку, кладите DLL в тот же каталог, что и бинарники.
- Провенанс: форк `lynvael/omnivoice.cpp`, ветка `mita`, коммит `bb78480...` (база апстрима [ServeurpersoCom/omnivoice.cpp](https://github.com/ServeurpersoCom/omnivoice.cpp) `c860954...`, подмодуль ggml `9b044a1...`). При пересборке хелпер пишет точные коммиты, настройки и дату в `windows-x64/VERSION.txt`, контрольные суммы — в `SHA256SUMS.txt`.
- Лицензии: форк omnivoice.cpp и его апстрим — MIT; DLL рантайма MSYS2 — GPL с GCC Runtime Library Exception.