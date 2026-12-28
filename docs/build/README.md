# build/: запуск и сборка

Бинарники форка [lynvael/omnivoice.cpp](https://github.com/lynvael/omnivoice.cpp) (ветка `mita`) для русской озвучки Миты и инструкции по сборке из исходников. Два готовых пакета под Windows x64: `windows-x64/vulkan/` (Vulkan, работает на любом GPU с драйвером Vulkan) и `windows-x64/cuda/` (CUDA, только NVIDIA). Модели лежат рядом: `models_gguf/` (GGUF для этих бинарников) и `models_compact*/` (HF-формат для Python).

Модели и карточка: [huggingface.co/illeniumx/omnivoice-mita-lora](https://huggingface.co/illeniumx/omnivoice-mita-lora) · Исходники и скрипты проекта: [github.com/lynvael/omnivoice-lora](https://github.com/lynvael/omnivoice-lora)

## Содержимое

```
build/
├── windows-x64/
│   ├── vulkan/                        бэкенд Vulkan (по умолчанию)
│   │   ├── omnivoice-tts.exe          текст → WAV, CLI
│   │   ├── tts-server.exe             OpenAI-совместимый HTTP-сервер
│   │   ├── omnivoice-codec.exe        WAV ↔ RVQ-коды
│   │   ├── quantize.exe               реквантизатор GGUF
│   │   ├── *.dll                      рантайм MSYS2 (укомплектован)
│   │   ├── VERSION.txt                версия, коммит форка и провенанс сборки
│   │   └── SHA256SUMS.txt             контрольные суммы файлов
│   └── cuda/                          бэкенд CUDA (NVIDIA, ~580.7 MB)
│       ├── те же четыре .exe          те же инструменты, сборка с GGML_CUDA=ON
│       ├── ggml*.dll                  DLL ggml, включая ggml-cuda.dll
│       ├── cudart64_13.dll            CUDA runtime DLLs:
│       ├── cublas64_13.dll            cudart, cublas, cublasLt
│       ├── cublasLt64_13.dll          (в пакете; DLL MSYS2 не нужны)
│       ├── VERSION.txt                версия, коммит форка и провенанс сборки
│       └── SHA256SUMS.txt             контрольные суммы файлов
└── README.md
```

Скрипты проекта (`scripts/setup.sh`, `scripts/cmake_omivoice_lora.bash`, `scripts/cmake_omivoice_lora_cuda.bash`, `scripts/publish_hf.sh`) живут в [репозитории GitHub](https://github.com/lynvael/omnivoice-lora); в папке `build/` их нет.

Источник: форк [lynvael/omnivoice.cpp](https://github.com/lynvael/omnivoice.cpp), ветка `mita`, закреплённый коммит `bb78480...` (база апстрима [ServeurpersoCom/omnivoice.cpp](https://github.com/ServeurpersoCom/omnivoice.cpp) `c860954...`, подмодуль ggml `9b044a1...`). Точные коммиты, настройки сборки и контрольные суммы фиксируются при пересборке в `VERSION.txt` и `SHA256SUMS.txt` каталога каждого бэкенда (`windows-x64/vulkan/`, `windows-x64/cuda/`). Бэкенды: Vulkan (по умолчанию) и CUDA.

### Что делают бинарники

- `omnivoice-tts.exe`: текст из stdin (UTF-8) → WAV 24 кГц моно. Нормализует пик выхода к 0.5.
- `tts-server.exe`: HTTP-сервер, `POST /v1/audio/speech`; поля запроса `input`, `language`, `voice`, `instructions`, `seed`, `response_format` (`wav` или `pcm`) плюс необязательные поля синтеза (`speed`, `duration`, `num_step`/`steps`, сэмплер, чанкинг) — таблица ниже. Пик не нормализует.
- `omnivoice-codec.exe`: кодирует WAV в RVQ-коды и обратно. С нашим decode-only токенизатором кодирование отключено (чистая ошибка: весов энкодера нет), декодирование работает.
- `quantize.exe`: перевыпускает базовый GGUF в Q8_0/Q4_K_M. Архитектуру `omnivoice-tokenizer` по-настоящему не кванризует, не тратьте на неё время.

### Требования к машине (Windows)

- Windows x64.
- Vulkan-пакет (`windows-x64/vulkan/`): `vulkan-1.dll` приходит с драйвером видеокарты (NVIDIA, AMD или Intel). Без драйвера бинарники не запустятся. DLL рантайма MSYS2 уже лежат в каталоге, ничего доустанавливать не нужно.
- CUDA-пакет (`windows-x64/cuda/`): драйвер NVIDIA (`nvcuda.dll`) и Visual C++ Redistributable x64 (бинарники импортируют `MSVCP140`, `VCRUNTIME140`, `VCRUNTIME140_1`, `VCOMP140`). Redistributable в пакет не входит, ставьте отдельно; DLL MSYS2 не нужны. CUDA-библиотеки (`cudart64_13.dll`, `cublas64_13.dll`, `cublasLt64_13.dll`) и DLL ggml уже лежат в каталоге.

## Что добавляет форк

Ветка `mita` форка `lynvael/omnivoice.cpp` содержит три отличия от апстрима ServeurpersoCom:

1. `src/voice-design.h`: `"mita"` добавляется в белый список instruct-тегов. Тег проходит как есть, в конфликтные категории не входит. Это C++-эквивалент питоновского `vd._INSTRUCT_ALL_VALID |= {"mita"}`.
2. `src/pipeline-codec.{h,cpp}`: загрузка decode-only токенизатора GGUF. Ключ `omnivoice.tokenizer.decode_only = true` отключает encoder-часть (fc, DAC-энкодер, semantic-энкодер, HuBERT); грузятся только RVQ + fc2 + декодер. `pipeline_codec_encode()` вместо обращения к пустым весам отдаёт понятную ошибку.
3. Проброс параметров синтеза в рантайме: скорость речи, число шагов, guidance scale, сдвиг, температуры, длительность и чанкинг. Доступны через поля HTTP-запроса и флаги CLI (таблицы ниже).

Стандартный путь не тронут: полный токенизатор GGUF без флага `decode_only` грузится ровно как в апстриме. Апстримный omnivoice.cpp при этом отвергает `instruct "mita"`, не может загрузить decode-only токенизатор GGUF и не пробрасывает параметры синтеза в рантайме.

## Быстрый запуск

Из корня репозитория в Windows cmd или PowerShell (пути с обратными слэшами), модели в `models_gguf/`. Команды ниже — для Vulkan-пакета; для CUDA-пакета тот же запуск из `build\windows-x64\cuda\`.

CLI:

```
build\windows-x64\vulkan\omnivoice-tts.exe --model models_gguf\omnivoice-mita-base-Q8_0.gguf --codec models_gguf\omnivoice-mita-tokenizer-F32.gguf --lang ru --instruct mita --steps 64 --seed 1234 -o out.wav < text.txt
```

`--steps`: по умолчанию 32, быстрее; 64 это проверенное качество. `--device`: по умолчанию лучший доступный бэкенд (`Vulkan0` в vulkan-пакете, `CUDA0` в cuda-пакете), можно указать явно (`--device CUDA0`); резервный вариант `--device CPU`.

Сервер:

```
build\windows-x64\vulkan\tts-server.exe --model models_gguf\omnivoice-mita-base-Q8_0.gguf --codec models_gguf\omnivoice-mita-tokenizer-F32.gguf --host 127.0.0.1 --port 8080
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

## Сборка Windows из исходников (Vulkan)

Нужен MSYS2 (окружение UCRT64). Пакеты ставятся один раз:

```
"C:/msys64/usr/bin/pacman.exe" -S --needed --noconfirm mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja mingw-w64-ucrt-x86_64-shaderc mingw-w64-ucrt-x86_64-spirv-headers mingw-w64-ucrt-x86_64-vulkan-headers mingw-w64-ucrt-x86_64-vulkan-loader
```

`git` из Git for Windows должен быть в PATH. Пакет `shaderc` даёт `glslc`, он нужен для компиляции Vulkan-шейдеров.

Дальше в UCRT64-шерлу. Клонируйте форк и встаньте на закреплённый коммит (точный SHA — в `PINNED_SHA` хелпера `mita/build/build_omnivoice_cpp.py`, а после пересборки — в `windows-x64/vulkan/VERSION.txt`):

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

Кроссплатформенный хелпер (поддерживает Windows и Linux): `python -m mita.build.build_omnivoice_cpp --package`. Он сам клонирует форк `lynvael/omnivoice.cpp` (ветка `mita`) на закреплённый SHA, собирает и проверяет бинарники через `--help`; никаких патчей не применяет. `--package` укладывает результат в `build/<platform>-<arch>/<backend>/` (на Windows — `build\windows-x64\vulkan\`, `...\cpu\`, `...\cuda\`; явный `--package DIR` важнее) и пишет `VERSION.txt` + `SHA256SUMS.txt`.

Бэкенды: по умолчанию Vulkan (`GGML_VULKAN=ON`); `--cpu` — `GGML_VULKAN=OFF`; `--cuda` — `GGML_CUDA=ON` (`--cpu` и `--cuda` взаимоисключают). CUDA-сборка идёт в отдельное дерево `<vendor-dir>/build-cuda` (Vulkan/CPU — `<vendor-dir>/build`), чтобы кэш Vulkan-сборки не перезатирался; CMake-кэш чужого бэкенда в дереве хелпер отвергает (для CPU↔Vulkan — предупреждение). `--cuda-arch ARCH` допустим только с `--cuda`: `CMAKE_CUDA_ARCHITECTURES`, по умолчанию `86` (RTX 3060 Ti, sm_86); принимает `native` (GPU определяются на этапе configure) или список вида `75-virtual;86-real`.

Остальные флаги: `--vendor-dir`, `--build-dir`, `--fresh`, `--install-deps`, `--jobs`, `--skip-verify`. `--fresh` удаляет дерево сборки, но отказывается трогать деревья проекта и vendor, всё под `build/` и каталоги с `VERSION.txt`/`SHA256SUMS.txt` внутри. `--install-deps --cuda` пакеты не ставит: печатает ручные инструкции по MSVC и CUDA Toolkit.

## Сборка Linux (Vulkan; Ubuntu/Debian 22.04/24.04)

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

Бэкенд CUDA (Windows и Linux): см. «Сборка CUDA».

## Сборка CUDA

Требования (ставятся вручную; `--install-deps --cuda` ничего не устанавливает, а печатает эти инструкции):

- **Windows**: Visual Studio Build Tools с нагрузкой «Desktop development with C++» (компоненты MSVC v143+ x64, Windows SDK) и NVIDIA CUDA Toolkit, совместимый с драйвером видеокарты. Проверенная сборка: MSVC 19.52.37032 (VS 18 Build Tools, toolset 14.52), CUDA 13.5 (nvcc V13.5.79), архитектура `86`. `nvcc.exe` хелпер и скрипт находят в `CUDA_PATH`, в `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*` (новейшая версия) и в PATH; хелпер дополнительно читает `CUDAToolkit_ROOT`/`CUDA_HOME`. `vcvars64.bat` находят через переменную `VCVARS64`, vswhere или типовые раскладки VS. CMake, Ninja и git — в PATH; пакеты MSYS2 ucrt64 подходят.
- **Linux**: gcc/g++ (build-essential), cmake, ninja-build, git и NVIDIA CUDA Toolkit (`nvcc` в PATH или `/usr/local/cuda/bin/nvcc`).

### Ручная сборка

Windows: откройте cmd, вызовите `vcvars64.bat` своей установки Visual Studio (например `C:\Program Files\Microsoft Visual Studio\<издание>\VC\Auxiliary\Build\vcvars64.bat`), затем из каталога `vendor/omnivoice.cpp`, стоящего на закреплённом коммите:

```
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cuda -j 16
```

Linux:

```
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cuda -j"$(nproc)"
```

`build-cuda` — отдельное дерево: кэш Vulkan-сборки в `build/` не трогается. `CMAKE_CUDA_ARCHITECTURES=86` — архитектура вашей GPU (86 = RTX 3060 Ti, sm_86); без него вендорный CMake собирает fat-бинарник под все архитектуры, а `GGML_NATIVE` его не перекрывает.

### Готовые скрипты

`bash scripts/cmake_omivoice_lora_cuda.bash` — один bash-скрипт на обе ОС, запускается из любого каталога; `vendor/omnivoice.cpp` должен быть уже клонирован на закреплённом коммите. Windows-ветка (Git Bash/MSYS2) сама находит `vcvars64.bat` и `nvcc`, зовёт `cmd.exe` и собирает; Linux-ветка — gcc/g++ + nvcc. Обе: Release, Ninja, `-DGGML_CUDA=ON`, дерево `vendor/omnivoice.cpp/build-cuda`; чужой CMake-кэш отвергает, каталоги сборки не удаляет. Переменные окружения: `CUDA_ARCH` (по умолчанию `86`; принимает `native` или список вида `75-virtual;86-real`), `BUILD_JOBS` (положительное целое), на Windows `VCVARS64` (путь к `vcvars64.bat`).

Скрипт только собирает: проверку бинарников и упаковку не делает. Полная цепочка — у хелпера: `python -m mita.build.build_omnivoice_cpp --cuda --package` кладёт результат в `build/windows-x64/cuda/` вместе с DLL ggml и CUDA runtime, пишет `VERSION.txt` и `SHA256SUMS.txt` (флаги хелпера — в разделе «Сборка Windows из исходников (Vulkan)»).

Linux-ветка CUDA на этой машине не собиралась: синтаксис скриптов проверен, сборка — по зависимостям апстрима. Linux-упаковка не копирует shared-библиотеки: на целевой машине системные `libcudart`/`libcublas`/`libcublasLt` должны быть на пути библиотек, `libcuda.so.1` приходит с драйвера NVIDIA.

## Заметки о сборке

- Vulkan-пакет собирается без CUDA Toolkit. CUDA-пакет — наоборот: ему нужны MSVC (Windows) или gcc (Linux) и CUDA Toolkit; см. «Сборка CUDA».
- Для Vulkan-бэкенда на этапе сборки нужны `shaderc`/`glslc` и `spirv-headers`.
- Windows-Vulkan-бинарники динамически связаны с DLL рантайма MSYS2; в `windows-x64/vulkan/` все нужные DLL уже лежат. CUDA-бинарники собраны MSVC: DLL MSYS2 не нужны, вместо них требуется Visual C++ Redistributable x64. Если распространяете свою пересборку, кладите DLL в тот же каталог, что и бинарники.
- CUDA-пакет `windows-x64/cuda/` занимает ~580.7 MB (553.8 MiB); ~462 MB из них — `cublasLt64_13.dll`, её подгружает `ggml-cuda.dll`.
- Провенанс: форк `lynvael/omnivoice.cpp`, ветка `mita`, коммит `bb78480...` (база апстрима [ServeurpersoCom/omnivoice.cpp](https://github.com/ServeurpersoCom/omnivoice.cpp) `c860954...`, подмодуль ggml `9b044a1...`). При пересборке хелпер пишет точные коммиты, настройки и дату в `VERSION.txt` каталога бэкенда (`windows-x64/vulkan/`, `windows-x64/cuda/`), контрольные суммы — в `SHA256SUMS.txt` того же каталога.
- Лицензии: форк omnivoice.cpp и его апстрим — MIT; DLL рантайма MSYS2 — GPL с GCC Runtime Library Exception.