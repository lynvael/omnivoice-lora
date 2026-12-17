# build/: запуск и сборка

Пропатченные бинарники [ServeurpersoCom/omnivoice.cpp](https://github.com/ServeurpersoCom/omnivoice.cpp) для русской озвучки Миты и инструкции по сборке из исходников. Модели лежат рядом: `models_gguf/` (GGUF для этих бинарников) и `models_compact*/` (HF-формат для Python).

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
│   ├── VERSION.txt            версия и коммит исходников
│   └── SHA256SUMS.txt         контрольные суммы файлов
└── README.md
```

Патч `omnivoice.cpp-mita-decode-only.patch` и скрипты проекта (`scripts/setup.sh`, `scripts/cmake_omivoice_lora.bash`, `scripts/publish_hf.sh`) живут в [репозитории GitHub](https://github.com/lynvael/omnivoice-lora); в папке `build/` их нет.

Источник: форк-коммит `c86095415d1b5d7983f8892799e0992a9dbce5e9` (подмодуль ggml `9b044a1dabb929ba14444fab3fdff5ddebe067ee`) плюс патч ниже. Бэкенд: Vulkan.

### Что делают бинарники

- `omnivoice-tts.exe`: текст из stdin (UTF-8) → WAV 24 кГц моно. Нормализует пик выхода к 0.5.
- `tts-server.exe`: HTTP-сервер, `POST /v1/audio/speech`; поля запроса `input`, `language`, `instructions`, `seed`, `response_format` (`wav` или `pcm`). Пик не нормализует.
- `omnivoice-codec.exe`: кодирует WAV в RVQ-коды и обратно. С нашим decode-only токенизатором кодирование отключено (чистая ошибка: весов энкодера нет), декодирование работает.
- `quantize.exe`: перевыпускает базовый GGUF в Q8_0/Q4_K_M. Архитектуру `omnivoice-tokenizer` по-настоящему не кванризует, не тратьте на неё время.

### Требования к машине (Windows)

- Windows x64.
- Vulkan-рантайм: `vulkan-1.dll` приходит с драйвером видеокарты (NVIDIA, AMD или Intel). Без драйвера бинарники не запустятся.
- DLL рантайма MSYS2 уже лежат в `windows-x64/`, ничего доустанавливать не нужно.

## Патч

Патч `scripts/patches/omnivoice.cpp-mita-decode-only.patch` (репозиторий GitHub) применяется к закреплённому коммиту и меняет три вещи:

1. `src/voice-design.h`: `"mita"` добавляется в белый список instruct-тегов. Тег проходит как есть, в конфликтные категории не входит. Это C++-эквивалент питоновского `vd._INSTRUCT_ALL_VALID |= {"mita"}`.
2. `src/pipeline-codec.{h,cpp}`: загрузка decode-only токенизатора GGUF. Ключ `omnivoice.tokenizer.decode_only = true` отключает encoder-часть (fc, DAC-энкодер, semantic-энкодер, HuBERT); грузятся только RVQ + fc2 + декодер. `pipeline_codec_encode()` вместо обращения к пустым весам отдаёт понятную ошибку.
3. Стандартный путь не тронут: полный токенизатор GGUF без этого флага грузится ровно как раньше.

Без патча обычный omnivoice.cpp отвергает `instruct "mita"` и не может загрузить decode-only токенизатор GGUF.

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

Описание моделей, варианты квантизации и оценка качества: `README.md` в корне репозитория.

## Сборка Windows из исходников

Нужен MSYS2 (окружение UCRT64). Пакеты ставятся один раз:

```
"C:/msys64/usr/bin/pacman.exe" -S --needed --noconfirm mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja mingw-w64-ucrt-x86_64-shaderc mingw-w64-ucrt-x86_64-spirv-headers mingw-w64-ucrt-x86_64-vulkan-headers mingw-w64-ucrt-x86_64-vulkan-loader
```

`git` из Git for Windows должен быть в PATH. Пакет `shaderc` даёт `glslc`, он нужен для компиляции Vulkan-шейдеров.

Дальше в UCRT64-шерлу:

```
git clone --recurse-submodules https://github.com/ServeurpersoCom/omnivoice.cpp.git
cd omnivoice.cpp
git checkout c86095415d1b5d7983f8892799e0992a9dbce5e9
git submodule update --init --recursive
git apply <путь-к-репозиторию>/scripts/patches/omnivoice.cpp-mita-decode-only.patch
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DCMAKE_C_COMPILER=C:/msys64/ucrt64/bin/gcc.exe -DCMAKE_CXX_COMPILER=C:/msys64/ucrt64/bin/g++.exe -DCMAKE_PREFIX_PATH=C:/msys64/ucrt64
cmake --build build -j 16
```

`<путь-к-репозиторию>` — локальный клон этого проекта: патч лежит в `scripts/patches/` репозитория GitHub, в HF-папке `build/` его нет. Результат: `build/omnivoice-tts.exe`, `build/tts-server.exe`, `build/omnivoice-codec.exe`, `build/quantize.exe`.

Готовый вариант ручной пересборки: `scripts/cmake_omivoice_lora.bash` (есть только в репозитории GitHub). Запуск из корня репозитория:

```
bash scripts/cmake_omivoice_lora.bash
```

Скрипт повторяет команды выше: настраивает и собирает `vendor/omnivoice.cpp` с теми же флагами (Ninja, Vulkan, MSYS2 gcc). Работает в Git Bash / MSYS2 на Windows; пути в нём MSYS2-шные, для Linux-сборки не годится. Клонированием и патчем он не занимается: предполагает, что дерево `vendor/omnivoice.cpp` уже на месте и пропатчено.

Кроссплатформенный хелпер (поддерживает Windows и Linux): `python -m mita.build.build_omnivoice_cpp --package`. Он сам клонирует форк к закреплённому коммиту, применяет патч из `scripts/patches/`, собирает и проверяет бинарники через `--help`; `--package` дополнительно укладывает результат в `build/windows-x64/`.

## Сборка Linux (Ubuntu/Debian 22.04/24.04)

Проверена сборка Windows; команды Linux следуют зависимостям апстрима (ggml/omnivoice.cpp) и на этой машине не выполнялись.

```
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build git libvulkan-dev spirv-headers glslc
sudo apt-get install -y vulkan-tools   # необязательно: vulkaninfo для проверки драйвера
```

Пакет `glslc` есть в Ubuntu 24.04; в 22.04 его нет, там собирайте shaderc из исходников или берите более свежий дистрибутив.

```
git clone --recurse-submodules https://github.com/ServeurpersoCom/omnivoice.cpp.git
cd omnivoice.cpp
git checkout c86095415d1b5d7983f8892799e0992a9dbce5e9
git submodule update --init --recursive
git apply <путь-к-репозиторию>/scripts/patches/omnivoice.cpp-mita-decode-only.patch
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
- Провенанс: форк-коммит `c860954...`, ggml `9b044a1...`, патч `scripts/patches/omnivoice.cpp-mita-decode-only.patch`. Версия и контрольные суммы в `windows-x64/VERSION.txt` и `SHA256SUMS.txt`.
- Лицензии: omnivoice.cpp и наш патч MIT; DLL рантайма MSYS2 GPL с GCC Runtime Library Exception.