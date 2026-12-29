# Сборка и выпуск модели

Команды выполняются из корня проекта в Bash после [установки](../README.md). Для каждой новой сборки выберите уникальный `build-id`. Сборки, упомянутые в любой записи релиза, изменять нельзя.

## 1. Собрать модели

Подставьте путь к своему чекпоинту и новый идентификатор:

```bash
checkpoint=artifacts/runs/train/my-run/checkpoint-1200
id=my-run-s1200
dir="artifacts/models/$id"
py=.venv/Scripts/python.exe

bash scripts/rebuild_models.sh --checkpoint "$checkpoint" --build-id "$id"
```

Проверьте план и повторите команду с `--yes`. Для усреднённого адаптера замените `--checkpoint "$checkpoint"` на `--soup "$soup_dir"`. База должна быть доступна локально или в кэше Hugging Face. Логи и отчёт появятся в `artifacts/logs/model_builds/`.

Скрипт создаёт `models/`, `models_compact_pruned/` и `models_gguf/`, копирует [карточку модели](hf/README.md) в корень сборки и записывает хеши в приватный `build.json` со статусом `incomplete`. Обновите карточку **до сборки**: правки в `docs/hf/README.md` не меняют уже собранный релиз.

## 2. Упаковать бинарники

Подготовьте [исходники и инструменты сборки](build/README.md). Для двух пакетов Windows x64:

```bash
"$py" -m mita.build.build_omnivoice_cpp --package "$dir/build/windows-x64/vulkan"
"$py" -m mita.build.build_omnivoice_cpp --cuda --package "$dir/build/windows-x64/cuda"
cp docs/build/README.md "$dir/build/README.md"
```

Упаковщик создаёт `VERSION.txt` и `SHA256SUMS.txt` для каждого пакета. Общий `build/README.md` нужно скопировать вручную.

## 3. Проверить и завершить сборку

```bash
"$py" -m mita.model.build_manifest finalize --build-dir "$dir"
"$py" -m mita.model.build_manifest finalize --build-dir "$dir" --yes
"$py" -m mita.model.build_manifest validate --build-dir "$dir"
```

Первая команда проверяет план, вторая записывает `status: complete`, третья проверяет содержимое по хешам. После пересборки `finalize` допускает новые файлы только под `build/`. Статус `complete` подтверждает комплектность, но не качество модели и не полноту сведений о её происхождении.

## 4. Назначить релиз

Решение принимается вручную: автоматической проверки метрик нет. После проверки качества создайте `artifacts/releases/<release-id>.json` со своими идентификаторами и временем, например:

```json
{
  "schema_version": 1,
  "release_id": "my-release",
  "build_id": "my-run-s1200",
  "created": "2026-12-28T13:25:49+00:00",
  "promotion": "manual",
  "evidence": [],
  "note": ""
}
```

Затем обновите `artifacts/releases/current.json`:

```json
{
  "schema_version": 1,
  "release_id": "my-release",
  "build_id": "my-run-s1200"
}
```

## 5. Проверить план публикации

`bash scripts/publish_hf.sh` проверяет текущую сборку и показывает план без загрузки. Для другой сборки укажите `--build "$id"` или `--release my-release`, но не оба параметра. Перед добавлением `--yes` проверьте целевой репозиторий, права на публикацию и авторизацию Hugging Face.

В репозиторий модели попадают только `models/`, `models_compact_pruned/`, `models_gguf/`, `build/` и `README.md` из выбранной сборки. `build.json` остаётся локально.

Для приватной резервной копии данных есть отдельная команда `bash scripts/publish_data_hf.sh` (без `--yes` только план). При восстановлении перенесите каталоги `data/{raw,dataset,expressive,distil,eval}` в `artifacts/inputs/`, а `data/{omni,omni_v2,piper}` — в `artifacts/derived/`. Манифесты используют локальные пути.
