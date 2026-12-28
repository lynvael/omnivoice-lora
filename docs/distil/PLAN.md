# План: дистилляция голоса Миты в Piper (s3-pro → Piper/VITS)

**Статус:** план и зафиксированные решения; работы по дистилляции **приостановлены** до
финального релиза GPU-модели по [ADR-0003](../adr/0003-artifact-layout.md), данные и прогоны
сохранены и не удаляются. Скрипты пайплайна реализованы: `mita/distil/build_piper_dataset.py`,
`mita/distil/train_piper.py`, `mita/distil/generate_phrases.py` (покрыты офлайн-тестами
`tests/test_distil_piper.py`, `tests/test_distil_generate_phrases.py`), также готовы
teacher-пилот и `mita/distil/prepare_data.py` (см. ниже).

**Обновление (2026-12-28):** пути артефактов ниже переведены на раскладку `artifacts/`.

## 1. Цель и текущий статус

**Цель.** Дистиллировать голос Миты из teacher-модели `fish-audio/s3-pro` (через RouterAI)
в быструю CPU-модель Piper (VITS). После успешного smoke — сравнить с Kokoro-82M как
challenger.

**Уже готово (факты):**

- `mita/distil/prepare_data.py` — сбор teacher-данных: Chisa PASS, 28 тестов
  (`tests/test_distil_prepare.py`). Только stdlib; запуск
  `.venv/Scripts/python.exe -m mita.distil.prepare_data`.
- `mita/distil/fish_routerai_probe.py` — пробный клиент TTS API с оценкой стоимости
  (модуль `python -m mita.distil.fish_routerai_probe`).
- Пилотный датасет: 100 уникальных фраз из `artifacts/inputs/raw/finetune/manifest_train.jsonl`
  (seed 42, eval исключён), 5 дублей, `fish-audio/s3-pro`, voice
  `aea35143103e4d91b403460d4790b814`:
  - 500/500 mp3, 0 ошибок; 13,6 мин аудио; 13,0 МБ; **28,90 ₽**.
  - `artifacts/inputs/distil/texts/phrases.jsonl` — фразы (`phrase_id`, `source_id`, `text`, ...).
  - `artifacts/inputs/distil/audio/fish-audio_s3-pro/pNNN_TT.mp3` — клипы.
  - `artifacts/inputs/distil/manifests/teacher_audio.jsonl` (+ `failures.jsonl`, `summary.json`).
- Конфиг API провайдер-агностичный: `.env` (`API_KEY`, `API_BASE`), env или CLI
  (`--api-key`, `--api-base`); ключ не печатается и не пишется в артефакты. Модель/голос
  — параметры, не зашиты в логику.

**Ограничение пилота.** 13,6 мин и 100 уникальных текстов — smoke-масштаб, не финальное
качество. Ориентиры Piper: 0,9–4 ч аудио → ~2000 эпох, 10–15 ч → 650–850 эпох. 100
уникальных текстов плохи для обобщения; корпус текстов надо расширять.

## 2. Пул тегов s3-pro (обязательный раздел)

**Что поддерживает s3-pro.** Scoped paired tags в поле `input` запроса:
`<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`, `<forceful>`.
Синтаксис: `<whisper>текст</whisper>`; RouterAI их пропускает. Также доступны
`[bracket]` directions (`[whispers sweetly]`) и `<|speaker:N|>` (для одного голоса не
нужен). Сейчас 7 тегов проверены только в демо `tmp/s3pro_tags/` (7 файлов, по одному
на тег; исторический путь до переноса артефактов в `artifacts/`, файлы в репозиторий не
входят) — это **не** обучающие данные.

**Решение.** Все 7 scoped-тегов входят в пул обучения. Для каждого тега нужны примеры в
обучающем корпусе; нейтральные фразы остаются основой.

**Покрытие:**

| Этап | Фраз на тег | Дублей | Клипов на тег | Итого по 7 тегам |
| ---- | ----------- | ------ | ------------- | ---------------- |
| Smoke-проверка пайплайна | 5–10 | 3–5 | 15–50 | 105–350 |
| Расширенный корпус | 50 | 3–5 | 150–250 | 1050–1750 |

Нейтральный пул (без тегов) добавляется отдельно и остаётся основным по объёму.
Целевой баланс в отчёте: число фраз/дублей/секунд и распределение тегов; тег без
примеров или с единичными примерами — провал гейта покрытия.

**Как теги попадают в данные:**

- `phrases.jsonl` / manifest: `raw_text` (с тегами, уходит в teacher `input`),
  `text_clean` (без тегов, для Piper-транскрипта), `tags` (список), `tagged`
  (bool) / `tag_source` (откуда взят тег).
- Валидация: допустимый набор тегов (только 7 выше), парные скобки
  `<tag>...</tag>`, без вложенности и пересечений, `text_clean` непустой и не совпадает
  с `raw_text` при наличии тега. Неизвестный тег/незакрытая пара — ошибка до сети.
- Дедупликация и split: ключ фразы для split — нормализованный `text_clean`, чтобы
  один и тот же текст в разных тегах не попал в train и eval одновременно. Для train
  допустимы варианты одного `text_clean` с разными тегами (это разные просодические
  примеры); eval-фразы (20 шт.) исключаются по `text_clean` независимо от тегов.
- Teacher-аудио генерируется с тегами (`raw_text`). Для Piper в `metadata.csv` идёт
  только `text_clean` — иначе espeak озвучит слово «whisper». В пилоте теги — это
  teacher-side контроль просодии, а **не** input-токены Piper.
- **Phase tags-control (будущее):** если понадобится управление тегами в самом Piper,
  рассмотреть custom phoneme prefix tokens / `--data.phoneme_type` + `phonemes_path` /
  обёртку инференса. Не обещать стандартный тег-контроль Piper без проверки; решение —
  после smoke.

**Права.** Голос взят из публичной библиотеки Fish (community upload, права
неизвестны): только личное использование, веса и датасет не публиковать. Теги s3-pro
работают только через teacher; student-модель не получает их как вход.

**Проверка:** теги не ломают `text_clean`; дедуп/сплит идут по фразе; eval (20 фраз) не
попадает в train; в отчёте — покрытие и баланс тегов; в Piper-транскрипте нет
`<...>`-тегов.

## 3. Пайплайн `mita/distil`

- **`build_piper_dataset.py`**: читает manifest → mp3 в WAV mono 16-bit 22 050 Гц →
  `metadata.csv` (`clip_id.wav|text_clean`) → split по фразе (не по клипу) ~90/10.
  Хранит tag-метаданные и `raw_text`; проверки целостности (sha256, наличие аудио,
  длительности) и утечек eval.
- **`train_piper.py`**: отдельный venv `vendor/piper` с torch/lightning/piper_tts
  (не ставить torch в `.venv`). Warmstart из medium checkpoint. Запуск
  `piper_tts.train fit` с `--data.csv_path`, `--data.audio_dir`,
  `--model.sample_rate 22050`, `--data.espeak_voice ru`, `--trainer.max_epochs`.
  Логи/чекпоинты в `artifacts/runs/distil_piper/...`, поддержка resume.
- **Export и eval**: экспорт ONNX + config; WER через `mita/eval/wer.py`, speaker
  similarity (`sim_best`) против референсов/teacher, слепое A/B-прослушивание, RTF на
  Ryzen 7 5700G. Сравнение с teacher `s3-pro` и текущим OmniVoice.
- **Масштабирование**: до ~2,5 тыс. уникальных реплик Миты из `artifacts/inputs/raw/manifest.jsonl`
  плюс внешний/сгенерированный русский текст; цель 1–4 ч teacher-аудио. Оценка
  стоимости: ~60 ₽ на 1000 фраз за один проход; ~300 ₽ на 1000 фраз × 5 дублей
  (~5000 клипов). RouterAI считает
  UTF-8 байты, а не символы (факт: 500 клипов / 13,6 мин = 28,90 ₽). Реальные 612
  клипов Миты как identity anchor — отдельный эксперимент, не смешивать с пилотом.
- **Kokoro-82M / `zaakirio/kokoro-ru`**: challenger после Piper smoke; 3 фиксированных
  голоса, лицензия openrail, fine-tune сложнее — отдельная оценка после первых
  результатов Piper.

## 4. Гейты и риски

**Гейты:**

- 20/20 eval-фраз проходят; WER — право вето (порог фиксируется до обучения).
- Speaker SIM против референсов и teacher, `sim_best`; слепое A/B.
- CPU RTF на Ryzen 7 5700G (методика замера фиксирована).
- Целостность данных: sha256, split по фразе, нет утечек eval.
- Покрытие всех 7 scoped-тегов в train; теги отсутствуют в Piper-транскрипте.
- `text_clean` валиден и не содержит тегов.

**Риски:**

- 100 текстов / 13,6 мин — мало для обобщения; модель переобучится на фразы.
- Теги в Piper-тексте сломают произношение → жёсткая очистка в сборке датасета.
- Голос из community library: неясные права → личное использование, без публикации.
- Биллинг RouterAI по UTF-8 байтам: теги увеличивают байты и стоимость.
- CPU-бенчмарк зависит от обёртки и числа потоков; фиксировать методику.

## 5. Следующие шаги (чеклист)

Исходный план; скрипты сборки датасета и запуска обучения уже реализованы в `mita/distil/`, работы приостановлены по ADR-0003.

- [ ] Расширить `prepare_data` и схему manifest для пула тегов: все 7 тегов,
      `raw_text` / `text_clean` / `tags`, валидация и отчёт покрытия.
- [ ] `build_piper_dataset.py`: WAV 22 050 Гц, `metadata.csv` с `text_clean`,
      split по фразе, проверки целостности и утечек.
- [ ] `train_piper.py` в `vendor/piper` + smoke-обучение на пилоте.
- [ ] Export ONNX + config; прогнать eval-гейты.
- [ ] Расширить текстовый/аудио-корпус с покрытием тегов (50 фраз × 3–5 дублей на тег).
- [ ] Решение по tags-control: custom phoneme tokens в Piper или отказ от тегов на
      стороне student.
- [ ] Решение по Kokoro challenger после Piper smoke.
