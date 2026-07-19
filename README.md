# Поиск статей справки Avito

[![CI](https://github.com/cat31415/avito_test/actions/workflows/ci.yml/badge.svg)](https://github.com/cat31415/avito_test/actions/workflows/ci.yml)

Решение ранжирует до 10 `article_id` для каждого пользовательского вопроса.
Готовый файл для отправки — `answer.csv` (в Git не публикуется).

## Результат

Оценка выполнена на пяти grouped-фолдах: близкие запросы целиком попадают в один
фолд, а признаки из разметки для validation строятся только по train-части.

| вариант | grouped OOF MAP@10 |
|---|---:|
| исходный Hybrid + CatBoost + query-kNN | 0.6612 |
| nested LTR + late fusion | 0.7138 |
| + greedy co-occurrence | 0.7158 |
| + исправление признаков и RuBERT-mini-FRIDA | 0.7208 |
| + robust fusion и USER-bge-m3 | 0.7258 |
| + настройка query-kNN и co-occurrence | 0.7287 |
| + официальный FRIDA max-pooling | **0.7326** |

Фолды финального решения: `0.7620 / 0.7492 / 0.6813 / 0.7042 / 0.7660`.
Точное среднее — `0.732557937`.

Это честное локальное сравнение, но не гарантия результата на скрытом тесте:
превосходство над другим submission можно подтвердить только загрузкой нового
`answer.csv` на платформу.

## Что улучшено

Финальный ранжировщик объединяет независимые сигналы:

- BM25, char TF-IDF и multilingual-e5-base;
- query-kNN, popularity prior и E5-прототип статьи;
- CatBoost YetiRank с nested OOF target statistics;
- RuBERT-mini-FRIDA и русскоязычный USER-bge-m3 как дополнительные dense-ranks;
- официальный FRIDA в float32 с отдельными `search_query`/`search_document`
  prompt-режимами и max-pooling по перекрывающимся окнам статьи;
- гейт новизны, который ослабляет supervised-сигналы на новых темах;
- leakage-safe совместную встречаемость статей в последовательном post-ranking.

Все неоднородные значения сначала переводятся в ранги и только затем участвуют
в late fusion. Prior, prototype, kNN и co-occurrence для обучающей строки считаются
без её validation-группы.

В ходе проверки также исправлена регрессия: экспериментальная обработка текста
перезаписывала сохранённые `total_chunk_chars`, `max_chunk_chars` и `title_chars`.
Отдельный тест теперь не позволяет снова затереть retrieval-признаки.

## Запуск

Исходные файлы задания не публикуются в Git. После клонирования положите
выданные организаторами `articles.f`, `calibration.f` и `test.f` в каталог
`data/`. Одна команда устанавливает зависимости и строит все производные
признаки, локальные dense-эмбеддинги и итоговый файл:

```bash
# Полная сборка с нуля. На CPU официальный FRIDA считается долго, но сохраняет
# checkpoint и продолжает прерванный запуск.
uv sync --frozen && uv run python -m scripts.build_all --device cpu
```

CPU используется намеренно: это канонический режим, в котором получен эталонный
SHA-256. `--device auto` и `--device cuda` доступны для экспериментов, но иной
порядок floating-point ties может не пройти строгую проверку хэша.

Финальный шаг атомарно записывает `answer.csv` и проверяет SHA-256
эталонного результата. Если код или зависимость меняет прогнозы, сборка
завершается с ошибкой, а существующий `answer.csv` остаётся нетронутым.

План можно проверить без запуска тяжёлых моделей:

```bash
uv run python -m scripts.build_all --dry-run
```

После полной сборки отдельные быстрые команды доступны для повторной оценки и
генерации:

```bash
# Проверить grouped OOF (обучает пять моделей)
uv run python -m src.run_improved --evaluate

# Переобучить на всех размеченных запросах и создать answer.csv
uv run python -m src.run_improved --out answer.csv

# Проверить формат ответа и защитные тесты
uv run python -m unittest discover -s tests -v

# Проверить стиль без изменения файлов
uvx ruff@0.15.22 check src scripts tests
uvx ruff@0.15.22 format --check src scripts tests
```

То же создание ответа доступно через `uv run python main.py`.

`data/processed/`, `models/`, `outputs/` и `answer.csv` не входят в публичный
репозиторий. Перед коммитом хук запускает `scripts/check_public_repo.py`: он
не пропускает исходные данные, производные test/calibration-артефакты, веса и
выводы ноутбуков. Исследовательские ноутбуки публикуются только с очищенными
output-ячейками.

Хук нужно один раз включить после клонирования:

```bash
git config core.hooksPath .githooks
```

## Dense-модели и устойчивость

Основная E5-модель устанавливается локально:

```bash
uv run python scripts/install_models.py
uv run python scripts/install_models.py --check
```

Дополнительные артефакты при необходимости пересоздаются командами:

```bash
uv run python scripts/build_extra_dense.py
uv run python scripts/build_user_bge_dense.py
uv run python -m scripts.build_frida_official_dense --device cpu --batch-size 1
```

Скрипт USER-bge-m3 сортирует тексты по длине, использует небольшой batch и пишет
checkpoint. Общий ONNX-encoder ограничивает число CPU-потоков, проверяет нормы
эмбеддингов и умеет продолжать прерванный расчёт. Для более тяжёлого Qwen3 batch
принудительно равен 1: прежний batch 16 создавал примерно 2 ГБ RSS на один запуск
и при заполненном swap мог заморозить систему.

Официальный FRIDA-скрипт также сортирует тексты по длине, удаляет точные дубликаты,
проверяет доступную память и нормы эмбеддингов и сохраняет checkpoint каждые 128
текстов. На CPU безопасный batch равен 1; повторный запуск продолжает расчёт с
последней контрольной точки. Вес FRIDA `0.255` и co-occurrence `0.25` выбраны по
leakage-safe grouped OOF; полный sweep воспроизводится так:

```bash
uv run python -m scripts.evaluate_frida_official_fusion \
  --weights 0.22,0.24,0.255,0.27,0.30 \
  --cooccurrence-weights 0.15,0.20,0.25,0.30,0.35
```

Весовые файлы лежат в `models/`, исключены из Git и не обращаются к внешним API
во время ранжирования пользовательских запросов.

## Open-source модели

- [`intfloat/multilingual-e5-base`](https://huggingface.co/intfloat/multilingual-e5-base)
  для базового dense retrieval и query-прототипов;
- [`sergeyzh/rubert-mini-frida`](https://huggingface.co/sergeyzh/rubert-mini-frida)
  как компактный дополнительный retriever;
- [`skatzR/USER-BGE-M3-ONNX-INT8`](https://huggingface.co/skatzR/USER-BGE-M3-ONNX-INT8)
  как независимый русскоязычный dense-сигнал;
- [`ai-forever/FRIDA`](https://huggingface.co/ai-forever/FRIDA) в float32
  как финальный семантический retriever.

`scripts/build_qwen3_dense.py` оставлен как воспроизводимый эксперимент, но его
ранги не входят в финальный ансамбль.

Все загрузки закреплены на конкретных Hugging Face commit SHA, поэтому новая
сборка не подхватит незаметно обновившиеся веса или tokenizer-файлы.
