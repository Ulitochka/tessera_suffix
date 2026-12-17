# Tessera High-M Suffix Drafting: установка и воспроизведение file_edit

## Цель

Воспроизвести эксперимент PR #2848 на оригинальном корпусе редактирования файлов, затем оценить вклад DFlash2, длины suffix и переиспользования предыдущих генераций.

Источники для проверки: [PR #2848](https://github.com/kindlingai/tessera/pull/2848), [diff](https://github.com/kindlingai/tessera/pull/2848/files), [репозиторий](https://github.com/kindlingai/tessera).

## Выделенный модуль и проверка acceptance

В [`high_m_suffix`](high_m_suffix/Cargo.toml) вынесен Rust-контроллер из коммита PR `3f3d673ae6ecb641934d0d677e32a1f77879c87d`, лицензия MIT. Он принимает историю токенов и оценки стоимости проверки, умеет обходить DFlash либо дописывать токены к его предложению и адаптируется по длине принятого префикса. Для автономного использования доступны фиксированная модель стоимости и верификатор Dirac. При подключении к Tessera контроллер получает адаптивную стоимость и confidence из оригинального `SpecLen`. [Исходный код PR](https://github.com/kindlingai/tessera/pull/2848/files)

```bash
cargo test --manifest-path high_m_suffix/Cargo.toml --release --locked

git clone https://github.com/kindlingai/tessera.git tessera-pr2848
git -C tessera-pr2848 fetch origin refs/pull/2848/head
git -C tessera-pr2848 checkout --detach 3f3d673ae6ecb641934d0d677e32a1f77879c87d
python3 high_m_suffix/attach_tessera.py tessera-pr2848
(
  cd tessera-pr2848
  TESSERA_BACKEND=cpu cargo nextest run --locked -p tessera-speculate-cases \
    --test dflash_skip_test -E 'test(=dflash_suffix_stitch)'
)
```

На macOS ARM прошли 11 автономных тестов, 33 теста пакетов `tessera-speculate-core` и `tessera-speculate-tree` и авторский `dflash_suffix_stitch` с подключённым модулем. В расширенном прогоне `tessera-speculate` и `dflash_skip_test` прошли 15 из 20 тестов. Пять завершились при инициализации GPU с `no Metal device`.

На тестовой CPU-модели из `check_high_m_e2e` оригинальный повторяющийся вход дал одинаковые 120 выходных токенов в обоих режимах. При `suffix_max=15` движок принял 110 токенов за 9 раундов (12,22 за раунд), при `suffix_max=128` — 114 за 5 (22,80 за раунд). Для повторного замера примените `git -C tessera-pr2848 apply "$PWD/high_m_suffix/toy_acceptance.patch"` и добавьте `--success-output immediate` к команде `cargo nextest` выше. Это результат тестового сценария `check_high_m_e2e`.

### Парный прогон на `file_edit`

Авторы сравнивали DFlash2 с `suffix_max=15` и `128` в последовательности A1 → B1 → B2 → A2. При `T=0.8`, `C=1` опубликованы **13,21 → 31,65** принятого токена за раунд. В таблице это общее число принятых токенов DFlash2 и суффиксного поиска, делённое на число раундов верификации. [Таблица авторов PR](https://github.com/kindlingai/tessera/pull/2848)

Точные запросы `file_edit`, их seed и ревизии весов целевой модели и DFlash2 в открытых материалах PR не найдены. Ревизия `1ef0ec11c` из GPU-отчёта также не разрешается публичным GitHub API. GPU-результаты пока не воспроизведены. Разделы ниже сохраняют предварительный план; подтверждённые команды модуля и метрики приведены здесь.

Для прогона с исходными запросами соберите CUDA-версию подключённой Tessera (`cargo build --release --locked -p tessera-cli --features cuda`). Подготовьте два идентично настроенных экземпляра с исходными весами, `--draft` для DFlash2, `--kv-dtype fp8`, `--kv-store off` и `--shape spec:gumbel_coupled=1`. У экземпляра A установите `--shape spec:suffix_max=15`, у B — `--shape spec:suffix_max=128`. Сверьте фактические `cached_tokens` и другие параметры с PR. Перед замерами прогрейте оба экземпляра.

Передайте в `bench_abba.py` JSON-массив групп. Каждая группа содержит исходные запросы для одного значения температуры и одного уровня параллелизма. В запросах `/v1/completions` задайте `model`, `prompt` (текст после шаблона или исходный массив ID), `seed`, `temperature` и `max_tokens`. Сохраните все параметры семплирования из исходных запросов.

```bash
python3 high_m_suffix/bench_abba.py file_edit_requests.json \
  --legacy http://127.0.0.1:8001 --high-m http://127.0.0.1:8002 \
  > file_edit_abba.json
```

Скрипт сохраняет счётчики Tessera по запросам и сторонам ABBA, `accepted / steps` и `accepted / drafted`. Совпадение вывода проверяется по декодированному тексту, числу токенов и причине остановки. Для побитового сравнения ID токенов, которое авторы сделали отдельно, нужен трейс уровня движка.

## 1. Окружение и установка

Предполагается Ubuntu/Linux с NVIDIA CUDA.

```bash
nvidia-smi
nvcc --version
uname -m
sudo apt update
sudo apt install -y build-essential pkg-config libssl-dev clang cmake git curl ripgrep jq python3 python3-venv
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"
git clone https://github.com/kindlingai/tessera.git
cd tessera
git checkout e2b7d39
git submodule update --init --recursive
```

Предварительно указанные ревизии (проверить через `git show`):

| Ревизия | Назначение |
|---|---|
| `24ee9775a` | Исходная main |
| `3f3d673ae` | Реализация PR |
| `1ef0ec11c` / `f6e4e40c5` | Парный GPU-бенчмарк |
| `e2b7d39` | Merge-коммит |

Альтернатива — готовый бинарник. Перед запуском проверить содержимое установщика; версия может отличаться от PR.

```bash
curl -LsSf https://tessera.kindlingai.dev/install -o /tmp/tessera-install.sh
less /tmp/tessera-install.sh
# После проверки:
sh /tmp/tessera-install.sh
tessera --version
tessera --help
```

## 2. Поиск оригинального корпуса и benchmark harness

```bash
git grep -n 'file_edit'
rg -n -i 'file_edit|file.edit|refactor|rewrite' .
find . -type f \( -iname '*bench*' -o -iname '*prompt*' -o -iname '*corpus*' -o -iname '*file_edit*' \) | sort
rg -n 'suffix_max|gumbel_coupled|cached_tokens|ABBA' .
rg -n -i 'qwen4.*35b|dflash2|mxfp8' .
cargo metadata --no-deps --format-version 1 | jq -r '.packages[].targets[] | select(.kind[] == "bin") | .name' | sort -u
```

Проверить `fixtures/`, `tools/`, `examples/recipes/`, `engine/speculate/core/`, `engine/speculate/cases/`, если эти каталоги существуют. Зафиксировать путь и хеш корпуса, точный prompt template, модель, ревизию весов, токенизатор и команду запуска.

## 3. Проверка корректности

Предварительные команды из предыдущего разбора; сверить имена пакетов с `cargo metadata`.

```bash
cargo install cargo-nextest --locked
cargo nextest run -p tessera-speculate-core -p tessera-speculate-tree
cargo nextest run -p tessera-speculate --lib
cargo nextest run -p tessera-speculate-cases --test dflash_skip_test
```

## 4. Конфигурация исходного эксперимента

| Параметр | Значение для сверки |
|---|---|
| GPU | NVIDIA GB10 |
| Модель | Qwen4-35B-A3B |
| Веса | MXFP8 |
| Драфтер | DFlash2 |
| KV cache | FP8 |
| Cached tokens | 0 |
| Нагрузка | file_edit |
| Suffix max | 15 / 128 |
| Temperature | 0, 0.6, 0.7, 0.8, 1.0 |
| Concurrency | 1, 2, 4 |
| Порядок | ABBA |

ABBA: A1 (15), B1 (128), B2 (128), A2 (15). Использовать одинаковые промпты, seed, sampling settings и лимиты генерации. Отдельно фиксировать прогрев и время prefill.

### Опубликованные результаты PR

| Temperature | Concurrency | Suffix 15, tok/s | Suffix 128, tok/s | Прирост |
|---:|---:|---:|---:|---:|
| 0.0 | 1 | 370.0 | 467.2 | 26.3% |
| 0.7 | 1 | 361.2 | 552.6 | 53.0% |
| 0.7 | 4 | 588.8 | 786.2 | 33.5% |
| 0.8 | 1 | 361.2 | 633.2 | 75.3% |
| 1.0 | 1 | 362.4 | 635.7 | 75.4% |

## 5. Расширенная матрица экспериментов

| ID | DFlash2 | Suffix max | Источник |
|---|---|---|---|
| A | Нет | OFF | Baseline |
| B | Да | OFF | DFlash2 |
| C | Нет | 15 | Local Suffix |
| D | Нет | 128 | Local Suffix |
| E | Да | 15 | Hybrid Legacy |
| F | Да | 128 | Hybrid High-M |
| G | Нет | 128 | Cross-Rollout Suffix |
| H | Да | 128 | DFlash2 + Cross-Rollout |

G/H могут потребовать модификации движка. Не считать их готовыми режимами CLI.

## 6. Проверка переиспользования предыдущих генераций

На оригинальном file_edit получить 32 ответа с разными seed. Сравнить поиск только в промпте, только в текущей генерации, только в предыдущих генерациях и во всех источниках вместе. Исключить будущие токены из индекса; при параллельной генерации использовать только уже полученные токены. Для оценки добавочной пользы истории сравнить общий индекс с prompt-only при одинаковом лимите черновика.

Предлагаемая сетка (не конфигурация Tessera):

```yaml
group_size: [1, 4, 8, 16, 32, 64]
temperature: [0.6, 0.8, 1.0]
suffix_max: [15, 32, 64, 128, 160]
needle_size: [4, 8, 16, 32]
concurrency: [1, 4, 8, 16, 32]
repeats: 5
```

Сначала выполнить offline replay на CPU: искать продолжение по последним токенам и измерять длину совпавшего префикса с фактическим ответом. Это оценка повторяемости, а не реальной скорости или acceptance при стохастической верификации. Затем провести GPU-тест с корректной lossless target verification.

Метрики: aggregate output tok/s, время всей группы, TTFT, TPOT, длина и доля принятых черновиков, lookup latency, RAM, VRAM, число предложенных и принятых токенов. Сохранять сырые результаты каждого запуска и параметры окружения.

## 7. Блокеры перед запуском

- Подтвердить доступность PR и ревизий.
- Найти оригинальный корпус file_edit и точные веса модели/DFlash2.
- Установить официальную команду сборки CUDA-бинарника и benchmark harness.
- Проверить поддержку отключения каждого драфтера и общего suffix-индекса.
- Только после этого написать исполняемый `run_benchmark.sh` с реальными CLI-параметрами.

GPU-бенчмарк в этом проекте пока не запускался. Таблица выше содержит результаты авторов PR. Для оценки reasoning и RL rollout generation нужны отдельные нагрузки.
