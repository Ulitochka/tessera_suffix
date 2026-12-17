# Tessera High-M Suffix в vLLM v0.35.0

Клон находится в `vllm/`, локальная ветка `tessera-suffix-v0.35.0`, база `4cc0dd4cb95e7cbe783e2532778520cfda95b914` (стабильный тег `v0.35.0`). Режим включается через `method: "tessera_suffix"`. [Релиз vLLM](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)

## Интеграция

- Планировщик передаёт подтверждённые токены и счётчики последней верификации через C ABI к существующему `SuffixState` из `high_m_suffix`. Native-состояние хранится по ID запроса и освобождается при завершении, отмене, вытеснении и остановке планировщика.
- Используется ветка `SuffixState::extend` с пустым базовым черновиком. Она сохраняет поиск по суффиксу, правила коротких проб, рост high-M, EMA и снижение длины после отклонения. Поиск идёт по промпту и уже сгенерированным токенам текущего запроса. Воспроизведение гибрида Tessera с DFlash2 и моделью стоимости `SpecLen` требует отдельной интеграции.
- Воркер MRV2 получает фактические ID и ширину черновика из планировщика. Для CUDA используется существующий неблокирующий перенос на устройство. Токены проверяет штатный rejection sampler vLLM с `rejection_sample_method="standard"`. Метрики записывает сам vLLM.
- Требуется синхронное планирование и `pipeline_parallel_size=1`. Режим сам выбирает синхронное планирование, если настройка не задана. Размер предложения выбирает Tessera, поэтому `enable_adaptive_verification` не используется. Штатный `method="suffix"` по-прежнему доступен. [Суффиксный drafter vLLM](https://docs.vllm.ai/en/v0.35.0/features/speculative_decoding/suffix/)

## Офлайн-бенчмарк GSM8K на Linux с CUDA

`install_benchmark_deps.sh` устанавливает `requirements-dev.in` напрямую через `uv` из каталога `suffix_decoding`. Локальный `./vllm` подключается в editable-режиме с готовыми CUDA-расширениями v0.35.0 для той же ревизии и PyTorch CUDA 13.2. В конце скрипт проверяет путь импорта vLLM, регистрацию `tessera_suffix` и загрузку CUDA-расширения. [Установка vLLM с готовыми расширениями](https://docs.vllm.ai/en/v0.35.0/getting_started/installation/gpu/#python-only-build), [индекс wheel v0.35.0 для CUDA 13.2](https://wheels.vllm.ai/0.35.0/cu132/vllm/)

[Ноутбук Colab](../notebooks/run.ipynb) вызывает скрипты напрямую через `!sh`. Для первого сравнения бенчмарк берёт первые 100 вопросов GSM8K test в каждом режиме.

В [первом прогоне на L4](gsm8k/20261216T095453Z-2H36s9/summary.md) DFlash после захвата CUDA-графов получил 0,15 ГиБ KV-кэша при необходимых 0,64 ГиБ. Для следующего сравнения во всех режимах ячейка Colab использует `--gpu-memory-utilization 0.95`. Запуск DFlash с этим лимитом ещё предстоит проверить. [Параметры памяти vLLM](https://docs.vllm.ai/en/v0.35.0/configuration/engine_args/#-gpu-memory-utilization-device-memory-utilization)

Установщик добавляет Rust и Cargo для сборки библиотеки Tessera. В сессии с уже установленным vLLM достаточно выполнить `sh install_benchmark_deps.sh --rust-only`. Бенчмарк находит Cargo в `PATH` и в `${CARGO_HOME:-$HOME/.cargo}/bin`, поэтому отдельная ячейка Colab может собрать библиотеку сразу после установки. [Установка Rust через rustup](https://rust-lang.org/tools/install/)

```bash
uv venv --seed --python 3.12
./install_benchmark_deps.sh
.venv/bin/vllm download-kernels
./download_benchmark_assets.sh
./benchmark_gsm8k.sh --limit 16 --local-only
./benchmark_gsm8k.sh --local-only
```

`benchmark_gsm8k.sh` обходит JSON-файлы из [`configs/gsm8k`](../configs/gsm8k) по порядку имён и запускает `benchmark_gsm8k.py` один раз на файл. Для своей подборки передайте `--config-dir`, а для одного режима укажите конкретный файл.

Во всех четырёх JSON-конфигах `max_num_seqs` задан как 16. Флаг `--max-num-seqs` переопределяет это значение для всего прогона.

Ход каждого запуска виден в Colab и сохраняется в `01.log`, `02.log` и далее. Бенчмарк показывает прогресс токенизации GSM8K, а vLLM показывает прогресс чтения весов и обработки запросов. Бенчмарк отдельно выводит время до готовности движка, начало прогрева, длительность генерации и скорость в выходных токенах в секунду.

Во время работы лаунчер записывает накопленный вывод в лог примерно раз в пять секунд и закрывает файл после каждой записи, чтобы Drive мог подхватить обновление. Если инициализация vLLM длится больше двух минут, бенчмарк один раз выводит стек Python-потоков и продолжает ждать движок.

Бенчмарк запускает CUDA-воркеры vLLM через `spawn`, чтобы каждый воркер инициализировал CUDA в отдельном интерпретаторе. [Многопроцессность vLLM](https://docs.vllm.ai/en/v0.35.0/design/multiprocessing/)

```bash
./benchmark_gsm8k.sh --config configs/gsm8k/04-tessera-suffix.json --limit 16 --local-only
```

Скрипт загружает отсутствующие файлы в `assets/` перед измерением и собирает библиотеку Tessera. `--local-only` требует уже загруженные файлы. Готовую библиотеку можно передать через `--library`. Все режимы бенчмарка переиспользуют подготовленные запросы из общего каталога результатов.

Четыре режима запускаются последовательно в отдельных процессах через `vllm.LLM`. По умолчанию используются чистый Qwen3-8B, DFlash OPD на 15 токенов, штатный GPU suffix на 8 токенов и Tessera на 128 токенов. Во всех режимах используются одни и те же предварительно токенизированные запросы GSM8K, `enable_thinking=False`, greedy decoding и синхронное планирование. Prefix caching выключен. Штатный GPU suffix сохраняет корпус предыдущих ответов по умолчанию. Его можно отключить, установив `suffix_decoding_corpus_tokens: 0` в JSON-конфиге штатного suffix. [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/main/main), [карточка DFlash-драфтера](https://huggingface.co/bingyang-lei/Qwen3-8B-Ins-Draft-OPD), [суффиксный drafter vLLM](https://docs.vllm.ai/en/v0.35.0/features/speculative_decoding/suffix/).

Каждый запуск создаёт каталог в `reports/gsm8k/`. `summary.md` и `summary.json` содержат accuracy, пропускную способность, сводку принятых черновиков и совпадение ID с baseline. JSONL содержит ответы и исходные счётчики vLLM по запросам. Замер времени охватывает `LLM.generate()` после прогрева. `Accepted/step` вычисляется как `num_accepted_draft_tokens / num_spec_steps`, а `MAL = 1 + Accepted/step` включает один токен целевой модели за шаг. Строгая accuracy учитывает ответ после `####`, обычная также принимает ответы с явной меткой или `\boxed{...}`. [Метрики vLLM](https://docs.vllm.ai/en/v0.35.0/features/speculative_decoding/acceptance_metrics/)

Локально проверены токенизация всех 1 319 запросов, разбор эталонных ответов, конфигурации всех режимов и формирование отчёта на тестовых результатах. Генерация Qwen3-8B остаётся непроверенной на CUDA.

## Локальная проверка

Для локальной проверки нужны зависимости vLLM v0.35.0, включая PyTorch 2.14.0, и `pytest`.

```bash
cargo build --release --locked --manifest-path high_m_suffix/vllm_ffi/Cargo.toml
PYTHONPATH="$PWD/vllm" python -m pytest -q -s test_vllm_tessera.py
```

Тест подаёт фиксированную эталонную последовательность с редактированием в настоящий `Scheduler`, использует собранную библиотеку Rust и сверяет счётчики, длину черновиков и итоговые ID. Отдельный тест проверяет, что черновики попадают в соответствующие слоты воркера. В обоих режимах планировщик вывел одинаковые 260 ID. Прошли три теста интеграции, 11 тестов Rust и 39 штатных тестов регистрации и выбора speculative proposer в vLLM.

| `num_speculative_tokens` | Раундов верификации | Предложено | Принято | Принято за раунд | Пиковый черновик |
|---:|---:|---:|---:|---:|---:|
| 15 | 18 | 239 | 234 | 13,00 | 15 |
| 128 | 9 | 274 | 243 | 27,00 | 84 |

На macOS собрана библиотека `.dylib`. Standalone CPU runner этой версии vLLM не поддерживает speculative decoding. CUDA-инференс, пропускная способность и acceptance на оригинальном `file_edit` остаются непроверенными.
