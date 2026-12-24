# Проверка сохранённых результатов

Рабочая ветка: `main`. Python 3.10+ достаточен для проверок E023/E024; новых модельных генераций они не требуют. Старые эксперименты имеют собственные зависимости и исторические абсолютные пути. Их протоколы, скрипты и исходные результаты сохранены без переписывания.

## Чекпойнт 3

[ML.ipynb](ML.ipynb) переобучает ridge и MLP на сохранённом снимке признаков и поисковых оценок. Для запуска в Python 3.12 см. [ml/README.md](ml/README.md). Пакет выполняет расчёт на CPU. Полные исходные корпуса и веса Qwen не требуются.

Из корня репозитория в том же окружении можно пересчитать сводку и коэффициенты inference-версии ridge в новый каталог:

```bash
python ml/experiment.py --output /tmp/checkpoint3-reproduced
```

[Сохранённая сводка](results/checkpoint3/metrics.json) включает результаты 5 запусков, кривую обучения и аугментации. В [ridge.npz](results/checkpoint3/ridge.npz) матрица из 20 строк признаков и двух столбцов, без ответа и с ответом. Модель обучена на всех темах Qulac в той же кодировке признаков, что в [ноябрьском опыте](research/SEARCH_AVAILABILITY_TRANSFER.md). Веса нужно применять к признакам, центрированным внутри нового меню.

## Ноябрьские эксперименты с ответами

Команды и закреплённые входы для симуляций с рейсами указаны в [отчёте о свежих ответах](research/FRESH_ANSWERS.md) и [проверке последовательных обновлений](research/ONLINE_FLIGHTS.md).

Для пересчёта поисковых оценок нужны Python с NumPy, [исходные данные Qulac и архив оценок](research/QULAC.md), а также каталог `data` из [закреплённой версии ClariQ](https://github.com/aliannejadi/ClariQ/tree/46885a544581a0af8aff0681d29e4971807e2912). В командах ниже `qulac_dir` содержит `qulac.json` и архив под именем `eval.tgz`, а `clariq_data` указывает на каталог `data`.

```bash
python experiments/qulac_model.py prepare "$qulac_dir"
python experiments/clariq_model.py prepare "$qulac_dir" "$clariq_data"
python experiments/question_value_prompt.py score "$qulac_dir" "$clariq_data"
python experiments/search_policy_summary.py pointwise qulac
python experiments/search_policy_summary.py pointwise clariq
```

Шаг `score` использует сохранённые генерации. Для сводки выбора из меню используй те же команды `search_policy_summary.py` с аргументом `menu`.

## Признаки предварительной выдачи

Оценки ridge воспроизводятся из сжатого числового снимка. Команды для пересчёта, восстановления локального индекса и проверки архива авторов Qulac приведены в [отчёте](research/PRELIMINARY_RETRIEVAL.md#повторение).

## Одна выдача и один корпус

Для [проверки на AmbigDocs](research/SAME_CORPUS_RETRIEVAL.md) нужен Python 3.12, NumPy 2.2.6 и SQLite с FTS5. Расчёт проведён на SQLite 3.53.1. Из корня репозитория в отдельном окружении:

```bash
python -m pip install numpy==2.2.6
python experiments/same_corpus_retrieval.py --download --verify
```

Скрипт загружает около 96 МБ в `~/.cache/clarification-research/ambigdocs` и сверяет SHA-256. Индекс строится в памяти. Повторный запуск использует сохранённые входы. `--verify` проверяет сводку и распакованную таблицу на совпадение с сохранёнными результатами. Для записи отдельной копии используй новый каталог через `--output` без `--verify`.

## Записанные ответы из Ask Ubuntu

Для [проверки на Ask Ubuntu](research/ASKUBUNTU_REPLIES.md) нужны Python 3.12, NumPy 2.2.6, SQLite с FTS5 и `bsdtar` с поддержкой 7z. Скачай закреплённый архив (903 МБ) и распакуй два XML во внешний каталог. Скрипт проверяет SHA-256 XML до сборки индекса. В `review_dir` и `raw_dir` используй пути вне репозитория, `review_dir` должен быть новым каталогом.

```bash
mkdir -p "$raw_dir"
curl --fail --location 'https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_xml/resolve/0bea7f6680d8ce12e1bfa6d8762d62ac3d44fd1c/askubuntu.com.7z' -o "$raw_dir/askubuntu.com.7z"
bsdtar -xf "$raw_dir/askubuntu.com.7z" -C "$raw_dir" Posts.xml Comments.xml
python experiments/askubuntu_replies.py prepare "$raw_dir" "$review_dir"
python experiments/askubuntu_replies.py score "$review_dir" --verify
python experiments/recorded_reply_checks.py --askubuntu "$review_dir" --qulac "$qulac_dir"
```

Для последней команды подготовь меню Qulac по инструкции выше. Команда пересчитывает сводку прочитанных вручную реплик и контроль по архивным оценкам Qulac. Итоги сохранены в `results/askubuntu_replies/reply_checks.json`. Тексты и исходные XML остаются в локальном кеше.

## Super User и Unix & Linux

Для [проверки на двух форумах](research/FORUM_REPLIES.md) нужны Python 3.12, NumPy 2.2.6, SQLite с FTS5 и `bsdtar` с поддержкой 7z. Оба архива занимают около 1,61 ГБ, распакованные XML — несколько гигабайт. `forum_cache` указывает на каталог вне Git.

```bash
mkdir -p "$forum_cache"
revision=0bea7f6680d8ce12e1bfa6d8762d62ac3d44fd1c
for forum in superuser.com unix.stackexchange.com; do
  mkdir -p "$forum_cache/$forum-xml"
  curl --fail --location --continue-at - \
    "https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_xml/resolve/$revision/$forum.7z" \
    -o "$forum_cache/$forum.7z"
  bsdtar -xf "$forum_cache/$forum.7z" -C "$forum_cache/$forum-xml" Posts.xml Comments.xml PostHistory.xml
  python experiments/forum_replies.py prepare "$forum" "$forum_cache/$forum.7z" \
    "$forum_cache/$forum-xml" "$forum_cache/$forum"
done
python experiments/forum_replies.py score "$forum_cache" --verify
python experiments/forum_replies.py review "$forum_cache" | cmp - results/forum_replies/review_summary.json
```

Для раздельного пересчёта поиска запусти `python experiments/forum_replies.py measure "$forum_cache" "$forum"` для каждого сайта, затем `score "$forum_cache" --use-cache --verify`. При подготовке проверяется архив, а хеши извлечённых XML записываются в сводку. Команда `review` пересчитывает результаты по сохранённой разметке.

## Перенос между форумами

Для [проверки переноса](research/FORUM_TRANSFER.md) нужны сохранённые `measurements.json.gz` для Super User и Unix & Linux, рассчитанные командой `measure` из предыдущего раздела. Добавь Ask Different в тот же внешний `forum_cache`.

```bash
mkdir -p "$forum_cache/apple-xml"
curl --fail --location --continue-at - \
  'https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_xml/resolve/0bea7f6680d8ce12e1bfa6d8762d62ac3d44fd1c/apple.stackexchange.com.7z' \
  -o "$forum_cache/apple.stackexchange.com.7z"
bsdtar -xf "$forum_cache/apple.stackexchange.com.7z" -C "$forum_cache/apple-xml" Posts.xml Comments.xml PostHistory.xml
python experiments/forum_transfer.py prepare "$forum_cache/apple.stackexchange.com.7z" \
  "$forum_cache/apple-xml" "$forum_cache"
python experiments/forum_transfer.py measure "$forum_cache"
python experiments/forum_transfer.py score "$forum_cache" --verify
```

Последняя команда переобучает ridge в каждом направлении и сверяет веса, сводку и таблицу по веткам. Архив Ask Different занимает около 247 МБ. Для повторного расчёта переноса достаточно сохранённых измерений трёх сайтов.

## Прогноз эффекта ответа

Для [теста раздельного оценщика](research/REPLY_EFFECT.md) нужны ранее рассчитанные измерения Super User и Unix & Linux, Python 3.12, NumPy 2.2.6 и SciPy 1.15.3. Для [разбора 21 ветки](research/APPLE_REPLY_SWITCHES.md) также нужны измерения и индекс Ask Different из предыдущего раздела.

```bash
python -m pip install scipy==1.15.3
revision=0bea7f6680d8ce12e1bfa6d8762d62ac3d44fd1c
for forum in android.stackexchange.com dba.stackexchange.com; do
  mkdir -p "$forum_cache/$forum-xml"
  curl --fail --location --continue-at - \
    "https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_xml/resolve/$revision/$forum.7z" \
    -o "$forum_cache/$forum.7z"
  bsdtar -xf "$forum_cache/$forum.7z" -C "$forum_cache/$forum-xml" Posts.xml Comments.xml PostHistory.xml
  python experiments/reply_effect.py prepare "$forum" "$forum_cache/$forum.7z" \
    "$forum_cache/$forum-xml" "$forum_cache"
  python experiments/reply_effect.py measure "$forum_cache" "$forum"
done
python experiments/reply_effect.py score "$forum_cache" --verify
python experiments/audit_apple_replies.py "$forum_cache" --verify
```

Для переобучения достаточно сохранённых измерений. Аудит Ask Different дополнительно пересчитывает запросы из того же индекса, в том числе с удалением отдельных слов реплики.

## Смысловая разметка уточняющих ответов

Для [проверки полезных деталей](research/SEMANTIC_REPLIES.md) нужны ранее рассчитанные измерения и SQLite-индексы Super User, Unix & Linux и Ask Different, Python 3.12, NumPy 2.2.6 и SciPy 1.15.3. Авторские метки уже сохранены в `results/semantic_replies/labels.csv`. В последней колонке указаны номера слов в порядке их добавления к запросу, начиная с 1.

```bash
revision=0bea7f6680d8ce12e1bfa6d8762d62ac3d44fd1c
for forum in gis.stackexchange.com webapps.stackexchange.com; do
  mkdir -p "$forum_cache/$forum-xml"
  curl --fail --location --continue-at - \
    "https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_xml/resolve/$revision/$forum.7z" \
    -o "$forum_cache/$forum.7z"
  bsdtar -xf "$forum_cache/$forum.7z" -C "$forum_cache/$forum-xml" Posts.xml Comments.xml PostHistory.xml
  python experiments/semantic_replies.py prepare "$forum" "$forum_cache/$forum.7z" \
    "$forum_cache/$forum-xml" "$forum_cache"
  python experiments/semantic_replies.py measure "$forum_cache" "$forum"
done
python experiments/semantic_replies.py score "$forum_cache" --verify
```

Последняя команда восстанавливает фиксированную выборку для разметки, проверяет метки, повторяет поисковые проверки с двумя группами слов и сверяет веса и оценки.

### Проверка с известной меткой детали

[Проверка](research/DETAIL_ORACLE.md) использует закешированные ветки и измерения GIS и Web Applications после команд выше, а также сохранённые результаты смысловой разметки. Переобучение и повторный поиск для неё не нужны.

```bash
python experiments/detail_oracle.py "$forum_cache" --verify
```

### Прогноз эффекта детали

Для [проверки переноса](research/DETAIL_EFFECT.md) используются предыдущие форумные кеши, веса из `results/semantic_replies/summary.json` и размеченные реплики из двух проверок. Добавь Server Fault и Cross Validated в тот же внешний кеш.

```bash
revision=0bea7f6680d8ce12e1bfa6d8762d62ac3d44fd1c
for forum in serverfault.com stats.stackexchange.com; do
  mkdir -p "$forum_cache/$forum-xml"
  curl --fail --location --continue-at - \
    "https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_xml/resolve/$revision/$forum.7z" \
    -o "$forum_cache/$forum.7z"
  bsdtar -xf "$forum_cache/$forum.7z" -C "$forum_cache/$forum-xml" Posts.xml Comments.xml PostHistory.xml
  python experiments/detail_effect.py prepare "$forum" "$forum_cache/$forum.7z" \
    "$forum_cache/$forum-xml" "$forum_cache"
  python experiments/detail_effect.py measure "$forum_cache" "$forum"
done
python experiments/detail_effect.py score "$forum_cache" --verify
```

Для просмотра исходных пар и номеров слов до разметки есть команда `python experiments/detail_effect.py review "$forum_cache" test`. Записанные метки сохранены в `results/detail_effect/labels.csv`.

### Проверка с известным эффектом детали

[Проверка](research/DETAIL_EFFECT_ORACLE.md) использует сохранённые результаты предыдущего сравнения и закешированные измерения Server Fault и Cross Validated. Она восстанавливает прежние решения и проверяет подстановку измеренного эффекта и исходной выдачи.

```bash
python experiments/detail_effect_oracle.py "$forum_cache" --verify
```

### Прогноз качества выдачи до ответа

[Проверка](research/PRE_REPLY_QUALITY.md) использует тот же внешний кеш, включая старые измерения Super User и Unix & Linux. Сначала добавь два новых сайта. Затем собери признаки по найденным документам на всех четырёх сайтах.

```bash
revision=0bea7f6680d8ce12e1bfa6d8762d62ac3d44fd1c
for forum in blender.stackexchange.com tex.stackexchange.com; do
  mkdir -p "$forum_cache/$forum-xml"
  curl --fail --location --continue-at - \
    "https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_xml/resolve/$revision/$forum.7z" \
    -o "$forum_cache/$forum.7z"
  bsdtar -xf "$forum_cache/$forum.7z" -C "$forum_cache/$forum-xml" Posts.xml Comments.xml PostHistory.xml
  python experiments/pre_reply_quality.py prepare "$forum" "$forum_cache/$forum.7z" \
    "$forum_cache/$forum-xml" "$forum_cache"
done
for forum in superuser.com unix.stackexchange.com blender.stackexchange.com tex.stackexchange.com; do
  python experiments/pre_reply_quality.py measure "$forum_cache" "$forum"
done
python experiments/pre_reply_quality.py score "$forum_cache" --verify
```

Последняя команда также сверяет признаки и исходы прежних обучающих примеров. Подготовленные индексы и признаки остаются во внешнем кеше.

### Разбор признаков найденных документов

Для [сравнения при одинаковых признаках](research/DOCUMENT_FEATURES.md) используй кеш предыдущей проверки. Версия с отбором признаков сохраняется в `results/document_feature_ablation/development.json` до чтения результатов новых сайтов.

```bash
python experiments/document_feature_ablation.py development "$forum_cache" --verify
revision=0bea7f6680d8ce12e1bfa6d8762d62ac3d44fd1c
for forum in electronics.stackexchange.com diy.stackexchange.com; do
  mkdir -p "$forum_cache/$forum-xml"
  curl --fail --location --continue-at - \
    "https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_xml/resolve/$revision/$forum.7z" \
    -o "$forum_cache/$forum.7z"
  bsdtar -xf "$forum_cache/$forum.7z" -C "$forum_cache/$forum-xml" Posts.xml Comments.xml PostHistory.xml
  python experiments/document_feature_ablation.py prepare "$forum" "$forum_cache/$forum.7z" \
    "$forum_cache/$forum-xml" "$forum_cache"
  python experiments/document_feature_ablation.py measure "$forum_cache" "$forum"
done
python experiments/document_feature_ablation.py score "$forum_cache" --verify
```

### Перенос при разной доступности ответа

[Проверка](research/REPLY_AVAILABILITY_TRANSFER.md) использует веса из разбора признаков документов и прежней модели с BM25. Добавь три форума в тот же внешний кеш.

```bash
revision=0bea7f6680d8ce12e1bfa6d8762d62ac3d44fd1c
for forum in wordpress.stackexchange.com gamedev.stackexchange.com raspberrypi.stackexchange.com; do
  mkdir -p "$forum_cache/$forum-xml"
  curl --fail --location --continue-at - \
    "https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_xml/resolve/$revision/$forum.7z" \
    -o "$forum_cache/$forum.7z"
  bsdtar -xf "$forum_cache/$forum.7z" -C "$forum_cache/$forum-xml" Posts.xml Comments.xml PostHistory.xml
  python experiments/reply_availability_transfer.py prepare "$forum" "$forum_cache/$forum.7z" \
    "$forum_cache/$forum-xml" "$forum_cache"
  python experiments/reply_availability_transfer.py measure "$forum_cache" "$forum"
done
python experiments/reply_availability_transfer.py score "$forum_cache" --verify
```

## Проверка исполнителя E027

Из корня репозитория, Python 3.9+:

```bash
python3 experiments/analyze_executor_e027.py --verify
python3 experiments/audit_e027.py
```

Первая команда проверяет сохранённые результаты исходным анализатором.
Вторая отдельно пересчитывает оценки и ранжирования и записывает
results/e027_audit.json. Обе используют стандартную библиотеку Python.
Семантические метки E026 и распределения эвристики используются готовыми.

Для EDA зависимости и запуск указаны в [eda/README.md](eda/README.md).

## Предыдущие эксперименты

## E023

```bash
python3 experiments/reproduce_e023.py
```

Команда проверяет хеши, находит или скачивает только закреплённый banking train Lavoir и выполняет независимый проверяющий код E023. Официальные test-файлы не нужны. Для переноса на другой компьютер заменяются только два обращения к историческому пути исходного train-файла в исполняемом AST; файл проверяющего кода и замороженные манифесты не меняются. Выборка, правила, веса, подсчёты и аудит пересчитываются полностью.

## E024

Сохранённые результаты: `results/userbench_contract_e024/`. Их входы и код закреплены в `manifest.json`. Скрипт по умолчанию не перезаписывает готовый результат. Для повторения скопируйте `experiments/userbench_contract_e024.py` и `research/E024_PROTOCOL.md` в пустую временную структуру с теми же каталогами и запустите оттуда. Он скачает три файла UserBench по закреплённому commit, проверит Git blob SHA и выполнит 12 ручных траекторий и инъекцию отказа генератора. Модельные/API вызовы и benchmark-данные не используются.

## E025

Аудит официального train UserBench: Python, `pyarrow==21.0.0` из `experiments/requirements-e025.txt`. Зависимость устанавливается в отдельное окружение. Из корня репозитория:

```bash
python -m pip install -r experiments/requirements-e025.txt
python experiments/audit_userbench_train_e025.py --verify --download
python experiments/verify_userbench_e025.py
python -m unittest discover -s experiments -p test_userbench_choice_adapter.py -v
```

Первая проверка воспроизводит и побайтно сравнивает артефакты; `--download` загружает только два закреплённых файла, если их нет в cache. Второй скрипт независимо проверяет отбор, все видимые варианты, метки и ключевые находки непосредственно по исходным данным. Третий запускает 9 поведенческих тестов адаптера. Модельные вызовы не требуются. Cache по умолчанию — `~/.cache/clarification-research/userbench-80506d2`; можно задать `--cache PATH` обоим скриптам.

Важно: общий JSON авторов содержит разные splits. Скрипты извлекают только заранее выбранные 12 train-ID; test parquet не загружается. `public_cases.json` — видимый вход нашего диагностического режима с готовыми меню. `private_cases.json`, `restaurant_evidence.json` и инвентарь предпочтений содержат скрытые эталоны и **не должны подаваться агенту**. Это модификация для проверки данных, не воспроизведение исходного агентного benchmark.

## E026

Основной расчёт использует стандартную библиотеку Python 3.9+ и сохранённые E025-данные. Ничего скачивать, запускать модель или устанавливать pyarrow для E026 не нужно.

    python3 experiments/run_semantics_e026.py --verify
    python3 experiments/verify_semantics_e026.py
    python3 experiments/review_semantics_e026.py
    python3 -m unittest discover -s experiments -p test_semantics_e026.py -v

Первая команда побайтно сверяет первичный прогон. Вторая независимо пересчитывает все границы и смены вопросов точными дробями, условно на сохранённой таблице T/F/U. Третья отдельно воспроизводит поправку Zillow Rental/Rentals и сверяет её результаты. Ни одна не переписывает первичные результаты. Четвёртая запускает 12 тестов.

Каталог criteria.json закреплён до расчёта исходов. Скрипт build_criteria_e026.py документирует построение и отказывается перезаписывать существующий каталог. Единственная поправка после просмотра исходов находится в review_*-файлах; использовать её нужно с явным указанием этого статуса. Независимая арифметическая проверка не заменяет независимую семантическую разметку.

Необязательное повторение графика: plot_semantics_e026.py, matplotlib 3.9.4. SVG и его манифест сохранены в результатах. Для основной проверки графическая библиотека не требуется.

## Архивные таблицы

Две большие построчные CSV ранних синтетических опытов хранятся в Git в gzip-формате. Чтобы восстановить исходные байты по старым путям:

```bash
python3 experiments/restore_large_results.py
```

Хеши проверяются до записи. Остальные файлы результатов доступны непосредственно. Исторические ссылки на личные временные каталоги в замороженных отчётах могут не работать на другом компьютере; это не команды установки и не подтверждение наличия этих каталогов.

Происхождение внешних данных: [THIRD_PARTY.md](THIRD_PARTY.md). Веса больших языковых моделей, окружения, ключи доступа, личные учебные работы и резюме в набор проекта не входят. Небольшие обученные матрицы оценщиков сохранены в `results/`.
