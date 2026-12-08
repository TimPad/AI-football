# Tasks

Работа идёт в рабочей копии `.claude/worktrees/track-clusters` (ветка `feat/track-clusters`). Требования —
`specs/fragment-clusters/spec.md` и `specs/cluster-review/spec.md`, решения — `design.md`. Тесты пишутся раньше
кода. Тесты базы — только на выделенных тестовых базах (CONTRIBUTING.md). Без разрешения пользователя ничего не
коммитить.

## 1. Подготовка рабочей копии

- [x] 1.1 Поставить зависимости: `uv sync --locked --all-extras` и `npm --prefix web ci`. Проверка:
  `.venv/bin/python -m pytest tests/test_person_crops.py tests/test_processor_job.py -q` и
  `npm --prefix web run test -- src/features/analysis/grid.test.ts` проходят на исходном коде.

## 2. Кадры фрагмента: 12 из 24

- [x] 2.1 В `tests/test_person_crops.py` добавить тесты `keep_sharpest(images)` на синтетических картинках с известной
  резкостью (шахматка разного шага):
  - из 30 картинок остаются 12 самых резких не ниже медианы, по убыванию резкости;
  - из 3 — те, что не ниже медианы;
  - пустой список даёт пустой список.

  Ожидать 24/12 в `CANDIDATES`/`KEEP`. Проверка: тесты падают на импорте `keep_sharpest`.
- [x] 2.2 В `src/aifootball/perception/person_crops.py`:
  - вынести выбор из `extract_crops` в `keep_sharpest(images)`;
  - поставить `CANDIDATES = 24`, `KEEP = 12`;
  - обновить строку документации модуля.

  Проверка: `pytest tests/test_person_crops.py -q` проходит.

## 3. Сборка групп (`analytics/track_clusters.py`)

- [x] 3.1 Создать `tests/test_track_clusters.py` с синтетическими векторами 768 и отрезками. Покрыть все сценарии
  требований «Признак сборки», «Слияние по среднему сходству», «Запрет одновременности», «Устойчивые номера групп»,
  «Сходство фрагмента с группой»:
  - общая составляющая без центрирования сближает фрагменты, с центрированием — нет;
  - косинус 0,6 сливает, 0,2 — нет;
  - разные команды не сливаются;
  - пересечение 5 с запрещает слияние, 0,2 с — нет;
  - запрет действует через третий фрагмент;
  - номера: A 300 с → 0, A 50 с → 1, B → 2; при равном времени — по началу, затем по меньшему треку;
  - повторный запуск даёт тот же результат;
  - у одиночной группы `cluster_fit` равен 1.0, у дальнего фрагмента он ниже, чем у близких;
  - фрагмент без кадров группы не получает.

  Проверка: тесты падают на импорте модуля.
- [x] 3.2 Написать `src/aifootball/analytics/track_clusters.py` (только numpy):
  - константы `THRESHOLD = 0.45` (было 0.4, сменено по приёмке 10.3), `OVERLAP_S = 0.3`;
  - `fragment_vectors(frames)` — центрирование по кадрам на общее среднее, design §2;
  - `clash_matrix(intervals, overlap_s)`;
  - `average_linkage(vectors, banned, threshold)`: жадное слияние пары с наибольшим средним, суммы и запреты
    складываются;
  - `cluster_fragments(fragments, frames, threshold)` → `{track_id: (cluster, fit)}`: по командам A, затем B;
    сортировка по (−время, начало, меньший трек); `fit = round(v·unit(mean(group)), 3)`.

  Проверка: `pytest tests/test_track_clusters.py -q` проходит.

## 4. Обработчик: векторы по кадрам и группы в пакете

- [x] 4.1 `processor/job.appearance` возвращает `(looks, frames, warning)`, где `frames[tid]` — массив `(k, 768)`
  float32 сырых векторов SigLIP по кадрам; без весов — пустой словарь. Обновить три вызова в тестах:
  - `tests/test_person_crops.py::test_package_gets_a_colour_appearance_per_fragment` — `frames == {}`;
  - `tests/test_processor_job.py::test_fragment_gets_a_siglip_embedding_when_weights_exist` — `frames[1].shape ==
    (2, 768)`;
  - `tests/test_processor_job.py::test_without_weights_the_package_says_so_and_has_no_embedding` — `frames == {}`.

  Проверка: эти три теста проходят.
- [x] 4.2 В `tests/test_processor_job.py` добавить тест `package_result` на `synthetic_match`. `appearance` подменить
  monkeypatch'ем: векторы по кадрам двух видов на фрагменты `playable`. Ожидать:
  - у каждого фрагмента игрока или вратаря с кадрами — целый `cluster` и `cluster_fit`;
  - у судьи и фрагментов без кадров полей нет;
  - `validate_result` проходит;
  - в папке артефактов есть `appearance-frames.npz` (`track_id` int32 по строке, `emb` float16 N×768), а среди
    файлов пакета его нет.

  Второй тест: без весов (`frames == {}`) полей нет и npz не пишется, предупреждение одно прежнее. Проверка: тесты
  падают.
- [x] 4.3 В `package_result` после цикла `looks` вызвать `cluster_fragments` по фрагментам `indexed` из `playable`,
  записать `cluster`/`cluster_fit` и сохранить `appearance-frames.npz` в `artifacts`, если `frames` не пуст.
  Строку документации `appearance` поправить: группы теперь считаются. Проверка: тесты 4.2 и весь
  `tests/test_processor_job.py` проходят.

## 5. Контракт пакета

- [x] 5.1 В `tests/test_analysis_exchange.py` добавить параметризованный тест через `result_zip(mutate=...)`.
  - Проходят: `cluster: 0, cluster_fit: 0.5` у игрока; старый пакет без полей.
  - «Неверная группа фрагмента»:
    - `cluster` у судьи;
    - `cluster` у фрагмента без команды;
    - `cluster_fit` без `cluster`;
    - `cluster: -1`, `cluster: True`, `cluster: 1.0`.
  - Отклоняется: `cluster_fit: 1.5`.

  Проверка: новые случаи падают.
- [x] 5.2 В `analytics/exchange.validate_result` рядом с проверкой `embedding_ok` проверять:
  - `cluster` — `type(...) is int`, 0…2147483647, только у команды A/B с ролью игрока или вратаря;
  - `cluster_fit` — через `numeric(..., minimum=-1, maximum=1)` и только вместе с `cluster`.

  Проверка: `pytest tests/test_analysis_exchange.py -q` проходит.

## 6. Сервис

- [x] 6.1 Тесты сервиса на тестовой базе:
  - в `tests/service/test_analysis_import.py` по образцу `test_run_view_carries_fragment_appearance` — пакет с
    `cluster: 2, cluster_fit: 0.81` у фрагмента, представление прогона отдаёт оба поля, у фрагмента без них —
    `null`;
  - в `tests/service/test_analysis_assignments.py` — разрез фрагмента с группой (`/track-split`) даёт частям
    `cluster` и `cluster_fit` `null`.

  Проверка: тесты падают.
- [x] 6.2 Добавить `cluster: int | None = None` и `cluster_fit: float | None = None` в
  `service/analysis/schemas.TrackView`. В `service/analysis/splits.split_track_at` (словарь `common`) класть
  обоим `None`. Проверка: тесты 6.1 и `pytest tests/service -q -k "analysis"` проходят.
- [x] 6.3 Перегенерировать типы API:
  1. `.venv/bin/python scripts/export_service_openapi.py --output data/service/openapi.json`;
  2. `npm --prefix web run types:api`.

  Проверка: в `web/src/api/types.ts` у `TrackView` есть `cluster` и `cluster_fit`, `npm --prefix web run build`
  проходит.

## 7. Кабинет: логика групп (`clusters.ts`)

- [x] 7.1 Добавить в `web/src/features/analysis/identityFixtures.ts` прогон `clusterRun`:
  - группы команды A на 0, 1 и 2 (одна короче 20 с), группа B;
  - сторона хозяев с заглушками «Север · игрок N»;
  - фрагмент группы, видный одновременно с уже назначенным игроку фрагментом.

  Создать `clusters.test.ts` по сценариям `specs/cluster-review`:
  - `hasClusters`;
  - `clustersOf` — фильтр 20 с, порядок, плитки по `cluster_fit`, 3 типичных;
  - `clusterStatus` — не разобрана, игрок, исключена, смешанная;
  - `clusterProgress` — «разобрано k из N · X%»;
  - `finishCluster`:
    - отмеченные не трогаются, в том числе назначенные;
    - решения смешанной группы не трогаются;
    - смена решения группы;
    - исключение «Не игрок матча»;
    - одновременный пропускается с `blockedBy`;
  - `nextPlaceholder` — первая свободная по номеру, `null` без свободных; «не участвовал» занимает.

  Проверка: тесты падают на импорте.
- [x] 7.2 Написать `clusters.ts` поверх `applyClass`, `decisionOf`, `candidatesOf(run, ids.map((id) => [id]))` и
  `queuePlayers` (design §8). Проверка: `npm --prefix web run test -- src/features/analysis/clusters.test.ts`
  проходит.
- [x] 7.3 В `grid.test.ts` добавить тесты `gridGroups(run, assignments)` на прогоне с цепочкой из трёх фрагментов
  (design §11):
  - без решений и с одним игроком — одна группа;
  - один фрагмент у игрока 1, два без решения — три одиночных;
  - `gridOrder(..., 'open', ...)` по кандидатам из `gridGroups` показывает неразобранные фрагменты смешанной
    цепочки.

  Проверка: тесты падают на импорте.
- [x] 7.4 Добавить `gridGroups` в `candidates.ts`. В `IdentityGrid.tsx` строить кандидатов из
  `gridGroups(run, assignments)`. Проверка: `grid.test.ts` и `IdentityGrid.test.tsx` проходят.

## 8. Кабинет: экран «Группы»

- [x] 8.1 Создать `IdentityClusters.test.tsx` с обвязкой по образцу `IdentityGrid.test.tsx`. Проверить:
  - переключатель «Команда»;
  - строки: 3 кадра, время, число фрагментов, статус; прогресс сверху;
  - порядок строк не меняется после «Группа готова»;
  - щелчок по плитке ставит и снимает «не он»;
  - клавиша 2 выбирает второго игрока без назначения;
  - «Новый игрок» выбирает первую свободную заглушку, без свободных открывает список;
  - «Исключить группу»;
  - «Группа готова» вызывает `onChange` с ожидаемыми назначениями и выделяет следующую не разобранную группу;
  - предупреждение с «Показать мешающий» вызывает `onInspect` с мешающим фрагментом;
  - «Кадры» открывает просмотр.

  Проверка: тесты падают.
- [x] 8.2 Написать `IdentityClusters.tsx` и стили в `review.css`:
  - сетка 4 px, вес 400/500/600, скругления 8/12/6, как в остальной разметке;
  - тёмная тема — через токены `tokens.css`;
  - пропсы и автосохранение — как у `IdentityGrid` (`run`, `assignments`, `sideMap`, `absent`, `disabled`,
    `onInspect`, `onPaint`, `onChange`).

  Проверка: `IdentityClusters.test.tsx` проходит.
- [x] 8.3 В `IdentityReview.tsx`:
  - режим `'clusters'` с кнопкой «Группы» первой в переключателе, только при `hasClusters(run)`;
  - по умолчанию `hasTrackLink ? 'tracks' : hasClusters(run) ? 'clusters' : 'grid'`.

  Добавить тесты в `IdentityClusters.test.tsx` (там заглушен API и есть прогон с группами):
  - прогон с группами открывается на «Группах»;
  - без групп — на «Сетке», кнопки «Группы» нет;
  - ссылка на фрагмент открывает «По фрагментам».

  Проверка: `npm --prefix web run test` проходит целиком.
- [x] 8.4 Описать режим «Группы» и деление смешанных цепочек в «Сетке» в `README.md`, в пункте про подбор похожих фрагментов:
  - 12 кадров;
  - группы обработчика;
  - действия режима;
  - остатки в «Сетке»;
  - ссылка на `openspec/changes/add-track-clusters`.

  В `docs/README.md` — строка на спецификацию замера. Проверка: ссылки открываются, `git diff --check` чистый.

## 9. Замер в репозитории

- [x] 9.1 Написать `scripts/eval_track_clusters.py`:
  - **данные** — `data/people-reid/clean-final/{jwh,markhur,rehab}.parquet` и `emb/base.npz`;
  - **сборка** — через `analytics.track_clusters`;
  - **решения** — группы ≥ 20 с, «назвать» и «убрать чужой» по 1 решению, затем галереи «игрок против всех»,
    p ≥ 0,9;
  - **вывод** — решения → доля верного времени по матчам и чистота групп.

  Проверка: запуск даёт для JWH / «Мархура» / РЕХАБа 188 / 75 / 82 решения → 97–90% / 97% / 96% (± пара
  решений от порядка равных). Расхождение больше — найти причину до перехода дальше.

  Итог 8.12: 168 / 73 / 90 решений → 97–90% / 98% / 95%, чистота групп 96–90% / 96% / 92%. Расхождение — из-за
  данных замера: он брал только вырезки, общие с `emb/tuned-<матч>.npz`, и среднее по всем вырезкам матча. В тех же
  условиях модуль даёт 187 / 75 / 83 — совпадает. С порогом 0,45: 171 / 74 / 98 → 97–90% / 96% / 95%.

## 10. Сквозная приёмка на JWH

- [x] 10.1 По `manifest.json` пакетов `data/processing/hse-jwh-2026-11-22/result*.zip` и логам найти задание и
  артефакты, соответствующие прогону `eedcbb0c` на сайте; данные только читать. Проверка: записаны путь к
  `job*.zip` и папке артефактов.

  Итог 8.12: 990 назначений пользователя — не на `eedcbb0c`, а на цепочке от прогона `29c13833` (версия `fa376aef`,
  1024 решения, из них 990 игроков). Его пакет — `result-roster12.zip`, задание — `job-roster12.zip` (`eee058b9`),
  артефакты — `work-ball/artifacts` (модель мяча `ball_multi_y26_hse`).
- [x] 10.2 Перепаковать JWH новым обработчиком в папку приёмки, не трогая сохранённые пакеты:

  ```bash
  .venv/bin/python -m aifootball.cli process-job --job <job.zip> \
    --video data/raw/hse_futsal_456239357_jwh.mp4 --artifacts <копия артефактов> \
    --output <папка приёмки>/result-clusters.zip
  ```

  Замерить время против прежней упаковки. Проверка:
  - пакет проходит `validate_result`;
  - прибавка ≤ 3 мин.

  Итог 8.12: задание `job-roster12.zip`, артефакты от `job.zip` (`--artifacts-job`), копии артефактов и пакеты — в
  `data/processing/hse-jwh-2026-11-22/accept-clusters-2026-12-08/`. Старый код (d588e68) и новый — по 758 с, прибавки
  нет; пакет `result-clusters.zip` проходит `validate_result`, 1754 фрагмента, у 1227 есть группа.
- [x] 10.3 Сверить группы пакета с 990 назначениями пользователя в черновике JWH, включая исключения. Считать
  чистоту по времени и решения до 85% времени по правилу замера (было 90%; смягчено пользователем 8.12). Проверка:
  чистота ≥ 85%, решений ≤ 250. Не прошло — остановиться и вернуться к порогу и составу сборки с
  пользователем.

  Итог 8.12 (не пройдено): решения версии `fa376aef` перенесены на 978 фрагментов с теми же номером и интервалами.
  Порог 0,4: чистота A 89% / B 86%; 144 + 113 = 257 решений → 89% / 84% времени. Порог 0,45: 236 → 89% / 87%,
  чистота 91% / 88%. 90% не достигается ни при одном пороге 0,3–0,5. Пользователь выбрал порог 0,45 и ворота «≤ 250 решений → ≥ 85%». Пакет
  `result-clusters-045.zip` (перепаковка 786 с): 236 решений → 89% / 87%, чистота 91% / 88% — пройдено.
- [x] 10.4 Загрузить пакет черновиком на локальный сайт и в браузере разобрать 3–5 групп:
  - назвать;
  - «не он»;
  - «Новый игрок»;
  - исключить.

  Убедиться, что автосохранение проходит, а остатки видны в «Сетке». Публикацию не трогать. Проверка:
  снимок экрана «Групп» и список сохранённых назначений.

  Итог 8.12: черновик `8bcabb8e` в копии базы `aifootball_clusters_accept` (сервер ветки, база сайта не тронута).
  Разобрано 5 групп: ВШЭ Ю — Швецов (две плитки «не он»), Никулин (одна «не он»), судья исключён; JWH — «Новый
  игрок» дал «JWH · игрок 1», затем «JWH · игрок 2». Сохранено 104 назначения за 5 сохранений («сохранено»):
  32 / 27 / 23 / 17 игрокам и 5 исключений; фрагменты «не он» без решения и видны в «Сетке» с фильтром
  неназначенных (один — в цепочке склейки без решений). Снимок — `accept-clusters-2026-12-08/groups-screenshot.jpg`.

## 11. Общая проверка

- [x] 11.1 Прогнать проверку из CONTRIBUTING.md:
  - `ruff check` и `ruff format --check` по `src tests scripts migrations`;
  - `npm --prefix web run lint`;
  - `pytest --tb=line -q` на тестовых базах;
  - `npm --prefix web run test`;
  - `npm --prefix web run build`;
  - `git diff --check`.

  Проверка: всё зелёное, вывод приложен к отчёту.

  Итог 8.12: ruff — «All checks passed», 443 файла отформатированы; Biome — 341 файл без ошибок; pytest — 1466
  passed, 2 skipped (тестовая база `aifootball_test`); vitest — 398 passed; сборка прошла; `git diff --check` чисто.

## Workflow follow-up

- После проверки пользователем — `openspec archive add-track-clusters`: требования перейдут в
  `openspec/specs/fragment-clusters` и `openspec/specs/cluster-review`.
- Коммиты, пуш и PR — только по просьбе пользователя.
