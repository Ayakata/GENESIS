# Журнал проверенного прогресса

## 2026-12-18 — M02 Viewer v0.1 принят

Локальный Viewer открывает артефакты v1–v4, показывает карту с пятью слоями,
сохранённые снимки, гены, параметры агентов и родословную. В проверке Windows
открыты все 10 кадров нового «Архипелага». Пройдены 195 тестов Python 3.12,
обычный набор Python 3.11 и графические проверки Tk на обеих версиях.
Результаты и команды — в `docs/VIEWER_VERIFICATION.md`. Следующий этап — M03.

## 2026-12-18 — S01-8 принят, Sprint 01 завершён

Прогресс — **8/8**. В оригинальной серии и независимой репликации выполнены
128 запусков с двумя уровнями притока и контролем без мутаций, а также два
точных повтора. В репликации размер тела к G6 снизился во всех четырёх
условиях, по 16/16 seed и `p = 0.00003052` в каждом. Величина различия между
двумя режимами среды осталась статистически неопределённой.

185 тестов прошли на CPython 3.11 и 3.12 под Windows. Прошли Ruff, strict mypy
и 18 сценариев S01-7. Отчёт, протоколы и графики сохранены в
`experiments/s01_selection/`. Следующий этап — M02 Viewer v0.1.

## 2026-12-18 — S01-7 принят

Прогресс Sprint 01 — **7/8**. Проверенная реализация —
`b8a75dc2f366602e6eecc44d6fb7c857c813d45b`.

На CPython 3.11 и 3.12 под Windows прошли по 182 теста и 18 сценариев по 120 тиков.
Во всех сценариях восстановление с тика 37 сохранило потоки, ledger и digest
на каждом следующем тике. Максимальный суммарный остаток составил `3.41e-13`
при допуске `1e-8`. Ruff, strict mypy, сборка wheel/sdist и сценарии S01-1—S01-6
прошли. Матрица включена в CI.

Исправлены округление учёта при полном усвоении и противоречивый статус при сбое
финальной записи. Загрузчик проверяет типы полей checkpoint даже при совпадающем
контрольном хеше. Конфиги, версии, fingerprint и результаты сохранены в
`experiments/s01_correctness/evidence/`. Следующий этап — S01-8.

## 2026-10-18 — S01-6 принят

Единственный источник статуса — `GENESIS_ROADMAP.md`: **6/8** задач Sprint 01.
Коммит реализации: `4d1f3686bdb68c78f01712d3c7f526aae61d1f50`.

| Проверка | Результат | Доказательство |
| --- | --- | --- |
| pytest, CPython 3.11.9/Windows | 173 passed in 25.16s | s01_history/evidence/verification/ |
| pytest, CPython 3.12.7/Windows | 173 passed in 24.73s | s01_history/evidence/verification/ |
| Ruff lint/format, mypy strict | успешно | s01_history/evidence/verification/ |
| Сборка и установленный wheel resume | успешно | verification/checks.json |
| Continuous против split 73+107 | 3/3 seeds полностью совпали | acceptance/report.json |
| Checkpoint SHA-256 | 21/21 | acceptance/report.json |
| Повреждённый checkpoint | отклонён без output | acceptance/report.json |
| Максимальный совокупный остаток | 5.6843418860808015e-12 | acceptance/report.json |
| Регрессии S01-1—S01-5 | все сценарии прошли | verification/checks.json |

Config/artifact schemas повышены до v4; state остаётся v3, numerical ruleset не менялся.
Checkpoint schema v1 сохраняет все массивы, ledgers, config, `next_id` и оба PCG64 state;
sidecar проверяет SHA-256. CLI `resume` допускает менять только run-control и сохраняет
lineage. `events.jsonl` содержит потоки каждого тика, snapshots, рождения с parent id,
смерти, мутации и терминальный статус, не влияя на fitness.

Девять отдельных процессов дали три точные пары continuous/split-resume: совпали digest,
метрики, все итоговые массивы и 180 tick-events. Все run manifest фиксируют чистый SHA,
логи непусты. Установленный wheel отдельно продолжен с тика 2 до тика 3.

Ограничения: миграций старых checkpoint-схем, инкрементальных и распределённых snapshots
нет; event journal описывает готовых агентов стенда. Следующее действие — S01-7,
объединяющая проверка корректности и failure cases, затем S01-8. Блокера нет.

## 2026-10-18 — S01-5 принят

Единственный источник статуса — `GENESIS_ROADMAP.md`: **5/8** задач Sprint 01.
Проверенный tip реализации: `c2c2997e18783c567d99944a395d833b9576401c`
(основная реализация `bdf9a4b`, исправление worker-логов `c2c2997`).

| Проверка | Результат | Доказательство |
| --- | --- | --- |
| pytest, CPython 3.11.9/Windows | 161 passed in 12.74s | s01_headless/evidence/verification/ |
| pytest, CPython 3.12.7/Windows | 161 passed in 14.19s | s01_headless/evidence/verification/ |
| Ruff lint/format, mypy strict | успешно | s01_headless/evidence/verification/ |
| Сборка wheel + sdist | успешно | s01_headless/evidence/verification/ |
| Serial/parallel: 2 сценария × 3 seeds | 6/6 digest и метрики совпали | acceptance/report.json |
| Максимальный совокупный остаток | 2.7284841053187847e-12 | acceptance/report.json |
| In-memory benchmark, 3 повтора | медиана 1048.618 тика/с | acceptance/benchmark/ |
| Регрессии S01-1—S01-4 | все сценарии прошли | verification/checks.json |

Добавлены CLI `batch` и `benchmark`, безопасная валидация планов, стабильный порядок
результатов, отдельные процессы `spawn`, batch/benchmark manifests и измерение ticks/s,
cell updates/s и agent updates/s. Все 13 manifest одиночных запусков и benchmark
фиксируют чистый проверенный SHA; два batch manifest имеют статус `completed`, все
12 журналов запусков непусты.

На короткой контрольной матрице два процесса дали `1.013x` от последовательного режима,
то есть устойчивого ускорения практически нет: накладные расходы сопоставимы с выгодой.
Это сохранённый отрицательный результат производительности; корректность параллельного
режима подтверждается совпадением научного состояния. Скорость машинозависима и не
входит в digest.

Ограничения: каждая задача пока пишет полный итоговый набор; checkpoint/resume и журнал
событий не реализованы. Следующее действие — S01-6, затем объединяющая проверка S01-7.
Блокера нет.

## 2026-10-18 — S01-4 принят

Единственный источник статуса — `GENESIS_ROADMAP.md`: **4/8** задач Sprint 01.
Коммит реализации: `3ff71755a53d108baf1506a21e6015a06240910b`.

| Проверка | Результат | Доказательство |
| --- | --- | --- |
| pytest, CPython 3.11.9/Windows | 146 passed in 9.60s | s01_evolution/evidence/verification/ |
| pytest, CPython 3.12.7/Windows | 146 passed in 9.47s | s01_evolution/evidence/verification/ |
| Ruff lint/format, mypy strict | успешно | s01_evolution/evidence/verification/ |
| Сборка wheel + sdist | успешно | s01_evolution/evidence/verification/ |
| Контроль/мутации × 3 seeds × 2 | 6/6 пар идентичны | s01_evolution/evidence/acceptance/ |
| Контроль без мутаций | точное наследование, variance=0 | acceptance/report.json |
| Мутационный режим | 570 локусов, bounded variation | acceptance/report.json |
| Максимальный совокупный остаток | 3.8198777474462986e-11 | acceptance/report.json |

Восемь генов влияют на механику через документированные компромиссы, но метрики
не участвуют в отборе. Во всех 12 процессах лимит популяции оставался неактивным,
а manifest фиксирует чистый implementation SHA. Регрессионные сценарии S01-1—S01-3
также прошли: 13 процессов среды и 12 процессов агентов.

Схемы config/state/artifact обновлены до v3. Ограничение популяции снижено до 250 000
из-за временных матриц движения; профиль памяти и скорости относится к S01-5.
Результат доказывает механику наследуемой вариативности, но не адаптацию и не
возникновение жизни. Следующее действие — S01-5, затем checkpoints/events в S01-6.

## 2026-10-18 — S01-3 принят

Единственный источник статуса — `GENESIS_ROADMAP.md`: **3/8** задач Sprint 01.
Коммит реализации: `f276f1aef44d74d50d5c174c0ba18a4692c3bb47`.

| Проверка | Результат | Доказательство |
| --- | --- | --- |
| pytest, CPython 3.11.9/Windows | 123 passed | s01_agents/evidence/verification/ |
| pytest, CPython 3.12.7/Windows | 123 passed in 8.95s | s01_agents/evidence/verification/ |
| Ruff lint/format, mypy strict | успешно | s01_agents/evidence/verification/ |
| Сборка wheel + sdist | успешно | s01_agents/evidence/verification/ |
| 3 seeds × closed/periodic × 2 повтора | 6/6 пар идентичны | s01_agents/evidence/acceptance/ |
| Максимальный совокупный остаток | 4.069988790433854e-11 | acceptance/report.json |

В 12 независимых процессах наблюдались 1442 рождения и 2762 смерти (сумма по
терминальным ledger всех повторов). Все manifest фиксируют чистый implementation SHA.
Проверяются локальная механика и отсутствие неучтённой энергии, но не эволюция.

Схемы config/state/artifact обновлены до v2. Исторические доказательства S01-1/S01-2
не переписывались. Environment-only сценарий адаптирован так, чтобы явно отключать
агентов, и повторно прошёл 13 процессов.

Ограничения: генов и мутаций ещё нет; сохранённый NPZ не возобновляется; готовый агент
остаётся временной моделью. Следующее действие — S01-4 (наследование, мутации,
компромиссы), затем профиль headless-цикла для S01-5. Блокера нет.

## 2026-10-18 — S01-1/S01-2 приняты

Единственный источник статуса — `GENESIS_ROADMAP.md`: **2/8** задач Sprint 01.
Коммит реализации: `c9860cafae543a7ac72932c72eb12fe00164715f`.
На момент контрольного эксперимента рабочее дерево было чистым; все manifests
фиксируют этот implementation commit. Следующий коммит добавляет только доказательства
и документацию прогресса; точный SHA виден в `git log`/вложенном bundle.

| Проверка | Результат | Доказательство |
| --- | --- | --- |
| Установка pinned зависимостей в пустой venv | успешно, CPython 3.12.14 | requirements-dev.lock.txt |
| Установка wheel, импорт вне дерева исходников | успешно, fingerprint совпадает | evidence/verification/wheel_smoke.json |
| pytest на установленном wheel | 97 passed in 2.18s | evidence/verification/pytest.txt |
| Ruff lint/format | успешно | evidence/verification/ruff.txt, format.txt |
| mypy strict | 20 source files, 0 errors | evidence/verification/mypy.txt |
| Сборка wheel + sdist | успешно | evidence/verification/build.txt |
| Архипелаг: 3 seeds × closed/periodic × 2 повтора | digest/метрики всех пар идентичны | evidence/acceptance/report.json |
| Контроль: source=0, decay=0, 500 тиков | остаток 0.0 | evidence/acceptance/closed_control/ |
| Максимальный абсолютный остаток баланса | 5.4569682106375694e-12 | evidence/acceptance/REPORT.md |

Все пути `evidence/...` в таблице относительны к `experiments/s01_environment/`.
Сценарий воспроизведения: `python experiments/s01_environment/reproduce.py --output runs/recheck`.
`runs/recheck` должен отсутствовать. Исходные YAML: `configs/archipelago.yaml`,
`configs/closed_system.yaml`; periodic-конфиг создаётся сценарием явно и сохраняется.

Научный вывод этой итерации: генератор и правила среды детерминированы в проверенном
бэкенде, перенос локален, источник и потери учтены. Результат ничего не говорит о
возникновении жизни или эволюции; соответствующие эксперименты пока не реализованы.

Пограничный дефект округления при d=0.25 устранён выпуклой формулой без clipping;
подробности и регрессионный импульс — ADR-0001 и `test_topology.py`.

Ограничения: Windows не проверен в этой среде; CI-матрица Ubuntu/Windows,
Python 3.11/3.12 добавлена, но внешний CI не запускался и remote не настроен.
Побитовая переносимость между платформами не обещается. Диск H: здесь недоступен.
Возобновление состояния/полные snapshots с RNG и событиями остаются S01-6.

Следующие 1–2 действия: реализовать S01-3 (SoA, движение/питание/репликация/смерть,
транзакционный учёт энергетических затрат), затем S01-4 (8 генов, наследование и мутации).
Блокера для продолжения работы с ядром нет; локальный Windows запуск требует переноса.
