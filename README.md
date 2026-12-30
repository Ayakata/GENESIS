# Genesis

Лаборатория искусственной жизни. Долгосрочная цель — возникновение репликации,
наследственности и организации из локальной цифровой химии.
Первый спринт создаёт временный стенд готовых агентов. Сейчас реализованы среда,
агенты, наследуемая вариативность, headless batch и точный checkpoint/resume S01-6.

## Запуск на Windows (PowerShell)

Репозиторий находится в `H:\dev\GENESIS`, Python 3.12 — в `H:\DEVELOPMENT`,
а Python 3.11 — в `H:\DEVELOPMENT\Python3.11`. Используйте отдельное окружение проекта:

```powershell
Set-Location H:\dev\GENESIS
$GenesisPython = 'H:\DEVELOPMENT\python.exe' # замените, если python.exe вложен глубже
& $GenesisPython --version
& $GenesisPython -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-dev.lock.txt
& .\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
& .\.venv\Scripts\python.exe -m genesis validate --config configs/archipelago.yaml
& .\.venv\Scripts\python.exe -m pytest
& .\.venv\Scripts\python.exe -m genesis run --config configs/archipelago.yaml --checkpoint-interval 50 --output runs/first
& .\.venv\Scripts\python.exe -m genesis resume --checkpoint runs/first/checkpoints/tick-000000000200.npz --steps 100 --output runs/resumed
& .\.venv\Scripts\python.exe -m genesis batch --scenario archipelago=configs/archipelago.yaml --scenario closed=configs/closed_system.yaml --seeds 0 42 2026 --jobs 2 --output runs/batch
& .\.venv\Scripts\python.exe -m genesis benchmark --config configs/archipelago.yaml --steps 500 --warmup 50 --repeats 3 --output runs/benchmark
& .\.venv\Scripts\python.exe experiments/s01_evolution/reproduce.py --output runs/evolution-check
& .\.venv\Scripts\python.exe experiments/s01_headless/reproduce.py --output runs/headless-check
```

Активация venv не требуется; политика выполнения PowerShell не мешает запуску.
Не изменяйте общую Python-среду `H:\DEVELOPMENT`: зависимости устанавливаются в `.venv`.
Если там Python старше 3.11 или иная архитектура, нужен совместимый интерпретатор.

## Запуск на Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.lock.txt
.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv/bin/python -m pytest
.venv/bin/python -m genesis run --config configs/archipelago.yaml --output runs/first
```

Для запуска без инструментов разработки используйте `requirements.lock.txt`.
Пины версий фиксируют проверенный набор зависимостей, но не являются lock-файлом
с хешами wheel для каждой ОС. Побитовая идентичность между ОС/CPU не обещается.

## CLI

```bash
python -m genesis --version
python -m genesis init --output my-world.yaml
python -m genesis validate --config my-world.yaml
python -m genesis run --config my-world.yaml --steps 1000 --seed 7 --output runs/seed7
python -m genesis resume --checkpoint runs/seed7/checkpoints/tick-000000001000.npz --steps 500 --output runs/resumed
python -m genesis batch --scenario world=my-world.yaml --seeds 0 42 2026 --jobs 2 --output runs/batch
python -m genesis benchmark --config my-world.yaml --steps 500 --warmup 50 --repeats 3 --output runs/benchmark
python -m ruff check .
python -m ruff format --check .
python -m mypy
python -m build --no-isolation
```

## Просмотр эксперимента

Откройте готовую запись из корня репозитория в PowerShell:

```powershell
& .\.venv\Scripts\python.exe -m genesis view --run experiments/s01_history/evidence/acceptance/continuous-42
```

Чтобы посмотреть свой «Архипелаг» с динамикой, сохраните промежуточные снимки:

```powershell
& .\.venv\Scripts\python.exe -m genesis run --config configs/archipelago.yaml --checkpoint-interval 20 --output runs/archipelago-view
& .\.venv\Scripts\python.exe -m genesis view --run runs/archipelago-view
```

Шкала и кнопка воспроизведения переключают фактически сохранённые снимки.
На карте доступны ресурс, высота, температура, влажность и свет. Нажмите на
клетку с жёлтой меткой, чтобы выбрать агента, или найдите агента по ID.
Если в клетке несколько агентов, их можно переключить в списке инспектора.
Двойной щелчок по строке родословной открывает родственника. Гены и энергия
доступны для агентов, присутствующих на выбранном снимке.

Viewer требует Python с Tk и графическую сессию. Старые записи с одним
финальным состоянием открываются как статичная карта. Родословная использует
данные текущего сегмента и доступные поля снимка. Сегменты resume открываются
отдельно. Цвета слоя нормируются по текущему кадру, диапазон указан над картой.

## Артефакты запуска

### Слои и цветовая шкала реактора

В записях с описаниями полей Viewer показывает код компонента и его
назначение. Инспектор показывает пояснение выбранного слоя и значения
с единицами из конфигурации. Нажмите на клетку, чтобы читать её значения
при перелистывании кадров. До выбора клетки инспектор показывает суммы.
Слой «Энергия» отображает свободную энергию клетки.

- **По прогону** использует минимум и максимум слоя по всем сохранённым
  кадрам открытой записи. Одинаковое значение на разных кадрах имеет
  одинаковый цвет. Этот режим включён по умолчанию для новых записей.
- **По кадру** использует минимум и максимум текущего снимка. Он удобен
  для просмотра слабых различий внутри одного кадра.

Старые записи открываются со знакомыми именами компонентов и шкалой
«По кадру». При выборе «По прогону» Viewer считывает кадры один раз
за сеанс и вычисляет границы шкалы.

Подписи можно указывать в YAML сценария реактора:

```yaml
display:
  energy:
    unit: усл. ед. энергии
    description: Свободная энергия в клетке.
  components:
    M:
      label: Материал границы
      unit: усл. ед. комплекса
      description: Образуется при встрече A и B и замедляет перенос маркера.
```

Все поля подписи необязательны. `unit` описывает единицу значения без
деления на число клеток. `components` ссылается на имена компонентов
того же конфига. Примеры есть в сценариях M03, M08, M09 и M10.

### Сравнение основного прогона с контролем

Откройте запись цифрового реактора и нажмите **«Сравнить с контролем…»**.
Для архивной пары M08 можно открыть окно сразу:

```powershell
& .\.venv\Scripts\python.exe -m genesis view --run runs/m08-check/88101-sealed --control runs/m08-check/88101-gap
```

Слева основной прогон, справа контроль. В списке доступны общие слои,
а ползунок проходит по тикам, сохранённым в обеих записях. Общая шкала
берёт минимум и максимум слоя по всем сохранённым кадрам двух прогонов.
Щелчок по карте показывает значения в одной и той же клетке с обеих
сторон. Выбранная клетка сохраняется при перелистывании.

Сравнение поддерживает записи реактора с одинаковыми размерами решётки.
Если обе записи задают разные единицы одного поля, Viewer исключает его
из списка. При отсутствии подписей используются имена компонентов,
а диапазоны вычисляются по снимкам. [Примеры M08 и M10](experiments/m11_comparison/evidence/REPORT.md)

### История структур реактора

Откройте запись и нажмите **«История структур…»**. Для M05 выберите
слой «Компонент V», порог `0.20` и минимум `12` клеток. После анализа
выберите строку в журнале. Viewer перейдёт к сохранённому кадру и
отметит участвующие области. Кнопки «Кадр до» и «Кадр события»
показывают состояние по обе стороны перехода.

Детектор связывает области по перекрытию соседних сохранённых кадров.
Слабые связи и переходы «многие ко многим» получают отдельную метку.
Границы областей зависят от порога и интервала записи. Экспорт JSON
содержит параметры анализа, тики, контрольные суммы снимков и области
до и после каждого события. Его можно получить и без интерфейса:

```powershell
& .\.venv\Scripts\python.exe -m genesis track --run runs/m05-acceptance/85101-active --layer 'Компонент V' --threshold 0.20 --min-cells 12 --output runs/m05-structure-history.json
```

[Калибровка и результаты](experiments/m11_structures/evidence/REPORT.md)

### Цифровой реактор M03

Демо показывает образование и распад абстрактного связанного компонента `AB`.
Запуск сохраняет кадры энергии и компонентов A, B и AB. В Viewer выберите
слой, пролистайте снимки или щёлкните по клетке для просмотра значений.

```powershell
& .\.venv\Scripts\python.exe -m genesis reactor --config configs/digital_reactor.yaml --output runs/digital-reactor
& .\.venv\Scripts\python.exe -m genesis view --run runs/digital-reactor
```

Формулы и учёт описаны в [ADR-0006](docs/decisions/0006-digital-reactor.md).
Команда проверки — `python experiments/m03_reactor/reproduce.py --output runs/m03-check`.

### Автокаталитическая область M04

Конфиг создаёт затравку X и прямоугольную область подачи энергии. В Viewer
выберите «Компонент X», чтобы увидеть рост и сохранение области по снимкам.

```powershell
& .\.venv\Scripts\python.exe -m genesis reactor --config configs/autocatalytic_patch.yaml --output runs/autocatalytic-patch
& .\.venv\Scripts\python.exe -m genesis view --run runs/autocatalytic-patch
& .\.venv\Scripts\python.exe experiments/m04_structure/reproduce.py --output runs/m04-check
```

Для сравнения в Viewer откройте `runs/m04-check/84001-power_off`. В этом
контроле подача энергии прекращается после тика 1500. Критерии опыта,
настройки и ограничения описаны в [протоколе M04](experiments/m04_structure/PROTOCOL.md).

### Делящиеся пятна M05

```powershell
& .\.venv\Scripts\python.exe -m genesis reactor --config configs/dividing_spots.yaml --output runs/dividing-spots
& .\.venv\Scripts\python.exe -m genesis view --run runs/dividing-spots
& .\.venv\Scripts\python.exe -m experiments.m05_replication.reproduce --output runs/m05-check
```

Для наблюдения выберите слой «Компонент V». Протокол определяет рождение
дочерних пятен по связности, времени жизни и сходству формы.
[Протокол и контроли M05](experiments/m05_replication/PROTOCOL.md)

### Наследуемые варианты M06

```powershell
& .\.venv\Scripts\python.exe -m experiments.m06_evolution.reproduce --jobs 4 --output runs/evolution-m06
& .\.venv\Scripts\python.exe -m genesis view --run runs/evolution-m06/86101-mutation_selection
```

Слои «Компонент A» и «Компонент B» показывают варианты. В серии
`mutation_selection` затравка содержит только A, затем B появляется
через ошибки копирования. [Протокол и контроли M06](experiments/m06_evolution/PROTOCOL.md)

### Ресурсные ниши M07

```powershell
& .\.venv\Scripts\python.exe -m experiments.m07_ecology.reproduce --jobs 4 --output runs/ecology-m07
& .\.venv\Scripts\python.exe -m genesis view --run runs/ecology-m07/87101-mosaic
```

Слои A и B показывают распределение вариантов. Для сравнения откройте
`87101-swapped` с переставленными скоростями и `87101-uniform` с однородной
подачей. [Протокол и контроли M07](experiments/m07_ecology/PROTOCOL.md)

### Границы и компартменты M08

```powershell
& .\.venv\Scripts\python.exe -m genesis reactor --config configs/compartment.yaml --output runs/compartment-demo
& .\.venv\Scripts\python.exe -m genesis view --run runs/compartment-demo
```

Слой «Компонент M» показывает, как из нулевого поля собирается
замкнутая граница. Слой «Компонент P» показывает удерживаемый маркер.
Для всей серии с контролями используйте
`python -m experiments.m08_compartments.reproduce --jobs 4 --output runs/compartments-m08`.
[Отчёт и графики M08](experiments/m08_compartments/evidence/REPORT.md)

### Память и сигнализация M09

```powershell
& .\.venv\Scripts\python.exe -m genesis reactor --config configs/memory_signal.yaml --output runs/memory-signal-demo
& .\.venv\Scripts\python.exe -m genesis view --run runs/memory-signal-demo
```

Слои «Компонент X», «Компонент S» и «Компонент O» показывают записанное
состояние, переносимый сигнал и отклик. Слой «Компонент T» показывает
затухание импульса. Для всей серии с контролями используйте
`python -m experiments.m09_memory_signal.reproduce --jobs 4 --output runs/memory-signal-m09`.
[Отчёт и графики M09](experiments/m09_memory_signal/evidence/REPORT.md)

### Поиск необычных траекторий M10

```powershell
& .\.venv\Scripts\python.exe -m genesis discover --plan configs/discovery_m10.yaml --output runs/discovery-m10 --jobs 4
& .\.venv\Scripts\python.exe -m genesis view --run runs/discovery-m10/runs/strong-opposed-off/seed-90201
```

Лаборатория ранжирует миры по новизне траекторий и повторяет
выбранные миры на новых seed. Для каждого проверяемого события
она меняет по одной оси за раз. В `report.json` сохраняются
ранжирование, покрытие событий и результаты всех парных проверок.
В Viewer сравните начало и конец слоя «Компонент B».
[Отчёт и график M10](experiments/m10_discovery/evidence/REPORT.md)

### Делящиеся пятна внутри общей границы M12-1

```powershell
& .\.venv\Scripts\python.exe -m experiments.m12_bounded_spots.reproduce --output runs/m12-bounded-spots --jobs 3
& .\.venv\Scripts\python.exe -m genesis view --run runs/m12-bounded-spots/91201-active --control runs/m12-bounded-spots/91201-transparent
```

Слой V показывает количество пятен на тиках 60, 1200 и 3600.
Слой M показывает общий контур, слой P — удержание маркера.
[Отчёт и график](experiments/m12_bounded_spots/evidence/REPORT.md)

### Деление компартментов M12-2

```powershell
& .\.venv\Scripts\python.exe -m experiments.m12_dividing_enclosures.reproduce --output runs/m12-dividing-enclosures --jobs 3
& .\.venv\Scripts\python.exe -m genesis view --run runs/m12-dividing-enclosures/92201-active
```

Для наблюдения используйте слои M, V и P и снимки на тиках 1200,
1700 и 3200. M показывает материал границы, V — растущие пятна,
P — распределение маркера из начальной области. Журнал деления
интерьеров строится отдельным анализом по маскам M и V.
[Отчёт и график](experiments/m12_dividing_enclosures/evidence/REPORT.md)

### Перенос дочернего компартмента M12-3

```powershell
& .\.venv\Scripts\python.exe -m experiments.m12_enclosure_transfer.reproduce --output runs/m12-transfer --jobs 4
& .\.venv\Scripts\python.exe -m genesis view --run runs/m12-transfer/92201-active --control runs/m12-transfer/92201-transparent
```

Для серии требуется архив M12-2. Слой P показывает разную скорость
выхода маркера, слой M — одинаковую геометрию границы в этой паре.
Реактор поддерживает `--initial-state` для нового прогона с
сохранёнными начальными полями. У нового прогона собственный тик 0
и собственный баланс ресурсов.
[Отчёт, график и готовые начальные поля](experiments/m12_enclosure_transfer/evidence/REPORT.md)

### Старт без готового пятна и геометрии подачи M13-1

```powershell
& .\.venv\Scripts\python.exe -m experiments.m13_start_conditions.reproduce --output runs/m13-start-conditions --jobs 6
& .\.venv\Scripts\python.exe -m genesis view --run runs/m13-start-conditions/93101-fluctuations-uniform --control runs/m13-start-conditions/93101-scattered-uniform
```

Сравните слой V в начале и на тиках 80, 600 и 1600. В обоих
прогонах исходная масса V одинакова, а подача однородна.
Слой M показывает, как образуется материал границы.
[Отчёт и графики](experiments/m13_start_conditions/evidence/REPORT.md)

### Пространственный носитель состояния M13-2

```powershell
& .\.venv\Scripts\python.exe -m experiments.m13_pattern_carrier.reproduce --output runs/m13-pattern-carrier --jobs 4
& .\.venv\Scripts\python.exe -m genesis view --run runs/m13-pattern-carrier/92204-plus --control runs/m13-pattern-carrier/92204-shuffle-1
```

Для серии требуется опорный архив M12-2. Новые доноры рассчитываются
командой воспроизведения. В Viewer выберите слой X, перейдите от
тика 0 к тику 400 и сравните рисунок с его перестановкой.
[Отчёт, график и готовые начальные поля](experiments/m13_pattern_carrier/evidence/REPORT.md)

### Агентный стенд

Каталог результата должен отсутствовать: защита от перезаписи опытов. Код возврата
2 означает некорректный конфиг/путь; лог идёт в stderr, итоговый JSON — в stdout.
В каталоге запуска: разрешённый YAML, manifest с версиями/seed/кодом,
метрики и события JSONL, resumable checkpoints с SHA-256 sidecar, итоговые поля NPZ
и summary с digest научного состояния. Финальный checkpoint создаётся всегда;
`run.checkpoint_interval: 0` отключает только промежуточные snapshots.
Время выполнения и сведения о платформе намеренно исключены из digest.
NPZ открывается с `numpy.load(..., allow_pickle=False)`.

`batch` исполняет декартово произведение именованных сценариев и seeds. `--jobs 1`
запускает его последовательно, большее значение — в изолированных процессах; научный
результат не должен меняться. Общие `batch_manifest.json` и `batch_summary.json`
сохраняют план, порядок, статусы и измеренную скорость. `benchmark` измеряет чистый
цикл симуляции после warm-up; его wall-clock показатели зависят от машины.

Это проверочный запуск среды и временных готовых агентов с наследуемыми признаками.
Он подтверждает механику наследования, но не адаптацию или возникновение жизни.
Результаты проверки корректности и опыта по отбору сохранены в отчётах S01-7 и S01-8.

## Документы

- `GENESIS_ROADMAP.md` — единственный источник статуса спринтов.
- `docs/ARCHITECTURE.md` — границы модулей и формулы модели.
- `docs/ACCEPTANCE.md` — критерии приёмки и команды проверки.
- `docs/decisions/0001-core.md` — решения и ограничения.
- `docs/decisions/0002-agent-energy.md` — правила агентов и энергетический учёт.
- `docs/decisions/0003-quantitative-genome.md` — геном, фенотип и компромиссы.
- `docs/decisions/0004-headless-batch.md` — batch, изоляция процессов и benchmark.
- `docs/decisions/0005-checkpoint-history.md` — полное состояние, events и resume.
- `docs/PROGRESS.md` — журнал проверенных достижений.
- `experiments/s01_environment/` — сценарий и сохранённые доказательства.
- `experiments/s01_agents/` — проверка детерминизма и энергетики агентов.
- `experiments/s01_evolution/` — контроль наследования и мутационной вариативности.
- `experiments/s01_headless/` — batch-детерминизм и базовая производительность.
- `experiments/s01_history/` — эквивалентность непрерывного и split/resume запуска.
- `experiments/s01_correctness/` — потиковая проверка баланса, наследования и продолжения.
- `experiments/s01_selection/` — парные эксперименты по поколениям и контроль без мутаций.

## Воспроизведение эксперимента S01-8

Из корня репозитория в установленном окружении:

```bash
python -m experiments.s01_selection.reproduce --jobs 4 --output runs/selection
python -m experiments.s01_selection.reproduce --replicate --jobs 4 --output runs/selection-replication
python -m pip install -r experiments/s01_selection/requirements-plot.txt
python -m experiments.s01_selection.plot --report runs/selection/report.json --output runs/selection/body-size.png
python -m experiments.s01_selection.plot --report runs/selection-replication/report.json --output runs/selection-replication/body-size.png
```

Для расчёта достаточно штатных зависимостей Genesis. Matplotlib нужен для графиков.
Каталоги расчётов должны быть новыми. Отчёт, протоколы и сохранённые результаты
находятся в [отчёте S01-8](experiments/s01_selection/REPORT.md).

Если ZIP распакован без `.git`, восстановите историю из включённого `genesis.bundle`:
`git clone genesis.bundle H:\dev\Genesis` (каталог назначения должен отсутствовать).
Если история не нужна, исходники из архива запускаются напрямую.
