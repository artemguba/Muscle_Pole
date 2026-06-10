# Muscle Pole Project

Проект по управлению перевернутым маятником через модель цепочки:
**дискретное действие (ток) -> LIF-нейрон -> импульс u(t) -> мышца -> момент -> динамика маятника**.

Основной фокус текущей версии:
- сравнение классических регуляторов (PID, нечёткий) и PPO,
- обучение балансировки в фиксированных и рандомизированных доменах,
- построение отчётных графиков и CSV/JSON артефактов.

## Основные файлы

- `environment.py` — среда `MusclePoleEnv` / `MusclePoleEnvWithData`, `RewardConfig`, action layouts, логирование.
- `models.py` — модель мышцы `SimpleAdaptedMuscle`.
- `neurons.py` — LIF-нейрон с субшаговой интеграцией.
- `agents.py` — PPO/DQN и вспомогательные сети.
- `experiments/train_balance_policy.py` — обучение PPO на фиксированных параметрах среды.
- `experiments/train_balance_domain_randomized.py` — PPO с domain randomization + усреднённые кривые.
- `experiments/run_experiments.py` — генерация базовых графиков и сравнения PID/нечёткий/PPO.
- `experiments/REPORT.md` — основной отчёт по экспериментам.
- `experiments/runs/` — чекпоинты, истории обучения и результаты запусков.

## Установка

Из директории `new_project`:

```bash
pip install -r requirements.txt
```

## Быстрый старт

### 1) Базовый набор экспериментов

```bash
python experiments/run_experiments.py --quick
```

Артефакты:
- `experiments/figures/*.png`
- `experiments/figure_data/*.csv`
- `experiments/results_summary.json`

### 2) Обучение PPO на фиксированных параметрах

Пример строгой конфигурации (`theta=12°`, `w=25.5`, `N=10000`):

```bash
python experiments/train_balance_policy.py --steps 80000 --theta-deg 12 --muscle-w 25.5 --muscle-n 10000 --tight-origin --very-strong-velocity-penalty
```

### 3) Детерминированное обучение (без рандомизации)

```bash
python experiments/train_balance_policy.py --steps 80000 --theta-deg 12 --muscle-w 25.5 --muscle-n 10000 --tight-origin --very-strong-velocity-penalty --no-randomization
```

### 4) Domain randomization + усреднённый график

```bash
python experiments/train_balance_domain_randomized.py --steps 50000 --seeds 0 1 2 3 4 5 6 7 8 9 --theta-deg 12 --muscle-sets set1 set2 set3 --muscle-n-values 1000 10000 50000 --muscle-w-values 10 25.5 50 --lif-presets default fast slow
```

## Отчёт и синхронизация

- Рабочий отчёт в проекте: `experiments/REPORT.md`.
- При использовании внешнего vault можно синхронизировать материалы скриптом `experiments/sync_to_obsidian.py`.

## Примечания

- Все пути в командах предполагают запуск из `new_project`.
- Папка `experiments/runs/` может быть большой (модели, графики, CSV/JSON); это ожидаемо для воспроизводимости экспериментов.