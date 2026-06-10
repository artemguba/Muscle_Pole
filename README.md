# Muscle Pole Repository

Репозиторий содержит эксперименты по управлению перевёрнутым маятником через биомиметическую цепочку:
**дискретный ток -> LIF-нейрон -> импульс на мышцу -> сила -> динамика маятника**.

## Где основной код

Главная рабочая директория: `new_project/`.

- `new_project/environment.py` — среда и reward-конфигурации.
- `new_project/models.py` — модель мышцы.
- `new_project/neurons.py` — LIF-нейрон.
- `new_project/agents.py` — PPO/DQN.
- `new_project/experiments/` — скрипты обучения, сравнения и отчёты.

## Быстрый старт

Из директории `new_project`:

```bash
pip install -r requirements.txt
python experiments/run_experiments.py --quick
```

## Ключевые сценарии обучения

- Фиксированные параметры:
  - `python experiments/train_balance_policy.py --steps 80000 --theta-deg 12 --muscle-w 25.5 --muscle-n 10000 --tight-origin --very-strong-velocity-penalty`
- Детерминированный режим (без рандомизации):
  - `python experiments/train_balance_policy.py --steps 80000 --theta-deg 12 --muscle-w 25.5 --muscle-n 10000 --tight-origin --very-strong-velocity-penalty --no-randomization`
- Domain randomization (усреднённая кривая):
  - `python experiments/train_balance_domain_randomized.py --steps 50000 --seeds 0 1 2 3 4 5 6 7 8 9 --theta-deg 12 --muscle-sets set1 set2 set3 --muscle-n-values 1000 10000 50000 --muscle-w-values 10 25.5 50 --lif-presets default fast slow`

## Отчёт

- Основной отчёт: `new_project/experiments/REPORT.md`
