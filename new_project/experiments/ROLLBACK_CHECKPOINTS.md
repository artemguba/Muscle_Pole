# Rollback checkpoints (PPO vs PID)

Ниже зафиксированы два контрольных `config_id` из sweep `param_sweep_pid_ppo_20260603_011505`.

## 1) PPO обучилась корректно и побеждает PID

- `config_id`: `730e8ecd20`
- параметры:
  - `muscle_parameter_set = set1`
  - `muscle_N = 10000`
  - `muscle_w = 2.0`
  - `lif_preset = fast`
- метрики:
  - `PID mean_len = 111.75`
  - `PPO mean_len = 2000.0`
- чекпоинт:
  - `experiments/runs/param_sweep_pid_ppo_20260603_011505/730e8ecd20/models/ppo_balance.pt`

## 2) PID побеждает PPO (PPO не побеждает PID)

- `config_id`: `c296943706`
- параметры:
  - `muscle_parameter_set = set1`
  - `muscle_N = 10000`
  - `muscle_w = 0.5`
  - `lif_preset = fast`
- метрики:
  - `PID mean_len = 73.125`
  - `PPO mean_len = 71.0`
- чекпоинт:
  - `experiments/runs/param_sweep_pid_ppo_20260603_011505/c296943706/models/ppo_balance.pt`

## Быстрый запуск с откатанным source-конфигом

```bash
cd new_project
python experiments/compare_rl_methods_pid_fail.py --source-config-id 730e8ecd20
python experiments/compare_with_yesterday_ppo.py --source-config-id 730e8ecd20
```

Для режима, где PID сильнее PPO:

```bash
cd new_project
python experiments/compare_rl_methods_pid_fail.py --source-config-id c296943706
python experiments/compare_with_yesterday_ppo.py --source-config-id c296943706
```

