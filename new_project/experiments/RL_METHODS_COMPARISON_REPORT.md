# 42. Сравнение RL-методов на PID-fail задаче

## Протокол

Обучение всех методов выполняется на одной `PID-fail` конфигурации, затем оценивается перенос на разные параметры системы.
- train-source: `set1|N10000|w0.5|fast`
- target-конфиги: `28`
- seeds eval: `[0, 1, 2, 3]`
- max_steps eval: `1200`

## Графики

![Кривые обучения методов](figures/42_rl_methods_training_curves.png)

![Сравнение методов по переносу](figures/42_rl_methods_generalization_summary.png)

![Heatmap метод × target](figures/42_rl_methods_target_heatmap.png)

## Таблица (агрегировано по target)

| Method | mean_len | median_len | success@800 |
|---|---:|---:|---:|
| PPO | 73.4 | 71.8 | 0.0% |
| REINFORCE | 72.5 | 71.8 | 0.0% |
| A2C | 71.9 | 71.8 | 0.0% |
| DQN | 71.0 | 71.2 | 0.0% |

## Проверка, что методы обучаются (gain на train-source)

| Method | train return gain (last20 - first20) |
|---|---:|
| PPO | 0.37 |
| A2C | 1.51 |
| REINFORCE | 11.86 |
| DQN | 7.93 |

## Артефакты

- CSV: `figure_data/42_rl_methods_cross_eval.csv`
- JSON: `figure_data/42_rl_methods_summary.json`
