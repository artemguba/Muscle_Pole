# 43. PPO вчерашний пайплайн vs текущие политики

## Протокол

- Source конфиг: `set1|N10000|w2.0|fast`
- Train steps (PPO вчерашний пайплайн): `35000`
- Eval seeds: `[0, 1, 2, 3]`
- Eval max_steps: `1200`

## Графики

![PPO yesterday training curve](figures/43_ppo_yesterday_training_curve.png)

![Summary](figures/43_rl_methods_plus_yesterday_summary.png)

![Heatmap](figures/43_rl_methods_plus_yesterday_heatmap.png)

Train gain PPO yesterday (last20-first20): **449.78**

## Таблица (агрегировано по target)

| Method | mean_len | median_len | success@800 |
|---|---:|---:|---:|
| A2C | 119.8 | 71.8 | 3.6% |
| PPO | 112.5 | 71.8 | 0.0% |
| PPO_yesterday_pipeline | 94.2 | 72.0 | 0.0% |
| DQN | 73.1 | 72.0 | 0.0% |
| REINFORCE | 71.4 | 71.6 | 0.0% |

## Артефакты

- CSV: `figure_data/43_rl_methods_plus_yesterday_cross_eval.csv`
- JSON: `figure_data/43_rl_methods_plus_yesterday_summary.json`
