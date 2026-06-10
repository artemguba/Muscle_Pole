# 41. Обобщающая способность PPO на PID-fail системах

## Постановка

Проверяется переносимость политик PPO, обученных на конфигурациях, где PID не справляется.
Источник моделей: `ppo_wins` из sweep `param_sweep_pid_ppo_20260603_011505`.

- Source-моделей PPO: **6**
- Target-конфигураций: **28**
- Seeds eval: **[0, 1, 2, 3]**
- Горизонт eval: **1200** шагов

## Главные выводы

- Лучший source по среднему переносу: **set2|N1000|w10.0|slow** (mean_len=275.6, ratio=1.33).
- Наиболее слабый source: **set2|N10000|w10.0|slow** (mean_len=113.7, ratio=0.77).
- Перенос между разными `set/N/w/lif` есть, но заметно зависит от близости динамики цели к source-конфигурации.

## Графики

![Кросс-матрица mean_len](figures/41_ppo_generalization_mean_len_heatmap.png)

![Кросс-матрица ratio к target-own PPO](figures/41_ppo_generalization_ratio_heatmap.png)

![Сводка по source-моделям](figures/41_ppo_generalization_source_summary.png)

### Графики по каждой source-политике

![41_ppo_generalization_source_set1_N10000_w2.0_default](figures/41_ppo_generalization_source_set1_N10000_w2.0_default.png)

![41_ppo_generalization_source_set1_N10000_w2.0_fast](figures/41_ppo_generalization_source_set1_N10000_w2.0_fast.png)

![41_ppo_generalization_source_set1_N1000_w10.0_slow](figures/41_ppo_generalization_source_set1_N1000_w10.0_slow.png)

![41_ppo_generalization_source_set2_N10000_w10.0_slow](figures/41_ppo_generalization_source_set2_N10000_w10.0_slow.png)

![41_ppo_generalization_source_set2_N1000_w10.0_default](figures/41_ppo_generalization_source_set2_N1000_w10.0_default.png)

![41_ppo_generalization_source_set2_N1000_w10.0_slow](figures/41_ppo_generalization_source_set2_N1000_w10.0_slow.png)


## Таблица source-моделей (агрегировано)

| Source | mean_len | median_len | mean_ratio_to_own | success@800 | success@1200 |
|---|---:|---:|---:|---:|---:|
| `set2|N1000|w10.0|slow` | 275.6 | 73.8 | 1.33 | 10.7% | 7.1% |
| `set1|N10000|w2.0|default` | 205.5 | 72.9 | 0.91 | 10.7% | 7.1% |
| `set2|N1000|w10.0|default` | 186.4 | 72.2 | 0.82 | 10.7% | 7.1% |
| `set1|N1000|w10.0|slow` | 172.8 | 72.2 | 0.88 | 0.0% | 0.0% |
| `set1|N10000|w2.0|fast` | 156.6 | 72.1 | 0.80 | 7.1% | 7.1% |
| `set2|N10000|w10.0|slow` | 113.7 | 71.8 | 0.77 | 3.6% | 3.6% |

## Самые сложные target-конфигурации (по среднему cross-переносу)

| Target | mean_cross_len | best_cross_len | own_ppo_len |
|---|---:|---:|---:|
| `set1|N1000|w0.5|fast` | 71.7 | 71.8 | 72.2 |
| `set1|N10000|w0.5|slow` | 71.8 | 71.8 | 72.8 |
| `set1|N1000|w0.5|default` | 71.8 | 71.8 | 72.8 |
| `set1|N1000|w0.5|slow` | 71.8 | 71.8 | 72.8 |
| `set2|N10000|w0.5|default` | 71.8 | 72.0 | 72.8 |
| `set2|N10000|w0.5|slow` | 71.8 | 71.8 | 72.8 |
| `set2|N1000|w2.0|slow` | 71.8 | 71.8 | 72.6 |
| `set2|N1000|w0.5|default` | 71.8 | 71.8 | 72.6 |

## Артефакты

- Sweep: `C:\Users\vvguba\OneDrive\Рабочий стол\лаборатория нейробиоморфных технологий\CPG\Muscle_Pole\new_project\experiments\runs\param_sweep_pid_ppo_20260603_011505`
- CSV (все кросс-оценки): `figure_data/41_ppo_generalization_cross_eval.csv`
- JSON summary: `figure_data/41_ppo_generalization_summary.json`
