"""
Пересобрать `14_compare_classic_ppo.png` с учётом случайных baseline (без переобучения PPO).

Запуск из new_project/:
  python experiments/regenerate_phase3_comparison_bar.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
for p in (ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from environment import MusclePoleEnvWithData, RewardConfig  # noqa: E402
from checklist_runner_phase3 import eval_classic, eval_random_lengths  # noqa: E402
from classic_controllers import DiscretePIDController, FuzzyBalanceController  # noqa: E402


def main():
    run_dir = EXP_DIR / "runs" / "phase3_20260407_201335"
    results_path = run_dir / "results.json"
    if not results_path.is_file():
        raise SystemExit(f"Нет {results_path}")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    best_tag = results["_comparison_eval"]["ppo_best_tag"]
    cmp_seeds = len(results["_comparison_eval"]["classic_pid_50"]["lengths_per_seed"])
    eval_max = results[best_tag]["run"]["eval_max_steps"]

    R0 = RewardConfig(
        angle_scale=1.8,
        velocity_penalty_coef=0.0008,
        effort_penalty_coef=0.0004,
        survival_bonus=0.12,
        survival_deg=6.0,
        upright_bonus_per_step=0.015,
        termination_penalty=-2.0,
    )
    grid_kw = {"current_levels": (90.0, 230.0, 400.0), "action_layout": "grid", "grid_side": 3}
    seeds = list(range(cmp_seeds))

    env_c = MusclePoleEnvWithData(render_mode=None, include_muscle_state=True, reward_config=R0)
    pid = DiscretePIDController()
    fuzz = FuzzyBalanceController()
    pid_m = eval_classic(env_c, pid, seeds, max_steps=eval_max)
    fz_m = eval_classic(env_c, fuzz, seeds, max_steps=eval_max)
    rnd_c_m = eval_random_lengths(env_c, seeds, max_steps=eval_max)
    env_c.close()

    env_b = MusclePoleEnvWithData(render_mode=None, include_muscle_state=True, reward_config=R0, **grid_kw)
    m_ppo = results["_comparison_eval"]["ppo_best_50"]
    rnd_g_m = eval_random_lengths(env_b, seeds, max_steps=eval_max)
    env_b.close()

    fig2, ax2 = plt.subplots(figsize=(10, 4))
    xb = np.arange(5)
    means_b = [
        pid_m["mean_len"],
        fz_m["mean_len"],
        rnd_c_m["mean_len"],
        m_ppo["mean_len"],
        rnd_g_m["mean_len"],
    ]
    stds_b = [
        pid_m["std_len"],
        fz_m["std_len"],
        rnd_c_m["std_len"],
        m_ppo["std_len"],
        rnd_g_m["std_len"],
    ]
    ax2.bar(xb, means_b, yerr=stds_b, capsize=4, color=["#4a90d9", "#e6a23c", "#888888", "#5cb85c", "#aaaaaa"])
    ax2.set_xticks(xb)
    ax2.set_xticklabels(
        ["PID", "Fuzzy", "Случайный\n(11)", f"PPO\n{best_tag}", "Случайный\n(сетка)"],
        fontsize=8,
    )
    ax2.set_ylabel("mean episode length")
    ax2.set_title(f"Регуляторы и случайный baseline (mean length, {cmp_seeds} seeds)")
    ax2.grid(True, axis="y", alpha=0.3)
    fig2.tight_layout()
    out = run_dir / "figures" / "14_compare_classic_ppo.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig2.savefig(out, dpi=150)
    plt.close(fig2)

    comp = dict(results["_comparison_eval"])
    comp["random_uniform_classic_11"] = rnd_c_m
    comp["random_uniform_grid_10"] = rnd_g_m
    comp["classic_pid_50"] = pid_m
    comp["classic_fuzzy_50"] = fz_m
    (run_dir / "comparison_eval.json").write_text(json.dumps(comp, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Updated:", out.resolve())


if __name__ == "__main__":
    main()
