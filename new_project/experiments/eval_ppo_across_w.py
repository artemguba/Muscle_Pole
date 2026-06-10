"""Сравнение PID и phase3-PPO при разных muscle_w (θ=24°, phase3 reward)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent
for p in (ROOT, EXP):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from classic_controllers import DiscretePIDController  # noqa: E402
from checklist_runner_phase3 import eval_classic  # noqa: E402
from environment import MusclePoleEnvWithData, RewardConfig  # noqa: E402
from plot_phase_portraits import PPOConfig  # noqa: E402
from ppo_checkpoint import freeze_running_stats, load_ppo_agent  # noqa: E402
from train_balance_policy import eval_policy  # noqa: E402

R0 = RewardConfig(
    angle_scale=1.8,
    velocity_penalty_coef=0.0008,
    effort_penalty_coef=0.0004,
    survival_bonus=0.12,
    survival_deg=6.0,
    upright_bonus_per_step=0.015,
    termination_penalty=-2.0,
)
CKPT = EXP / "runs" / "phase3_20260407_201335" / "models" / "C_grid_O2_bs512.pt"


def main():
    seeds = list(range(8))
    print("muscle_w | PID_len | PPO_len | PPO wins (PID<300 & PPO>=500)")
    for w in [50.0, 25.5, 10.0, 2.0, 0.5]:
        env = MusclePoleEnvWithData(
            render_mode=None,
            include_muscle_state=True,
            reward_config=R0,
            muscle_N=10_000,
            muscle_w=float(w),
            theta_threshold_deg=24.0,
        )
        pid_m = eval_classic(env, DiscretePIDController(), seeds, max_steps=2000)
        ppo_len = float("nan")
        if CKPT.is_file() and env.action_space.n == 10:
            ag = load_ppo_agent(env, CKPT, PPOConfig())
            freeze_running_stats(ag)
            ppo_m = eval_policy(env, ag, seeds, max_steps=2000)
            ppo_len = ppo_m["mean_len"]
        env.close()
        wins = pid_m["mean_len"] < 300 and ppo_len >= 500
        print(
            f"  {w:5.1f}  | {pid_m['mean_len']:7.0f} | {ppo_len:7.0f} | {wins}"
        )


if __name__ == "__main__":
    main()
