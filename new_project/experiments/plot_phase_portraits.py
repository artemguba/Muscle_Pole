"""
Фазовые портреты (theta vs theta_dot): PID / нечёткий / случайный / PPO / случайный (сетка),
как в phase3 (PPO: C_grid_O2_bs512).

Запуск из new_project/:
  python experiments/plot_phase_portraits.py
  python experiments/plot_phase_portraits.py --seeds 0 3 7 --out figures
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
for p in (ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from classic_controllers import DiscretePIDController, FuzzyBalanceController  # noqa: E402
from environment import MusclePoleEnvWithData, RewardConfig  # noqa: E402
from ppo_checkpoint import freeze_running_stats, load_ppo_agent  # noqa: E402
from run_experiments import rollout_env, rollout_ppo, rollout_random  # noqa: E402


@dataclass(frozen=True)
class PPOConfig:
    lr: float = 3e-4
    entropy_coef: float = 0.02
    clip_epsilon: float = 0.2
    update_epochs: int = 4
    batch_size: int = 512
    gamma: float = 0.99
    gae_lambda: float = 0.95


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=EXP_DIR / "runs" / "phase3_20260407_201335" / "models" / "C_grid_O2_bs512.pt",
        help="Чекпоинт PPO из phase3",
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="Seed для траекторий")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=EXP_DIR / "figures", help="Каталог для PNG")
    args = ap.parse_args()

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

    pid = DiscretePIDController()
    fuzz = FuzzyBalanceController()

    env_classic = MusclePoleEnvWithData(render_mode=None, include_muscle_state=True, reward_config=R0)
    env_ppo = MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        reward_config=R0,
        **grid_kw,
    )
    pc = PPOConfig()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Нет чекпоинта: {args.checkpoint}")
    agent = load_ppo_agent(env_ppo, args.checkpoint, pc)
    freeze_running_stats(agent)

    args.out.mkdir(parents=True, exist_ok=True)

    sd0 = args.seeds[0]
    rp = rollout_env(pid, env_classic, max_steps=args.max_steps, seed=sd0)
    rf = rollout_env(fuzz, env_classic, max_steps=args.max_steps, seed=sd0)
    rr_c = rollout_random(env_classic, max_steps=args.max_steps, seed=sd0)
    rn = rollout_ppo(agent, env_ppo, max_steps=args.max_steps, seed=sd0)
    rr_g = rollout_random(env_ppo, max_steps=args.max_steps, seed=sd0)

    def to_deg(th, wd):
        return np.degrees(th), np.degrees(wd)

    titles = ["PID", "Нечёткий", "Случайный (11)", "PPO", "Случайный (сетка)"]
    rolls = [rp, rf, rr_c, rn, rr_g]
    colors = ["#4a90d9", "#e6a23c", "#666666", "#2ca02c", "#999999"]

    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8), sharex=True, sharey=True)
    for ax, roll, title, c in zip(axes, rolls, titles, colors):
        td, wd = to_deg(roll["theta"], roll["theta_dot"])
        ax.plot(td, wd, lw=1.2, color=c, alpha=0.9)
        ax.scatter(td[0], wd[0], color="k", s=28, zorder=5, marker="o", label="старт")
        ax.scatter(td[-1], wd[-1], color="red", s=28, zorder=5, marker="x", label="конец")
        ax.set_title(f"{title}\nseed={sd0}, L={roll['length']}", fontsize=9)
        ax.set_xlabel(r"$\theta$, °")
        ax.grid(True, alpha=0.3)
        ax.axhline(0.0, color="k", lw=0.4, alpha=0.3)
        ax.axvline(0.0, color="k", lw=0.4, alpha=0.3)
    axes[0].set_ylabel(r"$\dot\theta$, °/с")
    fig.suptitle("Фазовые портреты: угол vs угловая скорость (phase3 + случайные baseline)")
    fig.tight_layout()
    p_grid = args.out / "15_phase_portrait_pid_fuzzy_ppo.png"
    fig.savefig(p_grid, dpi=150)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(8, 5.5))
    labels = ["PID", "Нечёткий", "Случайный (11)", "PPO", "Случайный (сетка)"]
    for roll, label, c in zip(rolls, labels, colors):
        td, wd = to_deg(roll["theta"], roll["theta_dot"])
        ax2.plot(td, wd, lw=1.3, label=f"{label} (L={roll['length']})", color=c, alpha=0.9)
    t0, w0 = to_deg(rp["theta"], rp["theta_dot"])
    ax2.scatter(t0[0], w0[0], c="k", s=40, zorder=6, marker="o", label="старт")
    ax2.set_xlabel(r"$\theta$, °")
    ax2.set_ylabel(r"$\dot\theta$, °/с")
    ax2.set_title(f"Наложение (seed={sd0})")
    ax2.legend(loc="best", fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(0.0, color="k", lw=0.4, alpha=0.25)
    ax2.axvline(0.0, color="k", lw=0.4, alpha=0.25)
    fig2.tight_layout()
    p_overlay = args.out / "16_phase_portrait_overlay.png"
    fig2.savefig(p_overlay, dpi=150)
    plt.close(fig2)

    if len(args.seeds) > 1:
        n = len(args.seeds)
        nrows = 5
        fig3, axes3 = plt.subplots(nrows, n, figsize=(3.0 * n, 2.8 * nrows), sharex=True, sharey=True)
        row_labels = ["PID", "Нечёткий", "Случайный (11)", "PPO", "Случайный (сетка)"]
        for j, sd in enumerate(args.seeds):
            rpj = rollout_env(pid, env_classic, max_steps=args.max_steps, seed=sd)
            rfj = rollout_env(fuzz, env_classic, max_steps=args.max_steps, seed=sd)
            rrj_c = rollout_random(env_classic, max_steps=args.max_steps, seed=sd)
            rnj = rollout_ppo(agent, env_ppo, max_steps=args.max_steps, seed=sd)
            rrj_g = rollout_random(env_ppo, max_steps=args.max_steps, seed=sd)
            for i, (roll, row_label, c) in enumerate(
                zip([rpj, rfj, rrj_c, rnj, rrj_g], row_labels, colors)
            ):
                ax = axes3[i, j]
                td, wd = to_deg(roll["theta"], roll["theta_dot"])
                ax.plot(td, wd, lw=1.0, color=c)
                ax.scatter(td[0], wd[0], c="k", s=16, zorder=5)
                ax.scatter(td[-1], wd[-1], c="r", s=16, zorder=5, marker="x")
                if j == 0:
                    ax.set_ylabel(row_label + "\n" + r"$\dot\theta$ (°/с)", fontsize=8)
                if i == 0:
                    ax.set_title(f"seed={sd}")
                if i == nrows - 1:
                    ax.set_xlabel(r"$\theta$, °")
                ax.grid(True, alpha=0.3)
        fig3.suptitle("Фазовые портреты по seed")
        fig3.tight_layout()
        p_multi = args.out / "17_phase_portrait_seeds_grid.png"
        fig3.savefig(p_multi, dpi=150)
        plt.close(fig3)

    env_classic.close()
    env_ppo.close()
    print("Saved:", p_grid.resolve())
    print("Saved:", p_overlay.resolve())
    if len(args.seeds) > 1:
        print("Saved:", p_multi.resolve())


if __name__ == "__main__":
    main()
