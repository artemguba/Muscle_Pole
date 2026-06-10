"""
Временные ряды θ(t) и θ̇(t) для PID / нечёткий / PPO на одной среде балансировки.

Запуск из new_project/:
  python experiments/plot_balance_timeseries_controllers.py
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
FIG = EXP_DIR / "figures"
FIG_DATA = EXP_DIR / "figure_data"
VAULT_FIG = Path(r"C:\Users\vvguba\OneDrive\Документы\Obsidian Vault\Muscle_Pole\figures")
for p in (ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
FIG_DATA.mkdir(parents=True, exist_ok=True)

from classic_controllers import DiscretePIDController, FuzzyBalanceController  # noqa: E402
from plot_balance_phase_portrait import (  # noqa: E402
    _PpoCfg,
    _load_agent,
    _load_results,
    _make_env_from_results,
    rollout_balance,
)
from run_experiments import rollout_env  # noqa: E402

DEFAULT_PPO_RUN = EXP_DIR / "runs" / "balance_train_20260602_232938"
COLORS = {"PID": "#4a90d9", "Нечёткий": "#e6a23c", "PPO": "#2ca02c"}


def _plot_grid(
    rolls: dict[str, dict],
    dt_s: float,
    seed: int,
    theta_thr: float,
    out_png: Path,
    subtitle: str,
) -> None:
    names = list(rolls.keys())
    fig, axes = plt.subplots(2, len(names), figsize=(4.5 * len(names), 6.5), sharex=True)
    if len(names) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for j, name in enumerate(names):
        roll = rolls[name]
        n = len(roll["theta"])
        t = np.arange(n, dtype=float) * dt_s
        th = np.degrees(roll["theta"])
        wd = np.degrees(roll["theta_dot"])
        c = COLORS.get(name, "#333")

        ax0 = axes[0, j]
        ax0.plot(t, th, lw=0.9, color=c)
        ax0.axhline(0, color="k", lw=0.35, alpha=0.35)
        ax0.axhline(theta_thr, color="r", ls="--", lw=0.7, alpha=0.45)
        ax0.axhline(-theta_thr, color="r", ls="--", lw=0.7, alpha=0.45)
        ax0.set_title(f"{name}\nL={roll['length']} шаг")
        ax0.set_ylabel(r"$\theta$, °")
        ax0.grid(True, alpha=0.3)

        ax1 = axes[1, j]
        ax1.plot(t, wd, lw=0.9, color=c)
        ax1.axhline(0, color="k", lw=0.35, alpha=0.35)
        ax1.set_ylabel(r"$\dot\theta$, °/с")
        ax1.set_xlabel("время, с")
        ax1.grid(True, alpha=0.3)

    fig.suptitle(
        f"θ(t) и θ̇(t): PID / нечёткий / PPO (seed={seed}, dt={dt_s*1000:.0f} мс, ±{theta_thr:.0f}°)\n{subtitle}",
        fontsize=11,
    )
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _plot_overlay(rolls: dict[str, dict], dt_s: float, seed: int, theta_thr: float, out_png: Path) -> None:
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for name, roll in rolls.items():
        t = np.arange(len(roll["theta"])) * dt_s
        c = COLORS.get(name, "#333")
        ax0.plot(t, np.degrees(roll["theta"]), lw=0.9, alpha=0.9, color=c, label=f"{name} (L={roll['length']})")
        ax1.plot(t, np.degrees(roll["theta_dot"]), lw=0.9, alpha=0.9, color=c, label=name)
    for ax in (ax0, ax1):
        ax.axhline(0, color="k", lw=0.35, alpha=0.35)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    ax0.axhline(theta_thr, color="r", ls="--", lw=0.7, alpha=0.45)
    ax0.axhline(-theta_thr, color="r", ls="--", lw=0.7, alpha=0.45)
    ax0.set_ylabel(r"$\theta$, °")
    ax1.set_ylabel(r"$\dot\theta$, °/с")
    ax1.set_xlabel("время, с")
    ax0.set_title(f"Наложение регуляторов (seed={seed})")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _save_csv(path: Path, seed: int, dt_s: float, rolls: dict[str, dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["controller", "seed", "step", "t_s", "theta_deg", "theta_dot_deg_s", "length"],
        )
        w.writeheader()
        for name, roll in rolls.items():
            for i in range(len(roll["theta"])):
                w.writerow(
                    {
                        "controller": name,
                        "seed": seed,
                        "step": i,
                        "t_s": float(i * dt_s),
                        "theta_deg": float(np.degrees(roll["theta"][i])),
                        "theta_dot_deg_s": float(np.degrees(roll["theta_dot"][i])),
                        "length": int(roll["length"]),
                    }
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo-run", type=Path, default=DEFAULT_PPO_RUN)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--output-prefix", type=str, default="35")
    args = ap.parse_args()

    res = _load_results(args.ppo_run)
    env = _make_env_from_results(res)
    dt_s = float(env.tau)
    theta_thr = float(res["env"]["theta_threshold_deg"])
    cv = float(res.get("velocity_penalty_coef", res["reward"].get("velocity_penalty_coef", 0.007)))

    pid = DiscretePIDController()
    fuzz = FuzzyBalanceController()
    agent = _load_agent(
        env,
        args.ppo_run / "models" / "ppo_balance.pth",
        args.ppo_run / "models" / "ppo_balance.pt",
        int(res.get("train_steps", 80_000)),
        False,
    )

    rolls = {
        "PID": rollout_env(pid, env, max_steps=args.max_steps, seed=args.seed),
        "Нечёткий": rollout_env(fuzz, env, max_steps=args.max_steps, seed=args.seed),
        "PPO": rollout_balance(agent, env, args.max_steps, args.seed),
    }
    env.close()

    subtitle = (
        f"N={res['env']['muscle_N']}, w={res['env']['muscle_w']}, PPO c_v={cv:g}"
    )
    pref = str(args.output_prefix)
    p_grid = FIG / f"{pref}_timeseries_pid_fuzzy_ppo_grid.png"
    p_ov = FIG / f"{pref}_timeseries_pid_fuzzy_ppo_overlay.png"
    _plot_grid(rolls, dt_s, args.seed, theta_thr, p_grid, subtitle)
    _plot_overlay(rolls, dt_s, args.seed, theta_thr, p_ov)
    _save_csv(FIG_DATA / f"{pref}_timeseries_pid_fuzzy_ppo.csv", args.seed, dt_s, rolls)

    VAULT_FIG.mkdir(parents=True, exist_ok=True)
    for p in (p_grid, p_ov):
        (VAULT_FIG / p.name).write_bytes(p.read_bytes())

    print(f"seed={args.seed}, T={args.max_steps * dt_s:.1f} s")
    for name, roll in rolls.items():
        th = np.degrees(roll["theta"])
        wd = np.degrees(roll["theta_dot"])
        print(
            f"  {name:10s} L={roll['length']:4d}  "
            f"theta [{th.min():+.2f}, {th.max():+.2f}] mean={th.mean():+.2f} deg  "
            f"|theta_dot|_max={np.max(np.abs(wd)):.1f} deg/s"
        )
    print("Сохранено:", p_grid, p_ov)


if __name__ == "__main__":
    main()
