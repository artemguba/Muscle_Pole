"""
Сравнение PID / нечёткий / PPO (балансировка) на одной среде MusclePoleEnvWithData.

Запуск из new_project/:
  python experiments/compare_balance_classic_ppo.py
  python experiments/compare_balance_classic_ppo.py --seeds 0 1 2 3 7 11
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
FIG = EXP_DIR / "figures"
VAULT_FIG = Path(r"C:\Users\vvguba\OneDrive\Документы\Obsidian Vault\Muscle_Pole\figures")
for p in (ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from classic_controllers import DiscretePIDController, FuzzyBalanceController  # noqa: E402
from checklist_runner_phase3 import eval_classic  # noqa: E402
from environment import MusclePoleEnvWithData, RewardConfig  # noqa: E402
from ppo_checkpoint import freeze_running_stats, load_ppo_agent  # noqa: E402
from plot_balance_phase_portrait import (  # noqa: E402
    _PpoCfg,
    _load_results,
    _make_env_from_results,
    rollout_balance,
)
from run_experiments import rollout_env  # noqa: E402
from train_balance_policy import eval_policy  # noqa: E402

DEFAULT_PPO_RUN = EXP_DIR / "runs" / "balance_train_20260602_232938"


def _rollout_stats(roll: dict) -> dict:
    th = np.degrees(roll["theta"])
    wd = np.degrees(roll["theta_dot"])
    return {
        "theta_std_deg": float(np.std(th)),
        "theta_range_deg": float(th.max() - th.min()),
        "theta_mean_deg": float(np.mean(th)),
        "max_abs_theta_dot_deg_s": float(np.max(np.abs(wd))),
        "mean_abs_theta_dot_deg_s": float(np.mean(np.abs(wd))),
        "reward": float(roll["reward"]),
        "length": int(roll["length"]),
    }


def _aggregate_stats(rolls: list[dict]) -> dict:
    keys = rolls[0].keys()
    out = {k: float(np.mean([r[k] for r in rolls])) for k in keys}
    return out


def eval_ppo(run_dir: Path, seeds: list[int], max_steps: int) -> dict:
    res = _load_results(run_dir)
    env = _make_env_from_results(res)
    agent = load_ppo_agent(env, run_dir / "models" / "ppo_balance.pt", _PpoCfg())
    freeze_running_stats(agent)
    m = eval_policy(env, agent, seeds, max_steps=max_steps)
    env.close()
    m["run_dir"] = str(run_dir)
    return m


def _plot_bar(metrics: dict, out: Path, theta_thr: float) -> None:
    names = list(metrics.keys())
    means = [metrics[k]["mean_len"] for k in names]
    stds = [metrics[k]["std_len"] for k in names]
    colors = ["#4a90d9", "#e6a23c", "#5cb85c", "#2ca02c"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(names))
    ax.bar(x, means, yerr=stds, capsize=5, color=colors[: len(names)], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylabel("средняя длина эпизода, шаг")
    ax.axhline(2000, color="gray", ls="--", lw=0.8, alpha=0.5, label="лимит eval 2000")
    ax.set_title(
        f"Балансировка: PID vs нечёткий vs PPO (θ_end={theta_thr:.0f}°, N=10000, w=25.5)"
    )
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _plot_phase_portraits(
    rolls: dict,
    seed: int,
    theta_thr: float,
    out_grid: Path,
    out_overlay: Path,
) -> None:
    names = list(rolls.keys())
    colors = {"PID": "#4a90d9", "Нечёткий": "#e6a23c"}

    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4), sharex=True, sharey=True)
    if len(names) == 1:
        axes = [axes]
    for ax, name in zip(axes, names):
        roll = rolls[name]
        td = np.degrees(roll["theta"])
        wd = np.degrees(roll["theta_dot"])
        c = colors.get(name, "#2ca02c" if "PPO" in name else "#333")
        ax.plot(td, wd, lw=1.1, color=c)
        ax.scatter(td[0], wd[0], c="k", s=30, zorder=5)
        ax.scatter(td[-1], wd[-1], c="red", s=30, marker="x", zorder=5)
        ax.axvline(theta_thr, color="r", ls="--", lw=0.7, alpha=0.5)
        ax.axvline(-theta_thr, color="r", ls="--", lw=0.7, alpha=0.5)
        ax.set_title(f"{name}\nL={roll['length']}, R={roll['reward']:.0f}")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(r"$\dot\theta$, °/с")
    for ax in axes:
        ax.set_xlabel(r"$\theta$, °")
    fig.suptitle(f"Фазовые портреты (seed={seed})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_grid, dpi=150)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(8, 5.5))
    for name, roll in rolls.items():
        td = np.degrees(roll["theta"])
        wd = np.degrees(roll["theta_dot"])
        c = colors.get(name, "#2ca02c" if "PPO" in name else "#333")
        ax2.plot(td, wd, lw=1.1, alpha=0.85, color=c, label=f"{name} (L={roll['length']})")
    ax2.axvline(theta_thr, color="r", ls="--", lw=0.8, alpha=0.5)
    ax2.axvline(-theta_thr, color="r", ls="--", lw=0.8, alpha=0.5)
    ax2.set_xlabel(r"$\theta$, °")
    ax2.set_ylabel(r"$\dot\theta$, °/с")
    ax2.legend(loc="best", fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_title(f"Наложение: PID / нечёткий / PPO (seed={seed})")
    fig2.tight_layout()
    fig2.savefig(out_overlay, dpi=150)
    plt.close(fig2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo-run", type=Path, default=DEFAULT_PPO_RUN)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--portrait-seed", type=int, default=0)
    ap.add_argument("--output-prefix", type=str, default="34")
    args = ap.parse_args()

    res = _load_results(args.ppo_run)
    theta_thr = float(res["env"]["theta_threshold_deg"])
    cv = float(res.get("velocity_penalty_coef", res["reward"].get("velocity_penalty_coef", 0.003)))
    ppo_label = f"PPO (c_v={cv:g})"
    env = _make_env_from_results(res)

    pid = DiscretePIDController()
    fuzz = FuzzyBalanceController()
    metrics = {
        "PID": eval_classic(env, pid, args.seeds, max_steps=args.max_steps),
        "Нечёткий": eval_classic(env, fuzz, args.seeds, max_steps=args.max_steps),
    }
    env.close()

    metrics[ppo_label] = eval_ppo(args.ppo_run, args.seeds, args.max_steps)

    # фазовые портреты и статистика по seed
    env2 = _make_env_from_results(res)
    agent = load_ppo_agent(env2, args.ppo_run / "models" / "ppo_balance.pt", _PpoCfg())
    freeze_running_stats(agent)
    rolls = {
        "PID": rollout_env(pid, env2, max_steps=args.max_steps, seed=args.portrait_seed),
        "Нечёткий": rollout_env(fuzz, env2, max_steps=args.max_steps, seed=args.portrait_seed),
        ppo_label: rollout_balance(agent, env2, args.max_steps, args.portrait_seed),
    }
    quality: dict[str, dict] = {}
    for label, ctrl, is_ppo in [
        ("PID", pid, False),
        ("Нечёткий", fuzz, False),
        (ppo_label, agent, True),
    ]:
        per_seed = []
        for sd in args.seeds:
            if is_ppo:
                r = rollout_balance(agent, env2, args.max_steps, sd)
            else:
                r = rollout_env(ctrl, env2, max_steps=args.max_steps, seed=sd)
            per_seed.append(_rollout_stats(r))
        quality[label] = _aggregate_stats(per_seed)
    env2.close()

    FIG.mkdir(parents=True, exist_ok=True)
    VAULT_FIG.mkdir(parents=True, exist_ok=True)
    pref = str(args.output_prefix)
    p_bar = FIG / f"{pref}_compare_balance_pid_fuzzy_ppo.png"
    p_grid = FIG / f"{pref}_phase_portrait_balance_pid_fuzzy_ppo.png"
    p_ov = FIG / f"{pref}_phase_portrait_balance_overlay.png"
    _plot_bar(metrics, p_bar, theta_thr)
    _plot_phase_portraits(rolls, args.portrait_seed, theta_thr, p_grid, p_ov)
    for p in (p_bar, p_grid, p_ov):
        (VAULT_FIG / p.name).write_bytes(p.read_bytes())

    out_json = {
        "env": res["env"],
        "reward": res["reward"],
        "ppo_run": str(args.ppo_run),
        "seeds": args.seeds,
        "max_steps": args.max_steps,
        "metrics": metrics,
        "portrait_seed": args.portrait_seed,
        "portrait_lengths": {k: int(v["length"]) for k, v in rolls.items()},
        "quality_mean_over_seeds": quality,
        "ppo_label": ppo_label,
    }
    jpath = EXP_DIR / "runs" / f"balance_comparison_pid_fuzzy_ppo_{pref}.json"
    jpath.write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.ppo_run.parent / "balance_comparison_pid_fuzzy_ppo.json").write_text(
        jpath.read_text(encoding="utf-8"), encoding="utf-8"
    )

    print("Сравнение (mean_len ± std_len):")
    for k, m in metrics.items():
        print(f"  {k:20s} {m['mean_len']:7.1f} ± {m['std_len']:.1f}")
    print("Качество (среднее по seed):")
    for k, q in quality.items():
        print(
            f"  {k:20s} theta_mean={q['theta_mean_deg']:+.2f} deg  "
            f"max|theta_dot|={q['max_abs_theta_dot_deg_s']:.1f} deg/s  L~{q['length']:.0f}"
        )
    print("Сохранено:", p_bar, p_grid, p_ov)
    print("JSON:", jpath)


if __name__ == "__main__":
    main()
