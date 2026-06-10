"""
Фазовый портрет (θ, θ̇) для обученной политики балансировки (train_balance_policy).

Запуск из new_project/:
  python experiments/plot_balance_phase_portrait.py
  python experiments/plot_balance_phase_portrait.py --recalibrate
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
FIG = EXP_DIR / "figures"
FIG_DATA = EXP_DIR / "figure_data"
for p in (ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
FIG_DATA.mkdir(parents=True, exist_ok=True)

from agents import PPOAgent  # noqa: E402
from environment import MusclePoleEnvWithData, RewardConfig  # noqa: E402
from ppo_checkpoint import freeze_running_stats, load_ppo_agent, save_ppo_agent  # noqa: E402
from train_balance_policy import _reset, eval_policy  # noqa: E402

DEFAULT_RUN = EXP_DIR / "runs" / "balance_train_20260602_164300"
DEFAULT_MODEL = DEFAULT_RUN / "models" / "ppo_balance.pth"


class _PpoCfg:
    lr = 3e-4
    entropy_coef = 0.02
    clip_epsilon = 0.2
    update_epochs = 4
    batch_size = 256
    gamma = 0.99
    gae_lambda = 0.95


def _load_results(run_dir: Path) -> dict:
    p = run_dir / "results.json"
    if not p.is_file():
        raise FileNotFoundError(f"Нет {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _make_env_from_results(res: dict) -> MusclePoleEnvWithData:
    env_kw = dict(res["env"])
    reward = RewardConfig(**res["reward"])
    return MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        include_muscle_internal=False,
        include_neuron_state=False,
        reward_config=reward,
        **env_kw,
    )


def _warmup_stats(env: MusclePoleEnvWithData, agent: PPOAgent, steps: int) -> None:
    """Greedy-прогон для восстановления running mean/std (как при обучении)."""
    obs = _reset(env, 0)
    agent.network.eval()
    for i in range(int(steps)):
        with torch.no_grad():
            ns = agent.normalize_state(np.asarray(obs, dtype=np.float32))
            st = torch.FloatTensor(ns).unsqueeze(0)
            probs, _ = agent.network(st)
            a = int(torch.argmax(probs).item())
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            obs = _reset(env, i + 1)
        if (i + 1) % 20000 == 0:
            print(f"  warmup {i + 1}/{steps}")


def _load_agent(
    env: MusclePoleEnvWithData,
    model_path: Path,
    full_ckpt: Path,
    warmup_steps: int,
    recalibrate: bool,
) -> PPOAgent:
    if full_ckpt.is_file() and not recalibrate:
        agent = load_ppo_agent(env, full_ckpt, _PpoCfg())
        freeze_running_stats(agent)
        return agent

    agent = PPOAgent(env, lr=3e-4, entropy_coef=0.02, clip_epsilon=0.2, batch_size=256)
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "network" in ckpt:
        agent.network.load_state_dict(ckpt["network"])
        if "state_mean" in ckpt and not recalibrate:
            agent.state_mean = np.asarray(ckpt["state_mean"], dtype=np.float32)
            agent.state_std = np.asarray(ckpt["state_std"], dtype=np.float32)
            agent.state_count = float(ckpt.get("state_count", 1.0))
            freeze_running_stats(agent)
            return agent
    else:
        agent.network.load_state_dict(ckpt)

    if warmup_steps > 0:
        print(f"Калибровка нормализации: {warmup_steps} greedy-шагов...")
        _warmup_stats(env, agent, warmup_steps)
    freeze_running_stats(agent)
    save_ppo_agent(agent, full_ckpt)
    return agent


def rollout_balance(agent: PPOAgent, env: MusclePoleEnvWithData, max_steps: int, seed: int) -> dict:
    obs = _reset(env, seed)
    thetas, theta_dots = [], []
    total_r = 0.0
    agent.network.eval()
    for _ in range(max_steps):
        with torch.no_grad():
            ns = agent.normalize_state(np.asarray(obs, dtype=np.float32))
            st = torch.FloatTensor(ns).unsqueeze(0)
            probs, _ = agent.network(st)
            a = int(torch.argmax(probs).item())
        obs, r, term, trunc, _ = env.step(a)
        total_r += r
        thetas.append(float(obs[0]))
        theta_dots.append(float(obs[1]))
        if term or trunc:
            break
    return {
        "length": len(thetas),
        "reward": total_r,
        "theta": np.array(thetas),
        "theta_dot": np.array(theta_dots),
    }


def _plot_one(roll: dict, theta_thr_deg: float, title: str, ax, color: str = "#2ca02c") -> None:
    td = np.degrees(roll["theta"])
    wd = np.degrees(roll["theta_dot"])
    ax.plot(td, wd, lw=1.2, color=color, alpha=0.9)
    ax.scatter(td[0], wd[0], color="k", s=36, zorder=5, marker="o")
    ax.scatter(td[-1], wd[-1], color="red", s=36, zorder=5, marker="x")
    ax.axhline(0, color="k", lw=0.35, alpha=0.3)
    ax.axvline(0, color="k", lw=0.35, alpha=0.3)
    ax.axvline(theta_thr_deg, color="r", ls="--", lw=0.8, alpha=0.5)
    ax.axvline(-theta_thr_deg, color="r", ls="--", lw=0.8, alpha=0.5)
    ax.set_xlabel(r"$\theta$, °")
    ax.set_ylabel(r"$\dot\theta$, °/с")
    ax.set_title(f"{title}\nL={roll['length']} шаг, R={roll['reward']:.1f}")
    ax.grid(True, alpha=0.3)


def _save_rolls_csv(stem: str, rolls: list[tuple[int, dict]]) -> Path:
    p = FIG_DATA / f"{stem}.csv"
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["seed", "step", "theta_deg", "theta_dot_deg_s", "roll_length", "roll_reward"],
        )
        w.writeheader()
        for seed, roll in rolls:
            td = np.degrees(roll["theta"])
            wd = np.degrees(roll["theta_dot"])
            for i in range(len(td)):
                w.writerow(
                    {
                        "seed": int(seed),
                        "step": int(i),
                        "theta_deg": float(td[i]),
                        "theta_dot_deg_s": float(wd[i]),
                        "roll_length": int(roll["length"]),
                        "roll_reward": float(roll["reward"]),
                    }
                )
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 3, 7, 11])
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument(
        "--output-prefix",
        type=str,
        default="26",
        help="префикс имени файла: например 26 или 27",
    )
    ap.add_argument(
        "--warmup",
        type=int,
        default=None,
        help="шаги калибровки нормализации (по умолчанию train_steps из results.json)",
    )
    ap.add_argument("--recalibrate", action="store_true", help="пересчитать mean/std, игнорируя .pt")
    args = ap.parse_args()

    res = _load_results(args.run_dir)
    env = _make_env_from_results(res)
    model_path = args.model or Path(res.get("model", DEFAULT_MODEL))
    if not model_path.is_file():
        model_path = args.run_dir / "models" / "ppo_balance.pth"
    full_ckpt = model_path.with_suffix(".pt")
    warmup = int(args.warmup if args.warmup is not None else res.get("train_steps", 80_000))

    agent = _load_agent(env, model_path, full_ckpt, warmup, args.recalibrate)
    metrics = eval_policy(env, agent, list(range(5)), max_steps=args.max_steps)
    print(f"Проверка eval (5 seed): mean_len={metrics['mean_len']:.0f}")

    theta_thr = float(res["env"].get("theta_threshold_deg", 60.0))
    rolls = [(sd, rollout_balance(agent, env, args.max_steps, sd)) for sd in args.seeds]
    env.close()

    FIG.mkdir(parents=True, exist_ok=True)
    out_run = args.run_dir / "figures"
    out_run.mkdir(parents=True, exist_ok=True)

    sd0, r0 = rolls[0]
    fig, ax = plt.subplots(figsize=(7, 6))
    _plot_one(
        r0,
        theta_thr,
        f"PPO балансировка (seed={sd0})\n"
        f"N={res['env']['muscle_N']}, w={res['env']['muscle_w']}, θ_end={theta_thr}°",
        ax,
    )
    fig.tight_layout()
    pref = str(args.output_prefix)
    p1 = FIG / f"{pref}_phase_portrait_balance_ppo.png"
    p1_run = out_run / "phase_portrait_balance_ppo.png"
    fig.savefig(p1, dpi=150)
    fig.savefig(p1_run, dpi=150)
    plt.close(fig)
    _save_rolls_csv(f"{pref}_phase_portrait_balance_ppo", [(sd0, r0)])

    fig2, ax2 = plt.subplots(figsize=(8, 6.5))
    cmap = plt.cm.viridis(np.linspace(0.15, 0.9, len(rolls)))
    for (sd, roll), c in zip(rolls, cmap):
        td = np.degrees(roll["theta"])
        wd = np.degrees(roll["theta_dot"])
        ax2.plot(td, wd, lw=1.1, color=c, alpha=0.85, label=f"seed {sd} (L={roll['length']})")
    t0, w0 = np.degrees(rolls[0][1]["theta"]), np.degrees(rolls[0][1]["theta_dot"])
    ax2.scatter(t0[0], w0[0], c="k", s=40, zorder=6, marker="o", label="старт")
    ax2.axvline(theta_thr, color="r", ls="--", lw=1, alpha=0.6, label=f"±{theta_thr}°")
    ax2.axvline(-theta_thr, color="r", ls="--", lw=1, alpha=0.6)
    ax2.set_xlabel(r"$\theta$, °")
    ax2.set_ylabel(r"$\dot\theta$, °/с")
    ax2.set_title("Фазовый портрет: обученная PPO-политика балансировки")
    ax2.legend(loc="best", fontsize=8)
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    p2 = FIG / f"{pref}_phase_portrait_balance_ppo_overlay.png"
    p2_run = out_run / "phase_portrait_balance_ppo_overlay.png"
    fig2.savefig(p2, dpi=150)
    fig2.savefig(p2_run, dpi=150)
    plt.close(fig2)
    _save_rolls_csv(f"{pref}_phase_portrait_balance_ppo_overlay", rolls)

    if len(rolls) > 1:
        n = len(rolls)
        fig3, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.8), sharex=True, sharey=True)
        if n == 1:
            axes = [axes]
        for ax, (sd, roll) in zip(axes, rolls):
            _plot_one(roll, theta_thr, f"seed={sd}", ax)
        fig3.suptitle("PPO балансировка: фазовые портреты по seed", fontsize=11)
        fig3.tight_layout()
        p3 = FIG / f"{pref}_phase_portrait_balance_ppo_seeds.png"
        fig3.savefig(p3, dpi=150)
        plt.close(fig3)
        _save_rolls_csv(f"{pref}_phase_portrait_balance_ppo_seeds", rolls)

    print("Сохранено:")
    print(" ", p1)
    print(" ", p2)
    if len(rolls) > 1:
        print(" ", p3)
    print("Чекпоинт:", full_ckpt)


if __name__ == "__main__":
    main()
