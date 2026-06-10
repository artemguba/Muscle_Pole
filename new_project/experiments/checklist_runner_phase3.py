"""
Чек-лист phase3: PPO batch_size / update_epochs (C_grid + O2),
калибровка B/C (графики через run_experiments), классика vs лучший PPO (по умолчанию `--compare-seeds 50`).

Запуск (из new_project/):
  python experiments/checklist_runner_phase3.py --steps 60000 --seeds 20 --eval-max-steps 2000
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
for p in (ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from classic_controllers import DiscretePIDController, FuzzyBalanceController  # noqa: E402
from environment import MusclePoleEnvWithData, RewardConfig  # noqa: E402
from agents import PPOAgent  # noqa: E402
from ppo_checkpoint import freeze_running_stats, load_ppo_agent, save_ppo_agent  # noqa: E402
from run_experiments import rollout_random  # noqa: E402


@dataclass(frozen=True)
class ObsConfig:
    include_muscle_state: bool = True
    include_muscle_internal: bool = False
    include_neuron_state: bool = False
    include_theta_integral: bool = False


@dataclass(frozen=True)
class PPOConfig:
    lr: float = 3e-4
    entropy_coef: float = 0.02
    clip_epsilon: float = 0.2
    update_epochs: int = 4
    batch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95


def _reset(env, seed: int):
    try:
        return env.reset(seed=seed)
    except TypeError:
        if hasattr(env, "seed"):
            env.seed(seed)
        return env.reset()


def train_ppo(env: MusclePoleEnvWithData, steps: int, cfg: PPOConfig, train_seed: int = 0) -> PPOAgent:
    np.random.seed(train_seed)
    torch.manual_seed(train_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_seed)
    agent = PPOAgent(
        env,
        lr=cfg.lr,
        entropy_coef=cfg.entropy_coef,
        clip_epsilon=cfg.clip_epsilon,
        update_epochs=cfg.update_epochs,
        batch_size=cfg.batch_size,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
    )
    obs = env.reset()
    for _ in range(int(steps)):
        a, lp, v = agent.select_action(obs)
        nxt, r, term, trunc, _ = env.step(int(a))
        agent.store_transition(obs, a, lp, v, r, term)
        obs = nxt
        if term or trunc:
            agent.update(last_value=0.0)
            obs = env.reset()
            agent.reset_buffer()
    agent.update(last_value=0.0)
    agent.reset_buffer()
    return agent


def eval_policy_greedy(
    env: MusclePoleEnvWithData,
    agent: PPOAgent,
    seeds: list[int],
    max_steps: int = 2000,
) -> dict:
    lengths = []
    mean_abs_theta = []
    mean_abs_force = []
    n_act = env.action_space.n
    action_hist = np.zeros(n_act, dtype=np.int64)
    per_seed_lengths: list[int] = []
    agent.network.eval()
    for sd in seeds:
        obs = _reset(env, sd)
        thetas = []
        forces = []
        for _ in range(max_steps):
            with torch.no_grad():
                ns = agent.normalize_state(obs)
                st = torch.FloatTensor(ns).unsqueeze(0)
                probs, _ = agent.network(st)
                a = int(torch.argmax(probs).item())
            obs, _, term, trunc, _ = env.step(a)
            if 0 <= a < n_act:
                action_hist[a] += 1
            thetas.append(float(obs[0]))
            forces.append(float(env.episode_forces[-1] if env.episode_forces else 0.0))
            if term or trunc:
                break
        L = len(thetas)
        lengths.append(L)
        per_seed_lengths.append(L)
        mean_abs_theta.append(float(np.mean(np.abs(thetas))) if thetas else 0.0)
        mean_abs_force.append(float(np.mean(np.abs(forces))) if forces else 0.0)
    return {
        "n_seeds": len(seeds),
        "mean_len": float(np.mean(lengths)),
        "std_len": float(np.std(lengths)),
        "mean_abs_theta": float(np.mean(mean_abs_theta)),
        "mean_abs_force": float(np.mean(mean_abs_force)),
        "action_hist": action_hist.tolist(),
        "n_actions": n_act,
        "lengths_per_seed": per_seed_lengths,
    }


def eval_random_lengths(env: MusclePoleEnvWithData, seeds: list[int], max_steps: int = 2000) -> dict:
    lens = []
    for sd in seeds:
        r = rollout_random(env, max_steps=max_steps, seed=sd)
        lens.append(r["length"])
    return {
        "mean_len": float(np.mean(lens)),
        "std_len": float(np.std(lens)),
        "lengths_per_seed": lens,
    }


def eval_classic(env: MusclePoleEnvWithData, controller, seeds: list[int], max_steps: int = 2000) -> dict:
    lens = []
    for sd in seeds:
        _reset(env, sd)
        if hasattr(controller, "reset"):
            controller.reset()
        n = 0
        for _ in range(max_steps):
            th, wd = float(env.state[0]), float(env.state[1])
            if isinstance(controller, DiscretePIDController):
                a = controller(th, wd, env.tau)
            else:
                a = controller(th, wd, env.theta_threshold_radians, env.max_angular_velocity)
            _, _, term, trunc, _ = env.step(int(a))
            n += 1
            if term or trunc:
                break
        lens.append(n)
    return {
        "mean_len": float(np.mean(lens)),
        "std_len": float(np.std(lens)),
        "lengths_per_seed": lens,
    }


def rollout_greedy_record(env: MusclePoleEnvWithData, agent: PPOAgent, seed: int, max_steps: int = 2000) -> dict:
    """Один эпизод с логами episode_data (диагностика u, спайки)."""
    freeze_running_stats(agent)
    obs = _reset(env, seed)
    agent.network.eval()
    actions: list[int] = []
    for _ in range(max_steps):
        with torch.no_grad():
            ns = agent.normalize_state(obs)
            st = torch.FloatTensor(ns).unsqueeze(0)
            probs, _ = agent.network(st)
            a = int(torch.argmax(probs).item())
        actions.append(a)
        obs, _, term, trunc, _ = env.step(int(a))
        if term or trunc:
            break
    d = env.episode_data
    t_axis = np.arange(len(d)) * env.tau
    u_l = [row["u_left"] for row in d]
    u_r = [row["u_right"] for row in d]
    sp1 = [float(row["spike1"]) for row in d]
    sp2 = [float(row["spike2"]) for row in d]
    return {"t": t_axis, "u_l": u_l, "u_r": u_r, "sp1": sp1, "sp2": sp2, "actions": actions, "length": len(d)}


def plot_diagnostic(fig_dir: Path, data: dict, tag: str):
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    t = data["t"]
    axes[0].step(t, data["actions"], where="post")
    axes[0].set_ylabel("action")
    axes[0].set_title(f"Диагностика greedy rollout: {tag}")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(t, data["u_l"], label="u_left")
    axes[1].plot(t, data["u_r"], label="u_right")
    axes[1].set_ylabel("u(t)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    axes[2].step(t, data["sp1"], where="post", label="spike L")
    axes[2].step(t, data["sp2"], where="post", label="spike R")
    axes[2].set_ylabel("спайк")
    axes[2].set_xlabel("t, с")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)
    fig.tight_layout()
    p = fig_dir / "12_diagnostic_rollout.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def plot_action_hist(fig_dir: Path, hist: list[int], n_actions: int, tag: str, n_episodes: int):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(np.arange(n_actions), hist)
    ax.set_xlabel("action")
    ax.set_ylabel(f"count ({n_episodes} eval episodes, greedy)")
    ax.set_title(f"Гистограмма действий (greedy): {tag}")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    p = fig_dir / "13_action_histogram.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--seeds", type=int, default=20, help="seed для оценки PPO (0..seeds-1)")
    ap.add_argument("--compare-seeds", type=int, default=50, help="seed для сравнения классика vs лучший PPO")
    ap.add_argument("--eval-max-steps", type=int, default=2000)
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = EXP_DIR / "runs" / f"phase3_{stamp}"
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    eval_seeds = list(range(int(args.seeds)))
    cmp_seeds = list(range(int(args.compare_seeds)))

    O2 = ObsConfig(include_muscle_state=True, include_theta_integral=False)
    R0 = RewardConfig(
        angle_scale=1.8,
        velocity_penalty_coef=0.0008,
        effort_penalty_coef=0.0004,
        survival_bonus=0.12,
        survival_deg=6.0,
        upright_bonus_per_step=0.015,
        termination_penalty=-2.0,
    )
    grid3_levels = (90.0, 230.0, 400.0)
    env_kw = {"current_levels": grid3_levels, "action_layout": "grid", "grid_side": 3}

    P0 = PPOConfig(lr=3e-4, entropy_coef=0.02, clip_epsilon=0.2, update_epochs=4, batch_size=256)
    P_bs128 = PPOConfig(lr=3e-4, entropy_coef=0.02, clip_epsilon=0.2, update_epochs=4, batch_size=128)
    P_bs512 = PPOConfig(lr=3e-4, entropy_coef=0.02, clip_epsilon=0.2, update_epochs=4, batch_size=512)
    P_ue8 = PPOConfig(lr=3e-4, entropy_coef=0.02, clip_epsilon=0.2, update_epochs=8, batch_size=256)

    grid = [
        ("C_grid_O2_bs256_baseline", P0),
        ("C_grid_O2_bs128", P_bs128),
        ("C_grid_O2_bs512", P_bs512),
        ("C_grid_O2_ue8", P_ue8),
    ]

    results: dict = {}
    best_tag = None
    best_mean = -1.0

    for tag, pc in grid:
        print(f"[PHASE3] train {tag}")
        env = MusclePoleEnvWithData(
            render_mode=None,
            include_muscle_state=O2.include_muscle_state,
            include_muscle_internal=O2.include_muscle_internal,
            include_neuron_state=O2.include_neuron_state,
            include_theta_integral=O2.include_theta_integral,
            reward_config=R0,
            **env_kw,
        )
        agent = train_ppo(env, steps=int(args.steps), cfg=pc, train_seed=0)
        save_ppo_agent(agent, out / "models" / f"{tag}.pt")
        m = eval_policy_greedy(env, agent, seeds=eval_seeds, max_steps=int(args.eval_max_steps))
        env.close()
        results[tag] = {
            "obs": asdict(O2),
            "reward": asdict(R0),
            "ppo": asdict(pc),
            "env": env_kw,
            "run": {
                "train_steps": int(args.steps),
                "eval_max_steps": int(args.eval_max_steps),
                "n_eval_seeds": len(eval_seeds),
            },
            "metrics": m,
        }
        if m["mean_len"] > best_mean:
            best_mean = m["mean_len"]
            best_tag = tag

    # Классика: отдельная среда с 11 действиями (default)
    print("[PHASE3] classic PID / fuzzy")
    env_c = MusclePoleEnvWithData(render_mode=None, include_muscle_state=True, reward_config=R0)
    pid = DiscretePIDController()
    fuzz = FuzzyBalanceController()
    pid_m = eval_classic(env_c, pid, cmp_seeds, max_steps=int(args.eval_max_steps))
    fz_m = eval_classic(env_c, fuzz, cmp_seeds, max_steps=int(args.eval_max_steps))
    rnd_c_m = eval_random_lengths(env_c, cmp_seeds, max_steps=int(args.eval_max_steps))
    env_c.close()

    # Лучший PPO: загрузка и оценка на compare_seeds
    print(f"[PHASE3] best PPO reload {best_tag} -> {args.compare_seeds} seeds")
    env_b = MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        reward_config=R0,
        **env_kw,
    )
    pc_best = PPOConfig(**results[best_tag]["ppo"])
    agent_b = load_ppo_agent(env_b, out / "models" / f"{best_tag}.pt", pc_best)
    freeze_running_stats(agent_b)
    m_ppo50 = eval_policy_greedy(env_b, agent_b, seeds=cmp_seeds, max_steps=int(args.eval_max_steps))
    rnd_g_m = eval_random_lengths(env_b, cmp_seeds, max_steps=int(args.eval_max_steps))

    plot_action_hist(
        out / "figures",
        m_ppo50["action_hist"],
        m_ppo50["n_actions"],
        best_tag,
        n_episodes=len(cmp_seeds),
    )
    # Диагностика один эпизод
    env_d = MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        reward_config=R0,
        **env_kw,
    )
    agent_d = load_ppo_agent(env_d, out / "models" / f"{best_tag}.pt", pc_best)
    dr = rollout_greedy_record(env_d, agent_d, seed=0, max_steps=int(args.eval_max_steps))
    plot_diagnostic(out / "figures", dr, best_tag)
    env_d.close()

    comparison = {
        "classic_pid_50": pid_m,
        "classic_fuzzy_50": fz_m,
        "random_uniform_classic_11": rnd_c_m,
        "random_uniform_grid_10": rnd_g_m,
        "ppo_best_tag": best_tag,
        "ppo_best_50": {"mean_len": m_ppo50["mean_len"], "std_len": m_ppo50["std_len"], "metrics": m_ppo50},
    }
    (out / "comparison_eval.json").write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")

    results["_comparison_eval"] = comparison
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    tags = [t for t in results if not t.startswith("_")]
    means = [results[t]["metrics"]["mean_len"] for t in tags]
    stds = [results[t]["metrics"]["std_len"] for t in tags]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(np.arange(len(tags)), means, yerr=stds, capsize=5)
    ax.set_xticks(np.arange(len(tags)))
    ax.set_xticklabels(tags, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("mean_len")
    ax.set_title(f"Phase3 C_grid+O2: train={args.steps} eval_cap={args.eval_max_steps}")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "phase3_ppo_axes.png", dpi=150)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(10, 4))
    xb = np.arange(5)
    means_b = [
        pid_m["mean_len"],
        fz_m["mean_len"],
        rnd_c_m["mean_len"],
        m_ppo50["mean_len"],
        rnd_g_m["mean_len"],
    ]
    stds_b = [
        pid_m["std_len"],
        fz_m["std_len"],
        rnd_c_m["std_len"],
        m_ppo50["std_len"],
        rnd_g_m["std_len"],
    ]
    ax2.bar(
        xb,
        means_b,
        yerr=stds_b,
        capsize=4,
        color=["#4a90d9", "#e6a23c", "#888888", "#5cb85c", "#aaaaaa"],
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(
        ["PID", "Fuzzy", "Случайный\n(11)", f"PPO\n{best_tag}", "Случайный\n(сетка)"],
        fontsize=8,
    )
    ax2.set_ylabel("mean episode length")
    ax2.set_title(f"Регуляторы и случайный baseline (mean length, {args.compare_seeds} seeds)")
    ax2.grid(True, axis="y", alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(out / "figures" / "14_compare_classic_ppo.png", dpi=150)
    plt.close(fig2)

    env_b.close()
    print("Done:", out.resolve())


if __name__ == "__main__":
    main()
