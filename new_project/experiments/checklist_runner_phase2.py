"""
Фаза 2 чек-листа: action space B (много уровней тока) и C (сетка I_L×I_R).

Запуск (из new_project/):
  python experiments/checklist_runner_phase2.py --steps 30000 --seeds 15
  # длинное обучение + широкий горизонт оценки (см. --eval-max-steps):
  python experiments/checklist_runner_phase2.py --steps 100000 --seeds 20 --eval-max-steps 2000

Результаты: experiments/runs/<timestamp>/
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

from environment import (  # noqa: E402
    MusclePoleEnvWithData,
    NINE_CURRENT_LEVELS,
    RewardConfig,
)
from agents import PPOAgent  # noqa: E402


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
    ep_reward = 0.0
    for _ in range(int(steps)):
        a, lp, v = agent.select_action(obs)
        nxt, r, term, trunc, _ = env.step(int(a))
        agent.store_transition(obs, a, lp, v, r, term)
        obs = nxt
        ep_reward += r
        if term or trunc:
            agent.update(last_value=0.0)
            obs = env.reset()
            ep_reward = 0.0
            agent.reset_buffer()
    agent.update(last_value=0.0)
    agent.reset_buffer()
    return agent


def eval_policy(env: MusclePoleEnvWithData, agent: PPOAgent, seeds: list[int], max_steps: int = 600) -> dict:
    lengths = []
    mean_abs_theta = []
    mean_abs_force = []
    n_act = env.action_space.n
    action_hist = np.zeros(n_act, dtype=np.int64)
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
        lengths.append(len(thetas))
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
    }


def run_one(
    out_dir: Path,
    tag: str,
    steps: int,
    eval_seeds: list[int],
    obs_cfg: ObsConfig,
    reward_cfg: RewardConfig,
    ppo_cfg: PPOConfig,
    env_kwargs: dict | None = None,
    train_seed: int = 0,
    eval_max_steps: int = 600,
) -> dict:
    env_kwargs = dict(env_kwargs or {})
    env = MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=obs_cfg.include_muscle_state,
        include_muscle_internal=obs_cfg.include_muscle_internal,
        include_neuron_state=obs_cfg.include_neuron_state,
        include_theta_integral=obs_cfg.include_theta_integral,
        reward_config=reward_cfg,
        **env_kwargs,
    )
    agent = train_ppo(env, steps=steps, cfg=ppo_cfg, train_seed=train_seed)
    metrics = eval_policy(env, agent, seeds=eval_seeds, max_steps=eval_max_steps)
    torch.save(agent.network.state_dict(), out_dir / f"{tag}.pth")
    env.close()
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000, help="Число шагов среды при обучении PPO (не длина эпизода).")
    ap.add_argument("--seeds", type=int, default=15, help="Сколько фиксированных seed для финальной оценки (0..seeds-1).")
    ap.add_argument(
        "--eval-max-steps",
        type=int,
        default=600,
        help="Верхняя граница длины эпизода при оценке (эпизод всё равно кончается при падении).",
    )
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = EXP_DIR / "runs" / f"phase2_{stamp}"
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    eval_seeds = list(range(int(args.seeds)))

    O2 = ObsConfig(include_muscle_state=True, include_theta_integral=False)
    O4 = ObsConfig(include_muscle_state=True, include_neuron_state=True, include_theta_integral=True)

    R0 = RewardConfig(
        angle_scale=1.8,
        velocity_penalty_coef=0.0008,
        effort_penalty_coef=0.0004,
        survival_bonus=0.12,
        survival_deg=6.0,
        upright_bonus_per_step=0.015,
        termination_penalty=-2.0,
    )

    P0 = PPOConfig(lr=3e-4, entropy_coef=0.02, clip_epsilon=0.2)
    P_lr = PPOConfig(lr=1e-4, entropy_coef=0.02, clip_epsilon=0.2)
    P_clip = PPOConfig(lr=3e-4, entropy_coef=0.02, clip_epsilon=0.1)

    # Три уровня для сетки 3×3 (вариант C)
    grid3_levels = (90.0, 230.0, 400.0)

    grid = [
        # B: много уровней, поочерёдно лев/прав
        ("B_alt_O2_R0", O2, R0, P0, {"current_levels": NINE_CURRENT_LEVELS, "action_layout": "alternate"}),
        ("B_alt_O4_R0", O4, R0, P0, {"current_levels": NINE_CURRENT_LEVELS, "action_layout": "alternate"}),
        # C: сетка I_L×I_R
        ("C_grid_O2_R0", O2, R0, P0, {"current_levels": grid3_levels, "action_layout": "grid", "grid_side": 3}),
        ("C_grid_O4_R0", O4, R0, P0, {"current_levels": grid3_levels, "action_layout": "grid", "grid_side": 3}),
        # PPO ось: лучший по прошлому sweep — O4; сравним lr и clip
        ("O4_R0_P_lr", O4, R0, P_lr, {"syn_tau": 0.12, "u_gain": 0.35}),
        ("O4_R0_P_clip", O4, R0, P_clip, {"syn_tau": 0.12, "u_gain": 0.35}),
    ]

    results: dict = {}
    for tag, oc, rc, pc, ek in grid:
        print(f"[PHASE2] {tag}")
        m = run_one(
            out_dir=out / "models",
            tag=tag,
            steps=int(args.steps),
            eval_seeds=eval_seeds,
            obs_cfg=oc,
            reward_cfg=rc,
            ppo_cfg=pc,
            env_kwargs=ek,
            train_seed=0,
            eval_max_steps=int(args.eval_max_steps),
        )
        results[tag] = {
            "obs": asdict(oc),
            "reward": asdict(rc),
            "ppo": asdict(pc),
            "env": ek,
            "run": {"train_steps": int(args.steps), "eval_max_steps": int(args.eval_max_steps), "n_eval_seeds": len(eval_seeds)},
            "metrics": m,
        }

    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    tags = list(results.keys())
    means = [results[t]["metrics"]["mean_len"] for t in tags]
    stds = [results[t]["metrics"]["std_len"] for t in tags]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(np.arange(len(tags)), means, yerr=stds, capsize=5)
    ax.set_xticks(np.arange(len(tags)))
    ax.set_xticklabels(tags, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("mean_len")
    ax.set_title(f"Phase2 train_steps={args.steps} eval_cap={args.eval_max_steps} seeds={args.seeds}")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "phase2_mean_len.png", dpi=150)
    plt.close(fig)
    print("Done:", out)


if __name__ == "__main__":
    main()
