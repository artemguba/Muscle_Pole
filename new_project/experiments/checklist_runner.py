"""
Запуски по чек-листу: несколько конфигураций (наблюдения/награда/PPO) и сравнение.

Запуск (из `new_project/`):
  python experiments/checklist_runner.py --steps 60000 --seeds 30

Результаты пишутся в `experiments/runs/<timestamp>/`.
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

from environment import MusclePoleEnvWithData, RewardConfig  # noqa: E402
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


def train_ppo(env: MusclePoleEnvWithData, steps: int, cfg: PPOConfig) -> PPOAgent:
    # seed задаётся снаружи (для повторов), здесь не фиксируем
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
    episode_returns = []
    for _ in range(int(steps)):
        a, lp, v = agent.select_action(obs)
        nxt, r, term, trunc, _ = env.step(int(a))
        agent.store_transition(obs, a, lp, v, r, term)
        obs = nxt
        ep_reward += r
        if term or trunc:
            agent.update(last_value=0.0)
            episode_returns.append(float(ep_reward))
            obs = env.reset()
            ep_reward = 0.0
            agent.reset_buffer()
    # финальное обновление, если буфер непустой
    agent.update(last_value=0.0)
    agent.reset_buffer()
    return agent


def eval_policy(
    env: MusclePoleEnvWithData,
    agent: PPOAgent,
    seeds: list[int],
    max_steps: int = 600,
) -> dict:
    lengths = []
    mean_abs_theta = []
    mean_abs_force = []
    action_hist = np.zeros(env.action_space.n, dtype=np.int64)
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
) -> dict:
    np.random.seed(train_seed)
    torch.manual_seed(train_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_seed)
    env_kwargs = env_kwargs or {}
    env = MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=obs_cfg.include_muscle_state,
        include_muscle_internal=obs_cfg.include_muscle_internal,
        include_neuron_state=obs_cfg.include_neuron_state,
        include_theta_integral=obs_cfg.include_theta_integral,
        reward_config=reward_cfg,
        **env_kwargs,
    )
    agent = train_ppo(env, steps=steps, cfg=ppo_cfg)
    metrics = eval_policy(env, agent, seeds=eval_seeds)
    # сохраняем веса
    wpath = out_dir / f"{tag}.pth"
    torch.save(agent.network.state_dict(), wpath)
    env.close()
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60000, help="steps of env interaction per run")
    ap.add_argument("--seeds", type=int, default=30, help="number of eval seeds")
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = EXP_DIR / "runs" / stamp
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    eval_seeds = list(range(int(args.seeds)))

    # Наблюдения: O1/O2/O3 + O4 (с нейронными состояниями)
    O1 = ObsConfig(include_muscle_state=False, include_theta_integral=False)
    O2 = ObsConfig(include_muscle_state=True, include_theta_integral=False)
    O3 = ObsConfig(include_muscle_state=True, include_theta_integral=True)
    O4 = ObsConfig(include_muscle_state=True, include_neuron_state=True, include_theta_integral=True)

    # Награда: R0 базовая, R1 более сильный штраф падения/бонус за шаг, R2 меньше штраф усилия
    R0 = RewardConfig(
        angle_scale=1.8,
        velocity_penalty_coef=0.0008,
        effort_penalty_coef=0.0004,
        survival_bonus=0.12,
        survival_deg=6.0,
        upright_bonus_per_step=0.015,
        termination_penalty=-2.0,
    )
    R1 = RewardConfig(
        angle_scale=2.2,
        velocity_penalty_coef=0.0010,
        effort_penalty_coef=0.0004,
        survival_bonus=0.15,
        survival_deg=6.0,
        upright_bonus_per_step=0.03,
        termination_penalty=-6.0,
    )
    R2 = RewardConfig(
        angle_scale=1.8,
        velocity_penalty_coef=0.0008,
        effort_penalty_coef=0.0001,
        survival_bonus=0.12,
        survival_deg=6.0,
        upright_bonus_per_step=0.02,
        termination_penalty=-3.0,
    )

    # PPO: P0 базовый, P1 выше энтропия (если залипает)
    P0 = PPOConfig(lr=3e-4, entropy_coef=0.02)
    P1 = PPOConfig(lr=3e-4, entropy_coef=0.05)

    grid = [
        ("O1_R0_P0", O1, R0, P0),
        ("O2_R0_P0", O2, R0, P0),
        ("O3_R0_P0", O3, R0, P0),
        ("O2_R1_P0", O2, R1, P0),
        ("O2_R2_P0", O2, R2, P0),
        ("O2_R0_P1", O2, R0, P1),
        ("O4_R0_P0", O4, R0, P0),
    ]

    results = {}
    for tag, oc, rc, pc in grid:
        print(f"[RUN] {tag}")
        m = run_one(
            out_dir=out / "models",
            tag=tag,
            steps=int(args.steps),
            eval_seeds=eval_seeds,
            obs_cfg=oc,
            reward_cfg=rc,
            ppo_cfg=pc,
            train_seed=0,
        )
        results[tag] = {
            "obs": asdict(oc),
            "reward": asdict(rc),
            "ppo": asdict(pc),
            "metrics": m,
        }

    # Стабильность: 3 повтора лучшего конфига (O2_R0_P0) с разными seed для torch/np
    base_tag = "O2_R0_P0"
    if base_tag in results:
        for rep in range(3):
            print(f"[REPEAT] {base_tag}_rep{rep}")
            m = run_one(
                out_dir=out / "models",
                tag=f"{base_tag}_rep{rep}",
                steps=int(args.steps),
                eval_seeds=eval_seeds,
                obs_cfg=O2,
                reward_cfg=R0,
                ppo_cfg=P0,
                train_seed=rep,
            )
            results[f"{base_tag}_rep{rep}"] = {
                "obs": asdict(O2),
                "reward": asdict(R0),
                "ppo": asdict(P0),
                "metrics": m,
            }

    # Sweep по spiking->muscle фильтру: syn_tau и u_gain (на O2_R0_P0)
    for syn_tau in (0.05, 0.12, 0.25):
        for u_gain in (0.25, 0.35, 0.5):
            tag = f"O2_R0_P0_syn{syn_tau}_ug{u_gain}"
            print(f"[SWEEP] {tag}")
            m = run_one(
                out_dir=out / "models",
                tag=tag,
                steps=int(args.steps),
                eval_seeds=eval_seeds,
                obs_cfg=O2,
                reward_cfg=R0,
                ppo_cfg=P0,
                env_kwargs={"syn_tau": syn_tau, "u_gain": u_gain},
                train_seed=0,
            )
            results[tag] = {
                "obs": asdict(O2),
                "reward": asdict(R0),
                "ppo": asdict(P0),
                "env": {"syn_tau": syn_tau, "u_gain": u_gain},
                "metrics": m,
            }

    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Сводный график mean_len
    tags = list(results.keys())
    means = [results[t]["metrics"]["mean_len"] for t in tags]
    stds = [results[t]["metrics"]["std_len"] for t in tags]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(np.arange(len(tags)), means, yerr=stds, capsize=5)
    ax.set_xticks(np.arange(len(tags)))
    ax.set_xticklabels(tags, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Длина эпизода (среднее по seed)")
    ax.set_title(f"Checklist sweep: steps={args.steps}, eval_seeds={args.seeds}")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "sweep_mean_len.png", dpi=150)
    plt.close(fig)

    print("Done. Output:", out)


if __name__ == "__main__":
    main()

