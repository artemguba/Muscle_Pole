"""
Улучшенное обучение PPO для C_grid+O2 (как лучший прогон phase3).

Идея: сильнее поощрять удержание вертикали по шагам, ослабить штраф усилия,
чуть больше энтропии и длиннее обучение; фильтр syn_tau/u_gain как в удачном sweep.

Запуск из new_project/:
  python experiments/train_improved_ppo.py --steps 300000 --seeds 30
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
for p in (ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agents import PPOAgent  # noqa: E402
from environment import MusclePoleEnvWithData, RewardConfig  # noqa: E402
from ppo_checkpoint import save_ppo_agent  # noqa: E402


@dataclass(frozen=True)
class PPOConfig:
    lr: float = 3e-4
    entropy_coef: float = 0.022
    clip_epsilon: float = 0.2
    update_epochs: int = 4
    batch_size: int = 512
    gamma: float = 0.99
    gae_lambda: float = 0.95


def baseline_reward() -> RewardConfig:
    """Как в phase3 / sweep (для сравнения в отчёте)."""
    return RewardConfig(
        angle_scale=1.8,
        velocity_penalty_coef=0.0008,
        effort_penalty_coef=0.0004,
        survival_bonus=0.12,
        survival_deg=6.0,
        upright_bonus_per_step=0.015,
        termination_penalty=-2.0,
    )


def improved_reward() -> RewardConfig:
    """
    База как R0 (phase3) + `progress_bonus_coef`: бонус за √N шагов без падения
    (см. `environment.RewardConfig`). Это напрямую сигналит ценности длинных эпизодов
    без изменения физики завершения.
    """
    return RewardConfig(
        angle_scale=1.8,
        velocity_penalty_coef=0.0008,
        effort_penalty_coef=0.0004,
        survival_bonus=0.12,
        survival_deg=6.0,
        upright_bonus_per_step=0.015,
        termination_penalty=-2.0,
        progress_bonus_coef=0.0045,
    )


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


def eval_greedy(env: MusclePoleEnvWithData, agent: PPOAgent, seeds: list[int], max_steps: int = 2000) -> dict:
    lengths = []
    n_act = env.action_space.n
    agent.network.eval()
    for sd in seeds:
        obs = _reset(env, sd)
        n = 0
        for _ in range(max_steps):
            with torch.no_grad():
                ns = agent.normalize_state(obs)
                st = torch.FloatTensor(ns).unsqueeze(0)
                probs, _ = agent.network(st)
                a = int(torch.argmax(probs).item())
            obs, _, term, trunc, _ = env.step(a)
            n += 1
            if term or trunc:
                break
        lengths.append(n)
    return {
        "mean_len": float(np.mean(lengths)),
        "std_len": float(np.std(lengths)),
        "lengths_per_seed": lengths,
        "n_actions": n_act,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=450_000)
    ap.add_argument("--seeds", type=int, default=30, help="число seed для оценки (0..seeds-1)")
    ap.add_argument("--eval-max-steps", type=int, default=2000)
    ap.add_argument("--train-seed", type=int, default=0)
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = EXP_DIR / "runs" / f"improved_ppo_{stamp}"
    (out / "models").mkdir(parents=True, exist_ok=True)

    eval_seeds = list(range(int(args.seeds)))
    grid_kw = {"current_levels": (90.0, 230.0, 400.0), "action_layout": "grid", "grid_side": 3}

    R_imp = improved_reward()
    pc = PPOConfig()

    env = MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        reward_config=R_imp,
        syn_tau=0.12,
        u_gain=0.35,
        **grid_kw,
    )
    print(f"[train] steps={args.steps} reward=improved")
    agent = train_ppo(env, steps=int(args.steps), cfg=pc, train_seed=int(args.train_seed))
    metrics = eval_greedy(env, agent, seeds=eval_seeds, max_steps=int(args.eval_max_steps))
    save_ppo_agent(agent, out / "models" / "C_grid_O2_improved.pt")
    env.close()

    baseline_ref = 63.17
    mean_len = metrics["mean_len"]
    gain_pct = 100.0 * (mean_len - baseline_ref) / baseline_ref

    result = {
        "baseline_phase3_ppo_mean_len": baseline_ref,
        "improved_reward": asdict(R_imp),
        "ppo": asdict(pc),
        "env": {**grid_kw, "syn_tau": 0.12, "u_gain": 0.35},
        "train": {"steps": int(args.steps), "train_seed": int(args.train_seed)},
        "metrics": metrics,
        "gain_vs_phase3_baseline_pct": gain_pct,
    }
    (out / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"mean_len={mean_len:.2f} (baseline ref {baseline_ref:.2f})  gain={gain_pct:+.1f}%")
    print("Saved:", out.resolve())


if __name__ == "__main__":
    main()
