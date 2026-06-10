"""Сохранение/загрузка PPO с running-статистикой нормализации состояний."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from agents import PPOAgent


def save_ppo_agent(agent: PPOAgent, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "network": agent.network.state_dict(),
            "state_mean": agent.state_mean,
            "state_std": agent.state_std,
            "state_count": float(agent.state_count),
            "state_sum": agent.state_sum,
            "state_sq_sum": agent.state_sq_sum,
        },
        path,
    )


def load_ppo_agent(env, path: Path, cfg) -> PPOAgent:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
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
    if isinstance(ckpt, dict) and "network" in ckpt:
        agent.network.load_state_dict(ckpt["network"])
        agent.state_mean = np.asarray(ckpt["state_mean"], dtype=np.float32)
        agent.state_std = np.asarray(ckpt["state_std"], dtype=np.float32)
        agent.state_count = float(ckpt["state_count"])
        if "state_sum" in ckpt and "state_sq_sum" in ckpt:
            agent.state_sum = np.asarray(ckpt["state_sum"], dtype=np.float32)
            agent.state_sq_sum = np.asarray(ckpt["state_sq_sum"], dtype=np.float32)
        else:
            agent.state_sum = agent.state_mean * agent.state_count
            var = np.maximum(agent.state_std**2, 1e-12)
            agent.state_sq_sum = (var + agent.state_mean**2) * agent.state_count
    else:
        agent.network.load_state_dict(ckpt)
    return agent


def freeze_running_stats(agent: PPOAgent) -> None:
    """Фиксирует mean/std для greedy-оценки без дрейфа статистик."""
    mean = agent.state_mean.copy()
    std = np.maximum(agent.state_std.copy(), 1e-8)

    def _norm(state):
        return (state - mean) / (std + 1e-8)

    agent.normalize_state = _norm  # type: ignore[method-assign]
