"""
Обучение PPO с моделью u = 5 V × 3 ms после спайка LIF.
Политика выбирает только действие → амплитуда тока (разные пространства действий).

Запуск (из new_project/):
  python experiments/train_ppo_u_pulse.py
  python experiments/train_ppo_u_pulse.py --steps 50000 --seeds 20
  python experiments/train_ppo_u_pulse.py --quick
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

from agents import PPOAgent  # noqa: E402
from environment import (  # noqa: E402
    DEFAULT_CURRENT_LEVELS,
    MusclePoleEnvWithData,
    NINE_CURRENT_LEVELS,
    RewardConfig,
    U_PULSE_AMPLITUDE_V,
    U_PULSE_DURATION_MS,
)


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


@dataclass(frozen=True)
class RunSpec:
    tag: str
    title: str
    obs: ObsConfig
    env_kwargs: dict


def _reset(env, seed: int):
    try:
        return env.reset(seed=seed)
    except TypeError:
        if hasattr(env, "seed"):
            env.seed(seed)
        return env.reset()


def _make_env(obs: ObsConfig, reward: RewardConfig, env_kwargs: dict) -> MusclePoleEnvWithData:
    return MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=obs.include_muscle_state,
        include_muscle_internal=obs.include_muscle_internal,
        include_neuron_state=obs.include_neuron_state,
        include_theta_integral=obs.include_theta_integral,
        reward_config=reward,
        **env_kwargs,
    )


def train_ppo_logged(
    env: MusclePoleEnvWithData,
    steps: int,
    cfg: PPOConfig,
    train_seed: int = 0,
    log_every_ep: int = 1,
) -> tuple[PPOAgent, dict]:
    np.random.seed(train_seed)
    torch.manual_seed(train_seed)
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
    obs = _reset(env, train_seed)
    ep_reward = 0.0
    ep_len = 0
    history = {
        "episode": [],
        "ep_return": [],
        "ep_len": [],
        "env_step": [],
    }
    total_env_steps = 0

    while total_env_steps < int(steps):
        a, lp, v = agent.select_action(obs)
        nxt, r, term, trunc, _ = env.step(int(a))
        agent.store_transition(obs, a, lp, v, r, term)
        obs = nxt
        ep_reward += float(r)
        ep_len += 1
        total_env_steps += 1
        if term or trunc:
            agent.update(last_value=0.0)
            if len(history["episode"]) == 0 or (len(history["episode"]) % log_every_ep == 0):
                history["episode"].append(len(history["episode"]))
                history["ep_return"].append(ep_reward)
                history["ep_len"].append(ep_len)
                history["env_step"].append(total_env_steps)
            try:
                obs = env.reset()
            except TypeError:
                obs = env.reset(seed=None)
            ep_reward = 0.0
            ep_len = 0
            agent.reset_buffer()

    agent.update(last_value=0.0)
    agent.reset_buffer()
    history["total_env_steps"] = total_env_steps
    history["n_episodes"] = len(history["ep_return"])
    return agent, history


def eval_policy(
    env: MusclePoleEnvWithData,
    agent: PPOAgent,
    seeds: list[int],
    max_steps: int = 800,
) -> dict:
    lengths = []
    returns = []
    n_act = env.action_space.n
    action_hist = np.zeros(n_act, dtype=np.int64)
    agent.network.eval()
    for sd in seeds:
        obs = _reset(env, sd)
        ep_r = 0.0
        n = 0
        for _ in range(max_steps):
            with torch.no_grad():
                ns = agent.normalize_state(obs)
                st = torch.FloatTensor(ns).unsqueeze(0)
                probs, _ = agent.network(st)
                a = int(torch.argmax(probs).item())
            obs, r, term, trunc, _ = env.step(a)
            ep_r += float(r)
            n += 1
            if 0 <= a < n_act:
                action_hist[a] += 1
            if term or trunc:
                break
        lengths.append(n)
        returns.append(ep_r)
    return {
        "mean_len": float(np.mean(lengths)),
        "std_len": float(np.std(lengths)),
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "action_hist": action_hist.tolist(),
        "n_actions": n_act,
        "current_levels": list(getattr(env, "current_levels", [])),
        "action_layout": getattr(env, "action_layout", "?"),
    }


def _smooth(y: list[float], w: int) -> np.ndarray:
    if len(y) < w:
        return np.array(y, dtype=float)
    k = np.ones(w) / w
    return np.convolve(np.asarray(y, dtype=float), k, mode="valid")


def plot_learning_curves(all_hist: dict[str, dict], out_fig: Path, window: int = 25) -> None:
    tags = list(all_hist.keys())
    n = len(tags)
    fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 7), squeeze=False)

    for j, tag in enumerate(tags):
        h = all_hist[tag]["history"]
        ep_len = h["ep_len"]
        ep_ret = h["ep_return"]
        ax0, ax1 = axes[0, j], axes[1, j]
        ax0.plot(ep_len, alpha=0.25, color="C0", lw=0.8)
        if len(ep_len) >= window:
            sm = _smooth(ep_len, window)
            ax0.plot(range(window - 1, len(ep_len)), sm, color="C0", lw=2)
        ax0.set_title(all_hist[tag]["title"], fontsize=9)
        ax0.set_ylabel("длина эпизода, шаг")
        ax0.grid(True, alpha=0.3)

        ax1.plot(ep_ret, alpha=0.25, color="C1", lw=0.8)
        if len(ep_ret) >= window:
            sm = _smooth(ep_ret, window)
            ax1.plot(range(window - 1, len(ep_ret)), sm, color="C1", lw=2)
        ax1.set_xlabel("эпизод")
        ax1.set_ylabel("суммарная награда")
        ax1.grid(True, alpha=0.3)

    fig.suptitle(
        f"PPO (u={U_PULSE_AMPLITUDE_V} V × {U_PULSE_DURATION_MS} ms), скользящее окно {window}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)


def plot_learning_overlay(all_hist: dict[str, dict], out_fig: Path, window: int = 25) -> None:
    fig, (ax_len, ax_ret) = plt.subplots(1, 2, figsize=(12, 4.5))
    for tag, rec in all_hist.items():
        h = rec["history"]
        if len(h["ep_len"]) >= window:
            sm_l = _smooth(h["ep_len"], window)
            x_l = np.arange(window - 1, len(h["ep_len"]))
            ax_len.plot(x_l, sm_l, lw=2, label=rec["title"])
        if len(h["ep_return"]) >= window:
            sm_r = _smooth(h["ep_return"], window)
            x_r = np.arange(window - 1, len(h["ep_return"]))
            ax_ret.plot(x_r, sm_r, lw=2, label=rec["title"])
    ax_len.set_ylabel("длина эпизода (сглаж.)")
    ax_len.set_xlabel("эпизод")
    ax_len.legend(fontsize=8)
    ax_len.grid(True, alpha=0.3)
    ax_ret.set_ylabel("награда эпизода (сглаж.)")
    ax_ret.set_xlabel("эпизод")
    ax_ret.legend(fontsize=8)
    ax_ret.grid(True, alpha=0.3)
    fig.suptitle(f"Сравнение пространств действий, train_steps общий")
    fig.tight_layout()
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)


def plot_eval_bar(metrics: dict[str, dict], out_fig: Path, steps: int) -> None:
    tags = list(metrics.keys())
    means = [metrics[t]["eval"]["mean_len"] for t in tags]
    stds = [metrics[t]["eval"]["std_len"] for t in tags]
    labels = [metrics[t]["title"] for t in tags]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(tags))
    ax.bar(x, means, yerr=stds, capsize=5, color=plt.cm.tab10(np.linspace(0, 1, len(tags))))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("mean_len (шагов)")
    ax.set_title(f"Оценка после обучения ({steps} env steps)")
    ax.grid(True, axis="y", alpha=0.3)
    for i, m in enumerate(means):
        ax.text(i, m + 1, f"{m:.0f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)


def build_specs() -> list[RunSpec]:
    grid3 = (90.0, 230.0, 400.0)
    O2 = ObsConfig()
    O4 = ObsConfig(include_neuron_state=True, include_theta_integral=True)
    return [
        RunSpec(
            "A_default_5",
            "A: 5 уровней, alternate (11)",
            O2,
            {"current_levels": DEFAULT_CURRENT_LEVELS, "action_layout": "alternate"},
        ),
        RunSpec(
            "B_alt_9",
            "B: 9 уровней, alternate (19)",
            O2,
            {"current_levels": NINE_CURRENT_LEVELS, "action_layout": "alternate"},
        ),
        RunSpec(
            "C_grid_3x3",
            "C: сетка 3×3 (10)",
            O2,
            {"current_levels": grid3, "action_layout": "grid", "grid_side": 3},
        ),
        RunSpec(
            "C_grid_O4",
            "C: сетка 3×3 + obs O4",
            O4,
            {"current_levels": grid3, "action_layout": "grid", "grid_side": 3},
        ),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40000, help="шагов среды на каждую конфигурацию")
    ap.add_argument("--seeds", type=int, default=15, help="seed для оценки 0..seeds-1")
    ap.add_argument("--eval-max-steps", type=int, default=1000)
    ap.add_argument("--quick", action="store_true", help="12000 шагов на конфиг")
    ap.add_argument("--only", type=str, default="", help="только тег, напр. C_grid_3x3")
    args = ap.parse_args()

    train_steps = 12000 if args.quick else int(args.steps)
    eval_seeds = list(range(int(args.seeds)))

    R0 = RewardConfig(
        angle_scale=1.8,
        velocity_penalty_coef=0.0008,
        effort_penalty_coef=0.0004,
        survival_bonus=0.12,
        survival_deg=6.0,
        upright_bonus_per_step=0.015,
        termination_penalty=-2.0,
    )
    P0 = PPOConfig()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = EXP_DIR / "runs" / f"ppo_u_pulse_{stamp}"
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    specs = build_specs()
    if args.only:
        specs = [s for s in specs if s.tag == args.only]
        if not specs:
            raise SystemExit(f"Unknown tag: {args.only}")

    all_results: dict = {}
    all_hist: dict = {}

    meta = {
        "u_pulse_V": U_PULSE_AMPLITUDE_V,
        "u_pulse_ms": U_PULSE_DURATION_MS,
        "train_steps_per_config": train_steps,
        "eval_seeds": len(eval_seeds),
        "eval_max_steps": int(args.eval_max_steps),
        "reward": asdict(R0),
        "ppo": asdict(P0),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    for spec in specs:
        print(f"[train] {spec.tag} — {spec.title}")
        env = _make_env(spec.obs, R0, spec.env_kwargs)
        n_act = env.action_space.n
        agent, history = train_ppo_logged(env, train_steps, P0, train_seed=0)
        ev = eval_policy(env, agent, eval_seeds, max_steps=int(args.eval_max_steps))
        torch.save(agent.network.state_dict(), out / "models" / f"{spec.tag}.pth")

        hist_path = out / f"history_{spec.tag}.json"
        hist_path.write_text(json.dumps(history, indent=0), encoding="utf-8")

        rec = {
            "tag": spec.tag,
            "title": spec.title,
            "n_actions": n_act,
            "obs": asdict(spec.obs),
            "env": spec.env_kwargs,
            "history": history,
            "eval": ev,
        }
        all_results[spec.tag] = {k: v for k, v in rec.items() if k != "history"}
        all_hist[spec.tag] = rec
        env.close()
        print(f"  eval mean_len={ev['mean_len']:.1f} ± {ev['std_len']:.1f}")

    (out / "results.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    plot_learning_curves(all_hist, out / "figures" / "07_ppo_learning_by_action_space.png")
    plot_learning_overlay(all_hist, out / "figures" / "07_ppo_learning_overlay.png")
    plot_eval_bar(all_hist, out / "figures" / "07_ppo_eval_mean_len.png", train_steps)

    fig_dir = EXP_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "07_ppo_learning_by_action_space.png",
        "07_ppo_learning_overlay.png",
        "07_ppo_eval_mean_len.png",
    ):
        src = out / "figures" / name
        if src.exists():
            (fig_dir / name).write_bytes(src.read_bytes())

    print("Done:", out)
    print("Figures:", out / "figures")


if __name__ == "__main__":
    main()
