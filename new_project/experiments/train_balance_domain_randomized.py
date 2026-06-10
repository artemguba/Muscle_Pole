"""
Domain randomization training for PPO with averaged learning curves.

Run from new_project/:
  python experiments/train_balance_domain_randomized.py
  python experiments/train_balance_domain_randomized.py --steps 60000 --seeds 0 1 2 3
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
FIG = EXP_DIR / "figures"
for p in (ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agents import PPOAgent  # noqa: E402
from environment import DEFAULT_CURRENT_LEVELS, MusclePoleEnvWithData, RewardConfig  # noqa: E402
from ppo_checkpoint import save_ppo_agent  # noqa: E402
from train_balance_policy import (  # noqa: E402
    TIGHT_ORIGIN_ANGLE_SCALE,
    TIGHT_ORIGIN_DRIFT_COEF,
    TIGHT_ORIGIN_SURVIVAL_DEG,
    TIGHT_ORIGIN_UPRIGHT_MAX_DEG,
    TIGHT_ORIGIN_VEL_DRIFT_COEF_HIGH,
    VELOCITY_PENALTY_VERY_STRONG,
)

LIF_PRESETS = {
    "default": dict(tau_m=10.0, V_th=-56.0, V_reset=-75.0, g_L=4.0, E_L=-75.0, tref=2.0),
    "fast": dict(tau_m=5.0, V_th=-56.0, V_reset=-75.0, g_L=4.0, E_L=-75.0, tref=1.0),
    "slow": dict(tau_m=20.0, V_th=-56.0, V_reset=-75.0, g_L=4.0, E_L=-75.0, tref=4.0),
}


def _mk_reward_cfg() -> RewardConfig:
    return RewardConfig(
        angle_scale=TIGHT_ORIGIN_ANGLE_SCALE,
        velocity_penalty_coef=VELOCITY_PENALTY_VERY_STRONG,
        effort_penalty_coef=0.0004,
        survival_bonus=0.12,
        survival_deg=TIGHT_ORIGIN_SURVIVAL_DEG,
        upright_bonus_per_step=0.015,
        termination_penalty=-2.0,
        center_on_reset=True,
        origin_drift_penalty_coef=TIGHT_ORIGIN_DRIFT_COEF,
        origin_velocity_drift_coef=TIGHT_ORIGIN_VEL_DRIFT_COEF_HIGH,
        upright_bonus_max_deg=TIGHT_ORIGIN_UPRIGHT_MAX_DEG,
    )


class DomainRandomizedEnv:
    """Recreates MusclePoleEnvWithData on each reset with sampled params."""

    def __init__(
        self,
        *,
        rng: np.random.Generator,
        theta_deg: float,
        reward_cfg: RewardConfig,
        muscle_sets: list[str],
        muscle_n_values: list[int],
        muscle_w_values: list[float],
        lif_presets: list[str],
    ) -> None:
        self._rng = rng
        self._theta_deg = float(theta_deg)
        self._reward_cfg = reward_cfg
        self._muscle_sets = list(muscle_sets)
        self._muscle_n_values = [int(x) for x in muscle_n_values]
        self._muscle_w_values = [float(x) for x in muscle_w_values]
        self._lif_presets = list(lif_presets)
        self._env: MusclePoleEnvWithData | None = None
        self.last_params: dict | None = None

        # Initialize once to expose stable spaces.
        self._rebuild_env(self._sample_params())
        assert self._env is not None
        self.action_space = self._env.action_space
        self.observation_space = self._env.observation_space

    def _sample_params(self) -> dict:
        preset = str(self._rng.choice(self._lif_presets))
        return {
            "muscle_parameter_set": str(self._rng.choice(self._muscle_sets)),
            "muscle_N": int(self._rng.choice(self._muscle_n_values)),
            "muscle_w": float(self._rng.choice(self._muscle_w_values)),
            "lif_params": dict(LIF_PRESETS[preset]),
            "lif_preset": preset,
        }

    def _rebuild_env(self, params: dict) -> None:
        if self._env is not None:
            self._env.close()
        self._env = MusclePoleEnvWithData(
            render_mode=None,
            include_muscle_state=True,
            include_muscle_internal=False,
            include_neuron_state=False,
            current_levels=DEFAULT_CURRENT_LEVELS,
            action_layout="alternate",
            theta_threshold_deg=self._theta_deg,
            reward_config=self._reward_cfg,
            muscle_parameter_set=str(params["muscle_parameter_set"]),
            muscle_N=int(params["muscle_N"]),
            muscle_w=float(params["muscle_w"]),
            lif_params=dict(params["lif_params"]),
        )
        self.last_params = {
            "muscle_parameter_set": str(params["muscle_parameter_set"]),
            "muscle_N": int(params["muscle_N"]),
            "muscle_w": float(params["muscle_w"]),
            "lif_preset": str(params["lif_preset"]),
        }

    def reset(self, seed: int | None = None):
        del seed
        params = self._sample_params()
        self._rebuild_env(params)
        assert self._env is not None
        try:
            return self._env.reset()
        except TypeError:
            return self._env.reset()

    def step(self, action: int):
        assert self._env is not None
        return self._env.step(action)

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None


def train_one_seed(
    *,
    seed: int,
    steps: int,
    train_max_episode_steps: int,
    theta_deg: float,
    reward_cfg: RewardConfig,
    muscle_sets: list[str],
    muscle_n_values: list[int],
    muscle_w_values: list[float],
    lif_presets: list[str],
) -> tuple[PPOAgent, dict]:
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = DomainRandomizedEnv(
        rng=rng,
        theta_deg=theta_deg,
        reward_cfg=reward_cfg,
        muscle_sets=muscle_sets,
        muscle_n_values=muscle_n_values,
        muscle_w_values=muscle_w_values,
        lif_presets=lif_presets,
    )
    agent = PPOAgent(
        env,
        lr=3e-4,
        entropy_coef=0.02,
        clip_epsilon=0.2,
        update_epochs=4,
        batch_size=256,
    )

    obs = env.reset()
    ep_reward = 0.0
    ep_len = 0
    total_env_steps = 0
    cap = int(train_max_episode_steps)
    history = {
        "episode": [],
        "ep_return": [],
        "ep_return_mean": [],
        "ep_len": [],
        "env_step": [],
    }

    while total_env_steps < int(steps):
        a, lp, v = agent.select_action(obs)
        nxt, r, term, trunc, _ = env.step(int(a))
        ep_reward += float(r)
        ep_len += 1
        total_env_steps += 1
        done = bool(term or trunc or (cap > 0 and ep_len >= cap))
        agent.store_transition(obs, a, lp, v, r, done)
        obs = nxt

        if done:
            agent.update(last_value=0.0)
            history["episode"].append(len(history["episode"]))
            history["ep_return"].append(float(ep_reward))
            history["ep_return_mean"].append(float(ep_reward) / max(ep_len, 1))
            history["ep_len"].append(int(ep_len))
            history["env_step"].append(int(total_env_steps))
            obs = env.reset()
            ep_reward = 0.0
            ep_len = 0
            agent.reset_buffer()

    agent.update(last_value=0.0)
    agent.reset_buffer()
    history["total_env_steps"] = int(total_env_steps)
    history["n_episodes"] = int(len(history["episode"]))
    env.close()
    return agent, history


def aggregate_histories(histories: list[dict], total_steps: int, points: int = 300) -> dict:
    x = np.linspace(1, int(total_steps), int(points))
    len_curves = []
    rps_curves = []
    for h in histories:
        step = np.asarray(h["env_step"], dtype=float)
        ep_len = np.asarray(h["ep_len"], dtype=float)
        ep_rps = np.asarray(h["ep_return_mean"], dtype=float)
        if len(step) == 0:
            continue
        len_curves.append(np.interp(x, step, ep_len, left=ep_len[0], right=ep_len[-1]))
        rps_curves.append(np.interp(x, step, ep_rps, left=ep_rps[0], right=ep_rps[-1]))
    L = np.asarray(len_curves, dtype=float)
    R = np.asarray(rps_curves, dtype=float)
    return {
        "env_step": x,
        "len_mean": L.mean(axis=0),
        "len_std": L.std(axis=0),
        "rps_mean": R.mean(axis=0),
        "rps_std": R.std(axis=0),
        "n_runs": int(L.shape[0]),
    }


def plot_aggregated(agg: dict, out_png: Path) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    x = agg["env_step"]
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax0.plot(x, agg["len_mean"], color="C0", lw=2.0, label="mean ep_len")
    ax0.fill_between(x, agg["len_mean"] - agg["len_std"], agg["len_mean"] + agg["len_std"], color="C0", alpha=0.2)
    ax0.set_ylabel("episode length")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="best", fontsize=8)

    ax1.plot(x, agg["rps_mean"], color="C1", lw=2.0, label="mean reward/step")
    ax1.fill_between(x, agg["rps_mean"] - agg["rps_std"], agg["rps_mean"] + agg["rps_std"], color="C1", alpha=0.2)
    ax1.axhline(1.135, color="gray", ls="--", lw=0.9, alpha=0.6, label="plateau ~1.135")
    ax1.set_xlabel("environment steps")
    ax1.set_ylabel("reward per step")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best", fontsize=8)

    fig.suptitle("PPO with domain randomization (averaged over seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def save_aggregated_csv(agg: dict, out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "env_step",
                "mean_ep_len",
                "std_ep_len",
                "mean_reward_per_step",
                "std_reward_per_step",
            ],
        )
        w.writeheader()
        for i in range(len(agg["env_step"])):
            w.writerow(
                {
                    "env_step": float(agg["env_step"][i]),
                    "mean_ep_len": float(agg["len_mean"][i]),
                    "std_ep_len": float(agg["len_std"][i]),
                    "mean_reward_per_step": float(agg["rps_mean"][i]),
                    "std_reward_per_step": float(agg["rps_std"][i]),
                }
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train PPO with environment domain randomization")
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--theta-deg", type=float, default=12.0)
    ap.add_argument("--train-max-episode-steps", type=int, default=2000)
    ap.add_argument("--muscle-sets", type=str, nargs="+", default=["set1", "set2", "set3"])
    ap.add_argument("--muscle-n-values", type=int, nargs="+", default=[1000, 10000, 50000])
    ap.add_argument("--muscle-w-values", type=float, nargs="+", default=[10.0, 25.5, 50.0])
    ap.add_argument("--lif-presets", type=str, nargs="+", default=["default", "fast", "slow"])
    ap.add_argument("--avg-curve-name", type=str, default="45_domain_randomized_avg_learning.png")
    ap.add_argument("--avg-csv-name", type=str, default="45_domain_randomized_avg_learning.csv")
    args = ap.parse_args()

    reward_cfg = _mk_reward_cfg()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = EXP_DIR / "runs" / f"balance_domain_randomized_{stamp}"
    (run_dir / "models").mkdir(parents=True, exist_ok=True)
    (run_dir / "histories").mkdir(parents=True, exist_ok=True)
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)

    print("Domain randomization PPO training")
    print(f"  theta_deg={args.theta_deg}, steps={args.steps}, seeds={args.seeds}")
    print(f"  muscle_sets={args.muscle_sets}")
    print(f"  muscle_n_values={args.muscle_n_values}")
    print(f"  muscle_w_values={args.muscle_w_values}")
    print(f"  lif_presets={args.lif_presets}")

    histories = []
    model_paths = []
    for sd in args.seeds:
        print(f"\n[seed {sd}] training...")
        agent, hist = train_one_seed(
            seed=int(sd),
            steps=int(args.steps),
            train_max_episode_steps=int(args.train_max_episode_steps),
            theta_deg=float(args.theta_deg),
            reward_cfg=reward_cfg,
            muscle_sets=list(args.muscle_sets),
            muscle_n_values=list(args.muscle_n_values),
            muscle_w_values=list(args.muscle_w_values),
            lif_presets=list(args.lif_presets),
        )
        histories.append(hist)
        model_path = run_dir / "models" / f"ppo_balance_seed{int(sd)}.pt"
        save_ppo_agent(agent, model_path)
        model_paths.append(str(model_path))

        h_path = run_dir / "histories" / f"history_seed{int(sd)}.json"
        h_path.write_text(json.dumps(hist, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"  episodes={hist['n_episodes']} | last_len={hist['ep_len'][-1] if hist['ep_len'] else 0} | "
            f"last_rps={hist['ep_return_mean'][-1] if hist['ep_return_mean'] else 0:.3f}"
        )

    agg = aggregate_histories(histories, total_steps=int(args.steps), points=320)
    avg_png_run = run_dir / "figures" / str(args.avg_curve_name)
    avg_csv_run = run_dir / "figures" / str(args.avg_csv_name)
    plot_aggregated(agg, avg_png_run)
    save_aggregated_csv(agg, avg_csv_run)

    FIG.mkdir(parents=True, exist_ok=True)
    fig_pub = FIG / str(args.avg_curve_name)
    fig_pub.write_bytes(avg_png_run.read_bytes())

    summary = {
        "script": "train_balance_domain_randomized.py",
        "train_steps": int(args.steps),
        "seeds": [int(s) for s in args.seeds],
        "theta_deg": float(args.theta_deg),
        "train_max_episode_steps": int(args.train_max_episode_steps),
        "domain_randomization": {
            "muscle_sets": list(args.muscle_sets),
            "muscle_n_values": [int(x) for x in args.muscle_n_values],
            "muscle_w_values": [float(x) for x in args.muscle_w_values],
            "lif_presets": list(args.lif_presets),
        },
        "reward_config": asdict(reward_cfg),
        "n_runs_aggregated": int(agg["n_runs"]),
        "avg_curve_png": str(avg_png_run),
        "avg_curve_csv": str(avg_csv_run),
        "models": model_paths,
    }
    (run_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nDone.")
    print(f"  run_dir: {run_dir}")
    print(f"  avg graph: {avg_png_run}")
    print(f"  avg csv:   {avg_csv_run}")
    print(f"  summary:   {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()

