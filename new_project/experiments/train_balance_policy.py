"""
Обучение PPO для балансировки маятника (MusclePoleEnvWithData).

Основные скрипты в проекте:
  - new_project/train.py — базовый PPO/DQN
  - experiments/train_ppo_u_pulse.py — сравнение пространств действий
  - experiments/checklist_runner_phase2.py — phase2 sweep

Этот скрипт — обучение с фиксированными физическими параметрами.

Запуск (из new_project/):
  python experiments/train_balance_policy.py
  python experiments/train_balance_policy.py --steps 100000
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
FIG_DATA = EXP_DIR / "figure_data"
for p in (ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
FIG_DATA.mkdir(parents=True, exist_ok=True)

from agents import PPOAgent  # noqa: E402
from environment import DEFAULT_CURRENT_LEVELS, MusclePoleEnvWithData, RewardConfig  # noqa: E402
from ppo_checkpoint import save_ppo_agent  # noqa: E402

# Параметры из realtime UI (запрос пользователя)
DEFAULT_THETA_THRESHOLD_DEG = 60.0
DEFAULT_CURRENT_LEVELS_TRAIN = DEFAULT_CURRENT_LEVELS  # 80,140,220,320,450 — включает 220 пА
DEFAULT_MUSCLE_N = 10_000
DEFAULT_MUSCLE_W = 25.5
DEFAULT_VELOCITY_PENALTY_COEF = 0.0008
# Усиленный штраф по |θ̇| (см. §11.5 отчёта): подавляет «зубцы» на фазовом портрете
VELOCITY_PENALTY_STRONG = 0.003
# Ещё жёстче штраф по |Δθ̇| (×2.33 от strong)
VELOCITY_PENALTY_VERY_STRONG = 0.007
DEFAULT_REWARD_SCALE = 1.0
REWARD_SCALE_DOUBLE = 2.0
# Ужесточение вокруг точки reset (θ₀, θ̇₀): круче гауссиана, уже survival, центр на reset
TIGHT_ORIGIN_ANGLE_SCALE = 7.0
TIGHT_ORIGIN_SURVIVAL_DEG = 2.0
TIGHT_ORIGIN_VELOCITY_COEF = 0.005
TIGHT_ORIGIN_DRIFT_COEF = 1.5
TIGHT_ORIGIN_VEL_DRIFT_COEF = 0.8
TIGHT_ORIGIN_VEL_DRIFT_COEF_HIGH = 1.2
TIGHT_ORIGIN_UPRIGHT_MAX_DEG = 3.0
TRAIN_PLOT_WINDOW = 5
DEFAULT_TRAIN_MAX_EPISODE_STEPS = 2000
# Потолок r/step при θ≈θ₀: exp(0)+survival+upright ≈ 1.135 (reward_scale=1)
PER_STEP_REWARD_PLATEAU = 1.135


def _reset(env, seed: int):
    try:
        return env.reset(seed=seed)
    except TypeError:
        if hasattr(env, "seed"):
            env.seed(seed)
        return env.reset()


def train_ppo(
    env: MusclePoleEnvWithData,
    steps: int,
    train_seed: int = 0,
    max_episode_steps: int = DEFAULT_TRAIN_MAX_EPISODE_STEPS,
    no_randomization: bool = False,
) -> tuple[PPOAgent, dict]:
    np.random.seed(train_seed)
    torch.manual_seed(train_seed)
    agent = PPOAgent(
        env,
        lr=3e-4,
        entropy_coef=0.02,
        clip_epsilon=0.2,
        update_epochs=4,
        batch_size=256,
    )
    obs = _reset(env, train_seed)
    ep_reward = 0.0
    ep_len = 0
    history = {
        "episode": [],
        "ep_return": [],
        "ep_return_mean": [],
        "ep_len": [],
        "env_step": [],
    }
    total_env_steps = 0
    cap = int(max_episode_steps) if max_episode_steps > 0 else 0

    while total_env_steps < int(steps):
        if no_randomization:
            # Полностью детерминированный сбор траекторий:
            # 1) без случайного sample() из Categorical
            # 2) фиксированный reset seed (см. ниже)
            ns = agent.normalize_state(obs)
            st = torch.FloatTensor(ns).unsqueeze(0)
            with torch.no_grad():
                probs, value = agent.network(st)
            dist = torch.distributions.Categorical(probs)
            action = torch.argmax(probs, dim=1)
            a = int(action.item())
            lp = float(dist.log_prob(action).item())
            v = float(value.item())
        else:
            a, lp, v = agent.select_action(obs)
        nxt, r, term, trunc, _ = env.step(int(a))
        ep_reward += float(r)
        ep_len += 1
        total_env_steps += 1
        hit_cap = cap > 0 and ep_len >= cap
        done = term or trunc or hit_cap
        agent.store_transition(obs, a, lp, v, r, done)
        obs = nxt
        if done:
            agent.update(last_value=0.0)
            history["episode"].append(len(history["episode"]))
            history["ep_return"].append(ep_reward)
            history["ep_return_mean"].append(ep_reward / max(ep_len, 1))
            history["ep_len"].append(ep_len)
            history["env_step"].append(total_env_steps)
            next_seed = train_seed if no_randomization else (train_seed + len(history["episode"]))
            obs = _reset(env, next_seed)
            ep_reward = 0.0
            ep_len = 0
            agent.reset_buffer()
            if len(history["episode"]) % 20 == 0:
                recent = history["ep_len"][-20:]
                print(
                    f"  ep {len(history['episode'])} | steps {total_env_steps} | "
                    f"mean_len(20)={np.mean(recent):.1f} | last={history['ep_len'][-1]}"
                )

    agent.update(last_value=0.0)
    agent.reset_buffer()
    history["total_env_steps"] = total_env_steps
    history["n_episodes"] = len(history["ep_return"])
    return agent, history


def eval_policy(env: MusclePoleEnvWithData, agent: PPOAgent, seeds: list[int], max_steps: int = 2000) -> dict:
    lengths = []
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
        "min_len": int(np.min(lengths)),
        "max_len": int(np.max(lengths)),
        "n_seeds": len(seeds),
    }


def _episode_return_mean(history: dict) -> list[float]:
    if history.get("ep_return_mean"):
        return [float(x) for x in history["ep_return_mean"]]
    return [
        float(r) / max(float(l), 1.0)
        for r, l in zip(history["ep_return"], history["ep_len"])
    ]


def plot_training(
    history: dict,
    out_path: Path,
    window: int = TRAIN_PLOT_WINDOW,
    title: str | None = None,
    plateau: float = PER_STEP_REWARD_PLATEAU,
) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    ep_len = history["ep_len"]
    ep_ret_mean = _episode_return_mean(history)
    smooth_label = f"среднее (окно {window})"
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax0.plot(ep_len, alpha=0.35, lw=0.8, label="длина эпизода")
    ax1.plot(ep_ret_mean, alpha=0.35, lw=0.8, color="C1", label="награда за шаг")
    if len(ep_len) >= window:
        k = np.ones(window) / window
        ax0.plot(
            range(window - 1, len(ep_len)),
            np.convolve(ep_len, k, mode="valid"),
            lw=2,
            label=smooth_label,
        )
        ax1.plot(
            range(window - 1, len(ep_ret_mean)),
            np.convolve(ep_ret_mean, k, mode="valid"),
            lw=2,
            label=smooth_label,
        )
    ax1.axhline(
        plateau,
        color="gray",
        ls="--",
        lw=0.9,
        alpha=0.65,
        label=f"плато r/step ≈ {plateau:.2f}",
    )
    ax0.set_ylabel("длина эпизода, шаг")
    ax0.legend(loc="best", fontsize=8)
    ax0.grid(True, alpha=0.3)
    ax1.set_ylabel("средняя награда за шаг")
    ax1.set_xlabel("эпизод")
    ax1.legend(loc="best", fontsize=8)
    ax1.grid(True, alpha=0.3)
    fig.suptitle(
        title or "PPO: обучение балансировке (фиксированные параметры среды)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_training_csv(history: dict, name: str, window: int = TRAIN_PLOT_WINDOW) -> Path:
    p = FIG_DATA / f"{name}.csv"
    ep_len = list(history["ep_len"])
    ep_ret = list(history["ep_return"])
    ep_ret_mean = _episode_return_mean(history)
    ep_step = list(history.get("env_step", []))
    mean_len = ["" for _ in ep_len]
    mean_rps = ["" for _ in ep_ret_mean]
    if len(ep_len) >= window:
        k = np.ones(window) / window
        conv_len = np.convolve(ep_len, k, mode="valid")
        conv_rps = np.convolve(ep_ret_mean, k, mode="valid")
        for i in range(window - 1, len(ep_len)):
            mean_len[i] = float(conv_len[i - (window - 1)])
            mean_rps[i] = float(conv_rps[i - (window - 1)])
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "episode",
                "env_step",
                "ep_len",
                "ep_return",
                "ep_return_mean",
                f"mean_len_w{window}",
                f"mean_return_per_step_w{window}",
            ],
        )
        w.writeheader()
        for i in range(len(ep_len)):
            w.writerow(
                {
                    "episode": int(i),
                    "env_step": int(ep_step[i]) if i < len(ep_step) else "",
                    "ep_len": float(ep_len[i]),
                    "ep_return": float(ep_ret[i]),
                    "ep_return_mean": float(ep_ret_mean[i]),
                    f"mean_len_w{window}": mean_len[i],
                    f"mean_return_per_step_w{window}": mean_rps[i],
                }
            )
    return p


def _history_from_csv(csv_path: Path) -> dict:
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    hist = {
        "ep_len": [float(r["ep_len"]) for r in rows],
        "ep_return": [float(r["ep_return"]) for r in rows],
    }
    if rows and "env_step" in rows[0] and rows[0]["env_step"] != "":
        hist["env_step"] = [int(float(r["env_step"])) for r in rows if r.get("env_step")]
    return hist


def replot_balance_learning_figures(window: int = TRAIN_PLOT_WINDOW) -> list[Path]:
    """Перестроить PNG обучения из figure_data/*.csv."""
    stems = [
        "25_ppo_balance_learning",
        "27_ppo_balance_velocity_penalty",
        "29_ppo_balance_2x_reward",
        "30_ppo_balance_tight_origin",
    ]
    saved = []
    for stem in stems:
        csv_path = FIG_DATA / f"{stem}.csv"
        if not csv_path.is_file():
            print(f"  пропуск (нет CSV): {csv_path.name}")
            continue
        hist = _history_from_csv(csv_path)
        out = FIG / f"{stem}.png"
        plot_training(hist, out, window=window)
        save_training_csv(hist, stem, window=window)
        saved.append(out)
        print(f"  {out.name}")
    return saved


def main():
    ap = argparse.ArgumentParser(description="PPO balance training with fixed env params")
    ap.add_argument("--steps", type=int, default=80_000)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--eval-max-steps", type=int, default=2000)
    ap.add_argument(
        "--train-max-episode-steps",
        type=int,
        default=DEFAULT_TRAIN_MAX_EPISODE_STEPS,
        help="лимит шагов в эпизоде при обучении (как eval → плато награды)",
    )
    ap.add_argument("--theta-deg", type=float, default=DEFAULT_THETA_THRESHOLD_DEG)
    ap.add_argument("--muscle-n", type=int, default=DEFAULT_MUSCLE_N)
    ap.add_argument("--muscle-w", type=float, default=DEFAULT_MUSCLE_W)
    ap.add_argument(
        "--current-levels",
        type=float,
        nargs="+",
        default=list(DEFAULT_CURRENT_LEVELS_TRAIN),
        help="уровни тока в пА (должен включать 220)",
    )
    ap.add_argument(
        "--velocity-penalty-coef",
        type=float,
        default=DEFAULT_VELOCITY_PENALTY_COEF,
        help=f"коэф. штрафа (θ̇/θ̇_max)² за шаг; усиленный режим: {VELOCITY_PENALTY_STRONG}",
    )
    ap.add_argument(
        "--strong-velocity-penalty",
        action="store_true",
        help=f"установить velocity_penalty_coef={VELOCITY_PENALTY_STRONG}",
    )
    ap.add_argument(
        "--very-strong-velocity-penalty",
        action="store_true",
        help=f"установить velocity_penalty_coef={VELOCITY_PENALTY_VERY_STRONG}",
    )
    ap.add_argument(
        "--figure-name",
        type=str,
        default="ppo_balance_learning.png",
        help="имя PNG в figures/ прогона и копии в experiments/figures/",
    )
    ap.add_argument(
        "--reward-scale",
        type=float,
        default=DEFAULT_REWARD_SCALE,
        help="множитель награды за шаг (2.0 — удвоение потолка)",
    )
    ap.add_argument(
        "--double-reward",
        action="store_true",
        help=f"установить reward_scale={REWARD_SCALE_DOUBLE}",
    )
    ap.add_argument(
        "--tight-origin",
        action="store_true",
        help="награда относительно (θ,θ̇) при reset; круче angle_scale и survival",
    )
    ap.add_argument("--angle-scale", type=float, default=None)
    ap.add_argument("--survival-deg", type=float, default=None)
    ap.add_argument(
        "--plot-window",
        type=int,
        default=TRAIN_PLOT_WINDOW,
        help="окно скользящего среднего на графике обучения",
    )
    ap.add_argument(
        "--replot-figures",
        action="store_true",
        help="перестроить 25/27/29/30 PNG из figure_data без обучения",
    )
    ap.add_argument(
        "--no-randomization",
        action="store_true",
        help="детерминированное обучение: фиксированный reset seed + greedy-действия",
    )
    args = ap.parse_args()

    if args.replot_figures:
        print(f"Перестроение графиков обучения (окно {args.plot_window})...")
        replot_balance_learning_figures(window=int(args.plot_window))
        return

    if args.very_strong_velocity_penalty:
        vel_coef = float(VELOCITY_PENALTY_VERY_STRONG)
    elif args.strong_velocity_penalty:
        vel_coef = float(VELOCITY_PENALTY_STRONG)
    else:
        vel_coef = float(args.velocity_penalty_coef)
    reward_scale = float(REWARD_SCALE_DOUBLE if args.double_reward else args.reward_scale)
    center_on_reset = bool(args.tight_origin)
    angle_scale = float(args.angle_scale) if args.angle_scale is not None else (
        TIGHT_ORIGIN_ANGLE_SCALE if args.tight_origin else 1.8
    )
    survival_deg = float(args.survival_deg) if args.survival_deg is not None else (
        TIGHT_ORIGIN_SURVIVAL_DEG if args.tight_origin else 6.0
    )
    if (
        args.tight_origin
        and not args.very_strong_velocity_penalty
        and not args.strong_velocity_penalty
        and args.velocity_penalty_coef == DEFAULT_VELOCITY_PENALTY_COEF
    ):
        vel_coef = TIGHT_ORIGIN_VELOCITY_COEF
    vel_drift = (
        TIGHT_ORIGIN_VEL_DRIFT_COEF_HIGH
        if (center_on_reset and args.very_strong_velocity_penalty)
        else (TIGHT_ORIGIN_VEL_DRIFT_COEF if center_on_reset else 0.0)
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = EXP_DIR / "runs" / f"balance_train_{stamp}"
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    reward_cfg = RewardConfig(
        angle_scale=angle_scale,
        velocity_penalty_coef=vel_coef,
        effort_penalty_coef=0.0004,
        survival_bonus=0.12,
        survival_deg=survival_deg,
        upright_bonus_per_step=0.015,
        termination_penalty=-2.0,
        reward_scale=reward_scale,
        center_on_reset=center_on_reset,
        origin_drift_penalty_coef=TIGHT_ORIGIN_DRIFT_COEF if center_on_reset else 0.0,
        origin_velocity_drift_coef=vel_drift,
        upright_bonus_max_deg=TIGHT_ORIGIN_UPRIGHT_MAX_DEG if center_on_reset else 360.0,
    )

    env_kw = {
        "current_levels": tuple(float(x) for x in args.current_levels),
        "action_layout": "alternate",
        "muscle_N": int(args.muscle_n),
        "muscle_w": float(args.muscle_w),
        "theta_threshold_deg": float(args.theta_deg),
    }

    print("Программа обучения: experiments/train_balance_policy.py (PPO)")
    print("Параметры среды:")
    print(f"  theta_threshold = {args.theta_deg} deg")
    print(f"  current_levels  = {env_kw['current_levels']} pA  (уровень 220 пА: индекс "
          f"{list(env_kw['current_levels']).index(220.0) if 220.0 in env_kw['current_levels'] else '—'})")
    print(f"  muscle_N        = {args.muscle_n}")
    print(f"  muscle_w        = {args.muscle_w}")
    print(f"  train_steps     = {args.steps}")
    print(f"  velocity_penalty_coef = {vel_coef}")
    print(f"  reward_scale          = {reward_scale}")
    print(f"  center_on_reset       = {center_on_reset}")
    print(f"  angle_scale           = {angle_scale}")
    print(f"  survival_deg          = {survival_deg}")
    print(f"  train_max_episode     = {args.train_max_episode_steps} шаг")
    print(f"  no_randomization      = {bool(args.no_randomization)}")

    env = MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        include_muscle_internal=False,
        include_neuron_state=False,
        reward_config=reward_cfg,
        **env_kw,
    )

    agent, history = train_ppo(
        env,
        steps=args.steps,
        train_seed=0,
        max_episode_steps=int(args.train_max_episode_steps),
        no_randomization=bool(args.no_randomization),
    )
    model_path = out / "models" / "ppo_balance.pth"
    torch.save(agent.network.state_dict(), model_path)
    save_ppo_agent(agent, out / "models" / "ppo_balance.pt")

    eval_seeds = list(range(int(args.seeds)))
    metrics = eval_policy(env, agent, eval_seeds, max_steps=int(args.eval_max_steps))
    env.close()

    fig_name = str(args.figure_name)
    fig_path = out / "figures" / fig_name
    plot_title = "PPO: балансировка"
    if center_on_reset:
        plot_title += " (жёстко к точке reset)"
    if reward_scale > 1.0:
        plot_title += f" (reward_scale={reward_scale:g})"
    if vel_coef > DEFAULT_VELOCITY_PENALTY_COEF * 1.5:
        plot_title += f" (штраф по скорости, coef={vel_coef:g})"
    if float(args.theta_deg) <= 12.5:
        plot_title += f" (порог падения ±{args.theta_deg:g}°)"
    plot_training(history, fig_path, window=int(args.plot_window), title=plot_title)
    if float(args.theta_deg) <= 12.5 and vel_coef >= VELOCITY_PENALTY_VERY_STRONG - 1e-9:
        pub_fig = FIG / "33_ppo_balance_theta12_cv007.png"
    elif float(args.theta_deg) <= 12.5:
        pub_fig = FIG / "32_ppo_balance_theta12.png"
    elif center_on_reset:
        pub_fig = FIG / "30_ppo_balance_tight_origin.png"
    elif reward_scale > 1.0:
        pub_fig = FIG / "29_ppo_balance_2x_reward.png"
    elif vel_coef > DEFAULT_VELOCITY_PENALTY_COEF * 1.5:
        pub_fig = FIG / "27_ppo_balance_velocity_penalty.png"
    else:
        pub_fig = FIG / "25_ppo_balance_learning.png"
    pub_fig.write_bytes(fig_path.read_bytes())
    save_training_csv(history, pub_fig.stem, window=int(args.plot_window))

    results = {
        "script": "train_balance_policy.py",
        "env": env_kw,
        "reward": asdict(reward_cfg),
        "velocity_penalty_coef": vel_coef,
        "reward_scale": reward_scale,
        "center_on_reset": center_on_reset,
        "angle_scale": angle_scale,
        "survival_deg": survival_deg,
        "baseline_velocity_penalty_coef": DEFAULT_VELOCITY_PENALTY_COEF,
        "baseline_reward_scale": DEFAULT_REWARD_SCALE,
        "train_steps": int(args.steps),
        "train_max_episode_steps": int(args.train_max_episode_steps),
        "n_episodes": history["n_episodes"],
        "no_randomization": bool(args.no_randomization),
        "eval": metrics,
        "model": str(model_path),
        "figure": str(fig_path),
        "history_ep_len_last50": history["ep_len"][-50:],
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nГотово.")
    print(f"  mean_len eval = {metrics['mean_len']:.1f} ± {metrics['std_len']:.1f} шагов")
    print(f"  модель: {model_path}")
    print(f"  график: {fig_path}")
    print(f"  отчёт:  {out / 'results.json'}")


if __name__ == "__main__":
    main()
