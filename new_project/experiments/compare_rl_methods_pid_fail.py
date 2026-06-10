"""
Сравнение RL-методов на задаче, где PID не справляется, + проверка переноса на разные параметры.

Методы:
  - PPO (реализация проекта)
  - A2C (on-policy actor-critic)
  - REINFORCE (policy gradient)
  - DQN

Запуск (из new_project/):
  python experiments/compare_rl_methods_pid_fail.py
  python experiments/compare_rl_methods_pid_fail.py --source-mode pid_fail_not_wins --train-steps 50000 --eval-max-steps 1200
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
FIG = EXP_DIR / "figures"
FIG_DATA = EXP_DIR / "figure_data"
for p in (ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
FIG.mkdir(parents=True, exist_ok=True)
FIG_DATA.mkdir(parents=True, exist_ok=True)

from agents import PPOAgent  # noqa: E402
from param_sweep_pid_vs_ppo import LIF_PRESETS, _cfg_id, _make_env  # noqa: E402
from ppo_checkpoint import freeze_running_stats  # noqa: E402
from train_balance_policy import _reset  # noqa: E402

PREFIX = "42"
DEFAULT_SWEEP = EXP_DIR / "runs" / "param_sweep_pid_ppo_20260603_011505"
DEFAULT_PPO_WINS_CONFIG_ID = "730e8ecd20"  # set1|N10000|w2.0|fast
DEFAULT_PID_BEATS_PPO_CONFIG_ID = "c296943706"  # set1|N10000|w0.5|fast


def _row_to_cfg(row: dict) -> dict:
    preset = str(row["lif_preset"])
    return {
        "muscle_parameter_set": str(row["muscle_parameter_set"]),
        "muscle_N": int(row["muscle_N"]),
        "muscle_w": float(row["muscle_w"]),
        "lif_preset": preset,
        "lif_params": dict(row.get("lif_params") or LIF_PRESETS[preset]),
    }


def _row_id(row: dict) -> str:
    cfg = _row_to_cfg(row)
    return row.get("config_id") or _cfg_id(cfg)


def _label(row: dict) -> str:
    return f"{row['muscle_parameter_set']}|N{row['muscle_N']}|w{row['muscle_w']}|{row['lif_preset']}"


def _read_rows(sweep_dir: Path) -> list[dict]:
    data = json.loads((sweep_dir / "sweep_results.json").read_text(encoding="utf-8"))
    rows = []
    for r in data.get("rows", []):
        if r.get("error"):
            continue
        if "pid" not in r:
            continue
        rows.append(r)
    return rows


def _pick_row_by_config_id(rows: list[dict], config_id: str) -> dict | None:
    cid = str(config_id).strip().lower()
    for r in rows:
        if str(_row_id(r)).lower() == cid:
            return r
    return None


class RunningNorm:
    def __init__(self, dim: int):
        self.count = 1e-4
        self.sum = np.zeros(dim, dtype=np.float64)
        self.sq_sum = np.zeros(dim, dtype=np.float64)
        self.mean = np.zeros(dim, dtype=np.float64)
        self.std = np.ones(dim, dtype=np.float64)

    def update(self, x: np.ndarray) -> None:
        self.count += 1.0
        self.sum += x
        self.sq_sum += x**2
        self.mean = self.sum / self.count
        var = self.sq_sum / self.count - self.mean**2
        self.std = np.sqrt(np.maximum(var, 1e-8))

    def norm(self, x: np.ndarray, update: bool = True) -> np.ndarray:
        if update:
            self.update(x)
        return ((x - self.mean) / (self.std + 1e-8)).astype(np.float32)


class ActorCriticNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, out_dim)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x):
        z = self.body(x)
        return self.actor(z), self.critic(z)


class PolicyNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class QNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_ppo(env, steps: int, seed: int) -> tuple[PPOAgent, list[float]]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    agent = PPOAgent(env, lr=3e-4, entropy_coef=0.02, clip_epsilon=0.2, update_epochs=4, batch_size=256)
    obs = _reset(env, seed)
    ep_ret, ep_returns = 0.0, []
    total_steps = 0
    while total_steps < steps:
        a, lp, v = agent.select_action(obs)
        nxt, r, term, trunc, _ = env.step(int(a))
        done = term or trunc
        agent.store_transition(obs, a, lp, v, r, done)
        obs = nxt
        ep_ret += float(r)
        total_steps += 1
        if done:
            agent.update(last_value=0.0)
            ep_returns.append(ep_ret)
            ep_ret = 0.0
            obs = _reset(env, seed + len(ep_returns) + 1)
            agent.reset_buffer()
    agent.update(last_value=0.0)
    freeze_running_stats(agent)
    return agent, ep_returns


def train_a2c(env, steps: int, seed: int) -> tuple[dict, list[float]]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.n)
    net = ActorCriticNet(obs_dim, act_dim)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    norm = RunningNorm(obs_dim)

    obs = np.asarray(_reset(env, seed), dtype=np.float32)
    gamma = 0.99
    ep_ret, ep_returns = 0.0, []
    for t in range(steps):
        nobs = norm.norm(obs, update=True)
        st = torch.from_numpy(nobs).float().unsqueeze(0)
        logits, value = net(st)
        dist = Categorical(logits=logits)
        action = dist.sample()
        logp = dist.log_prob(action)
        next_obs, reward, term, trunc, _ = env.step(int(action.item()))
        done = term or trunc
        next_nobs = norm.norm(np.asarray(next_obs, dtype=np.float32), update=True)
        nst = torch.from_numpy(next_nobs).float().unsqueeze(0)
        with torch.no_grad():
            _, next_value = net(nst)
            td_target = torch.tensor([[reward]], dtype=torch.float32) + (0.0 if done else gamma * next_value)
        advantage = td_target - value
        actor_loss = -(logp * advantage.detach().squeeze(1)).mean()
        critic_loss = 0.5 * advantage.pow(2).mean()
        entropy = dist.entropy().mean()
        loss = actor_loss + critic_loss - 0.01 * entropy
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()

        obs = np.asarray(next_obs, dtype=np.float32)
        ep_ret += float(reward)
        if done:
            ep_returns.append(ep_ret)
            ep_ret = 0.0
            obs = np.asarray(_reset(env, seed + len(ep_returns) + 11), dtype=np.float32)
    return {"net": net, "norm": norm}, ep_returns


def train_reinforce(env, steps: int, seed: int) -> tuple[dict, list[float]]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.n)
    net = PolicyNet(obs_dim, act_dim)
    opt = torch.optim.Adam(net.parameters(), lr=2e-4)
    norm = RunningNorm(obs_dim)
    gamma = 0.99

    obs = np.asarray(_reset(env, seed), dtype=np.float32)
    ep_ret, ep_returns = 0.0, []
    traj_logp: list[torch.Tensor] = []
    traj_rewards: list[float] = []
    total_steps = 0
    while total_steps < steps:
        nobs = norm.norm(obs, update=True)
        st = torch.from_numpy(nobs).float().unsqueeze(0)
        logits = net(st)
        dist = Categorical(logits=logits)
        action = dist.sample()
        logp = dist.log_prob(action)
        next_obs, reward, term, trunc, _ = env.step(int(action.item()))
        done = term or trunc
        traj_logp.append(logp)
        traj_rewards.append(float(reward))
        ep_ret += float(reward)
        total_steps += 1
        obs = np.asarray(next_obs, dtype=np.float32)

        if done:
            returns = []
            g = 0.0
            for r in reversed(traj_rewards):
                g = r + gamma * g
                returns.append(g)
            returns = list(reversed(returns))
            ret_t = torch.tensor(returns, dtype=torch.float32)
            if float(ret_t.std()) > 1e-8:
                ret_t = (ret_t - ret_t.mean()) / (ret_t.std() + 1e-8)
            loss = 0.0
            for lp, rt in zip(traj_logp, ret_t):
                loss += -lp * rt
            loss = loss / max(len(traj_logp), 1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()

            ep_returns.append(ep_ret)
            ep_ret = 0.0
            traj_logp.clear()
            traj_rewards.clear()
            obs = np.asarray(_reset(env, seed + len(ep_returns) + 101), dtype=np.float32)

    return {"net": net, "norm": norm}, ep_returns


def train_dqn(env, steps: int, seed: int) -> tuple[dict, list[float]]:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.n)
    q = QNet(obs_dim, act_dim)
    qt = QNet(obs_dim, act_dim)
    qt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=2e-4)
    norm = RunningNorm(obs_dim)
    mem: deque = deque(maxlen=100000)

    gamma = 0.99
    batch_size = 128
    warmup = 1500
    target_update = 500
    eps, eps_min, eps_decay = 1.0, 0.05, 0.9997

    obs = np.asarray(_reset(env, seed), dtype=np.float32)
    ep_ret, ep_returns = 0.0, []
    for t in range(steps):
        nobs = norm.norm(obs, update=True)
        if random.random() < eps:
            a = random.randrange(act_dim)
        else:
            with torch.no_grad():
                qv = q(torch.from_numpy(nobs).float().unsqueeze(0))
                a = int(torch.argmax(qv, dim=1).item())
        next_obs, reward, term, trunc, _ = env.step(int(a))
        done = term or trunc
        nnext = norm.norm(np.asarray(next_obs, dtype=np.float32), update=True)
        mem.append((nobs, int(a), float(reward), nnext, bool(done)))
        ep_ret += float(reward)

        if len(mem) >= max(batch_size, warmup):
            batch = random.sample(mem, batch_size)
            s = torch.tensor(np.array([b[0] for b in batch]), dtype=torch.float32)
            a_t = torch.tensor([b[1] for b in batch], dtype=torch.long)
            r_t = torch.tensor([b[2] for b in batch], dtype=torch.float32)
            ns = torch.tensor(np.array([b[3] for b in batch]), dtype=torch.float32)
            d_t = torch.tensor([b[4] for b in batch], dtype=torch.bool)

            q_sa = q(s).gather(1, a_t.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                next_q = qt(ns).max(dim=1).values
                y = r_t + (~d_t).float() * gamma * next_q
            loss = F.smooth_l1_loss(q_sa, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q.parameters(), 1.0)
            opt.step()

        if t % target_update == 0 and t > 0:
            qt.load_state_dict(q.state_dict())
        eps = max(eps_min, eps * eps_decay)
        obs = np.asarray(next_obs, dtype=np.float32)
        if done:
            ep_returns.append(ep_ret)
            ep_ret = 0.0
            obs = np.asarray(_reset(env, seed + len(ep_returns) + 1001), dtype=np.float32)
    return {"q": q, "norm": norm}, ep_returns


def _policy_action(method: str, model, obs: np.ndarray) -> int:
    if method == "PPO":
        with torch.no_grad():
            ns = model.normalize_state(obs)
            st = torch.FloatTensor(ns).unsqueeze(0)
            probs, _ = model.network(st)
            return int(torch.argmax(probs, dim=1).item())
    if method == "A2C":
        norm = model["norm"].norm(obs, update=False)
        with torch.no_grad():
            logits, _ = model["net"](torch.from_numpy(norm).float().unsqueeze(0))
            return int(torch.argmax(logits, dim=1).item())
    if method == "REINFORCE":
        norm = model["norm"].norm(obs, update=False)
        with torch.no_grad():
            logits = model["net"](torch.from_numpy(norm).float().unsqueeze(0))
            return int(torch.argmax(logits, dim=1).item())
    if method == "DQN":
        norm = model["norm"].norm(obs, update=False)
        with torch.no_grad():
            qv = model["q"](torch.from_numpy(norm).float().unsqueeze(0))
            return int(torch.argmax(qv, dim=1).item())
    raise ValueError(method)


def eval_method(method: str, model, env, seeds: list[int], max_steps: int) -> dict:
    lens = []
    for sd in seeds:
        obs = np.asarray(_reset(env, sd), dtype=np.float32)
        n = 0
        for _ in range(max_steps):
            a = _policy_action(method, model, obs)
            obs, _, term, trunc, _ = env.step(a)
            obs = np.asarray(obs, dtype=np.float32)
            n += 1
            if term or trunc:
                break
        lens.append(n)
    return {
        "mean_len": float(np.mean(lens)),
        "std_len": float(np.std(lens)),
        "min_len": int(np.min(lens)),
        "max_len": int(np.max(lens)),
    }


def _plot_training_curves(
    curves: dict[str, list[float]],
    out_path: Path,
    *,
    smooth_window: int = 25,
    per_policy_prefix: str | None = None,
) -> list[Path]:
    saved: list[Path] = []
    fig, ax = plt.subplots(figsize=(10, 5))
    for k, v in curves.items():
        if not v:
            continue
        ax.plot(v, alpha=0.35, lw=1.0, label=f"{k} return")
        w = int(max(5, smooth_window))
        if len(v) >= w:
            mv = np.convolve(v, np.ones(w) / w, mode="valid")
            ax.plot(np.arange(w - 1, len(v)), mv, lw=2.0, label=f"{k} MA{w}")
            plateau = float(np.mean(mv[-min(len(mv), w):]))
            ax.axhline(plateau, ls="--", lw=0.8, alpha=0.35)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode return")
    ax.set_title("RL training curves (with moving-average plateaus)")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    saved.append(out_path)

    if per_policy_prefix:
        for k, v in curves.items():
            if not v:
                continue
            fig_i, ax_i = plt.subplots(figsize=(9, 4.5))
            ax_i.plot(v, alpha=0.3, lw=1.0, label=f"{k} return")
            w = int(max(5, smooth_window))
            if len(v) >= w:
                mv = np.convolve(v, np.ones(w) / w, mode="valid")
                x = np.arange(w - 1, len(v))
                ax_i.plot(x, mv, lw=2.2, label=f"MA{w}")
                # Плато оцениваем по последнему окну сглаженной кривой.
                plateau = float(np.mean(mv[-min(len(mv), w):]))
                ax_i.axhline(plateau, color="gray", ls="--", lw=1.0, label=f"plateau≈{plateau:.1f}")
            ax_i.set_title(f"{k} training")
            ax_i.set_xlabel("Episode")
            ax_i.set_ylabel("Episode return")
            ax_i.grid(True, alpha=0.3)
            ax_i.legend(fontsize=8, loc="best")
            fig_i.tight_layout()
            p = out_path.parent / f"{per_policy_prefix}_{k.lower()}_training_curve.png"
            fig_i.savefig(p, dpi=150)
            plt.close(fig_i)
            saved.append(p)
    return saved


def _plot_method_summary(rows: list[dict], out_path: Path) -> None:
    methods = list(dict.fromkeys(r["method"] for r in rows))
    agg = []
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        agg.append(
            {
                "method": m,
                "mean_len": float(np.mean([r["eval_mean_len"] for r in sub])),
                "std_len": float(np.std([r["eval_mean_len"] for r in sub])),
            }
        )
    agg.sort(key=lambda x: x["mean_len"], reverse=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(agg))
    ax.bar(x, [a["mean_len"] for a in agg], yerr=[a["std_len"] for a in agg], capsize=4, color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels([a["method"] for a in agg])
    ax.set_ylabel("mean_len across target configs")
    ax.set_title("Generalization score by RL method")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_method_target_heatmap(rows: list[dict], out_path: Path, max_steps: int) -> None:
    methods = list(dict.fromkeys(r["method"] for r in rows))
    targets = list(dict.fromkeys(r["target_label"] for r in rows))
    mat = np.full((len(methods), len(targets)), np.nan, dtype=float)
    for r in rows:
        i = methods.index(r["method"])
        j = targets.index(r["target_label"])
        mat[i, j] = float(r["eval_mean_len"])

    fig, ax = plt.subplots(figsize=(max(12, 0.45 * len(targets)), 4.5))
    im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=float(max_steps))
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels(methods)
    ax.set_xticks(np.arange(len(targets)))
    ax.set_xticklabels(targets, rotation=65, ha="right", fontsize=7)
    ax.set_xlabel("Target config")
    ax.set_ylabel("RL method")
    ax.set_title("Transfer performance (mean_len)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("mean_len")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _write_report(path: Path, train_row: dict, seeds: list[int], max_steps: int, eval_rows: list[dict]) -> None:
    methods = list(dict.fromkeys(r["method"] for r in eval_rows))
    aggr = []
    for m in methods:
        sub = [r for r in eval_rows if r["method"] == m]
        aggr.append(
            {
                "method": m,
                "mean_len": float(np.mean([r["eval_mean_len"] for r in sub])),
                "median_len": float(np.median([r["eval_mean_len"] for r in sub])),
                "success_800": float(np.mean([r["eval_mean_len"] >= 800 for r in sub])),
            }
        )
    aggr.sort(key=lambda x: x["mean_len"], reverse=True)

    train_gain = {}
    for m in methods:
        sub = [r for r in eval_rows if r["method"] == m]
        if sub:
            train_gain[m] = float(sub[0].get("train_return_gain", 0.0))

    lines = [
        "# 42. Сравнение RL-методов на PID-fail задаче",
        "",
        "## Протокол",
        "",
        "Обучение всех методов выполняется на одной `PID-fail` конфигурации, затем оценивается перенос на разные параметры системы.",
        f"- train-source: `{_label(train_row)}`",
        f"- target-конфиги: `{len(list(dict.fromkeys(r['target_label'] for r in eval_rows)))}`",
        f"- seeds eval: `{seeds}`",
        f"- max_steps eval: `{max_steps}`",
        "",
        "## Графики",
        "",
        "![Кривые обучения методов](figures/42_rl_methods_training_curves.png)",
        "",
        "![Сравнение методов по переносу](figures/42_rl_methods_generalization_summary.png)",
        "",
        "![Heatmap метод × target](figures/42_rl_methods_target_heatmap.png)",
        "",
        "## Таблица (агрегировано по target)",
        "",
        "| Method | mean_len | median_len | success@800 |",
        "|---|---:|---:|---:|",
    ]
    for a in aggr:
        lines.append(f"| {a['method']} | {a['mean_len']:.1f} | {a['median_len']:.1f} | {100*a['success_800']:.1f}% |")
    lines.extend(
        [
            "",
            "## Проверка, что методы обучаются (gain на train-source)",
            "",
            "| Method | train return gain (last20 - first20) |",
            "|---|---:|",
        ]
    )
    for m in methods:
        lines.append(f"| {m} | {train_gain.get(m, 0.0):.2f} |")
    lines.extend(
        [
            "",
            "## Артефакты",
            "",
            "- CSV: `figure_data/42_rl_methods_cross_eval.csv`",
            "- JSON: `figure_data/42_rl_methods_summary.json`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-dir", type=Path, default=DEFAULT_SWEEP)
    ap.add_argument("--train-steps", type=int, default=40000)
    ap.add_argument("--eval-max-steps", type=int, default=1200)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--smooth-window", type=int, default=25, help="окно MA для визуализации плато")
    ap.add_argument(
        "--source-mode",
        type=str,
        choices=("ppo_wins", "pid_fail_not_wins"),
        default="ppo_wins",
        help="какой пул конфигов использовать для train-source",
    )
    ap.add_argument("--train-source-index", type=int, default=0, help="индекс внутри выбранного source-пула")
    ap.add_argument(
        "--source-config-id",
        type=str,
        default=DEFAULT_PPO_WINS_CONFIG_ID,
        help=(
            "точный config_id train-source (имеет приоритет над source-mode/index). "
            f"Примеры: PPO>wins={DEFAULT_PPO_WINS_CONFIG_ID}, PID>PPO={DEFAULT_PID_BEATS_PPO_CONFIG_ID}"
        ),
    )
    args = ap.parse_args()

    np.random.seed(0)
    random.seed(0)
    torch.manual_seed(0)

    rows = _read_rows(args.sweep_dir)
    if args.source_config_id:
        train_row = _pick_row_by_config_id(rows, str(args.source_config_id))
        if train_row is None:
            raise SystemExit(f"source-config-id не найден в sweep_results.json: {args.source_config_id}")
        pool_name = f"explicit config_id={_row_id(train_row)}"
    else:
        if args.source_mode == "ppo_wins":
            pool = [r for r in rows if r.get("ppo_wins")]
            # Стабильный откат к лучшему известному PPO (по запасу над PID).
            pool.sort(key=lambda r: (float(r["ppo"]["mean_len"]) - float(r["pid"]["mean_len"])), reverse=True)
            pool_name = "ppo_wins (sorted by PPO-PID gap desc)"
        else:
            pool = [r for r in rows if r.get("pid_fail") and not r.get("ppo_wins")]
            pool.sort(key=lambda r: (float(r["ppo"]["mean_len"]) - float(r["pid"]["mean_len"])))
            pool_name = "pid_fail_not_wins (sorted by PPO-PID gap)"
        if not pool:
            raise SystemExit(f"Пустой source-пул: {args.source_mode}")
        if args.train_source_index < 0 or args.train_source_index >= len(pool):
            raise SystemExit(f"train-source-index вне диапазона [0, {len(pool)-1}]")
        train_row = pool[int(args.train_source_index)]
    train_cfg = _row_to_cfg(train_row)
    theta_deg = float(train_row.get("theta_threshold_deg", 24.0))
    reward_mode = str(train_row.get("reward_mode", "phase3"))

    print(f"Source mode: {pool_name}", flush=True)
    print(f"Train source: {_label(train_row)}", flush=True)
    print(
        f"Train source stats: PID={float(train_row['pid']['mean_len']):.1f}, "
        f"PPO={float(train_row['ppo']['mean_len']):.1f}, ppo_wins={bool(train_row.get('ppo_wins'))}",
        flush=True,
    )
    print(f"Train steps per method: {args.train_steps}", flush=True)

    methods = ["PPO", "A2C", "REINFORCE", "DQN"]
    models = {}
    train_curves: dict[str, list[float]] = {}

    for m in methods:
        env = _make_env(train_cfg, theta_deg, reward_mode=reward_mode)
        print(f"Training {m}...", flush=True)
        if m == "PPO":
            model, curve = train_ppo(env, steps=int(args.train_steps), seed=0)
        elif m == "A2C":
            model, curve = train_a2c(env, steps=int(args.train_steps), seed=0)
        elif m == "REINFORCE":
            model, curve = train_reinforce(env, steps=int(args.train_steps), seed=0)
        elif m == "DQN":
            model, curve = train_dqn(env, steps=int(args.train_steps), seed=0)
        else:
            raise ValueError(m)
        env.close()
        models[m] = model
        train_curves[m] = curve
        print(f"  {m}: episodes={len(curve)}", flush=True)

    train_gain = {}
    for m, curve in train_curves.items():
        if len(curve) >= 40:
            train_gain[m] = float(np.mean(curve[-20:]) - np.mean(curve[:20]))
        elif len(curve) >= 10:
            k = max(3, len(curve) // 4)
            train_gain[m] = float(np.mean(curve[-k:]) - np.mean(curve[:k]))
        else:
            train_gain[m] = 0.0

    eval_rows: list[dict] = []
    for m in methods:
        print(f"Evaluating {m} on {len(rows)} target configs...", flush=True)
        model = models[m]
        for i, tgt in enumerate(rows):
            tgt_cfg = _row_to_cfg(tgt)
            tgt_theta = float(tgt.get("theta_threshold_deg", 24.0))
            tgt_reward_mode = str(tgt.get("reward_mode", "phase3"))
            env = _make_env(tgt_cfg, tgt_theta, reward_mode=tgt_reward_mode)
            met = eval_method(m, model, env, list(args.seeds), max_steps=int(args.eval_max_steps))
            env.close()
            eval_rows.append(
                {
                    "method": m,
                    "train_source": _label(train_row),
                    "target_label": _label(tgt),
                    "target_config_id": _row_id(tgt),
                    "target_pid_mean_len": float(tgt["pid"]["mean_len"]),
                    "target_own_ppo_mean_len": float(tgt["ppo"]["mean_len"]) if "ppo" in tgt else float("nan"),
                    "eval_mean_len": float(met["mean_len"]),
                    "eval_std_len": float(met["std_len"]),
                    "eval_min_len": int(met["min_len"]),
                    "eval_max_len": int(met["max_len"]),
                    "train_return_gain": float(train_gain[m]),
                }
            )
            if (i + 1) % 10 == 0 or i + 1 == len(rows):
                print(f"  {m}: {i+1}/{len(rows)}", flush=True)

    training_plots = _plot_training_curves(
        train_curves,
        FIG / f"{PREFIX}_rl_methods_training_curves.png",
        smooth_window=int(args.smooth_window),
        per_policy_prefix=f"{PREFIX}_rl_methods",
    )
    _plot_method_summary(eval_rows, FIG / f"{PREFIX}_rl_methods_generalization_summary.png")
    _plot_method_target_heatmap(eval_rows, FIG / f"{PREFIX}_rl_methods_target_heatmap.png", max_steps=int(args.eval_max_steps))

    csv_path = FIG_DATA / f"{PREFIX}_rl_methods_cross_eval.csv"
    _write_csv(csv_path, eval_rows)
    agg = []
    for m in methods:
        sub = [r for r in eval_rows if r["method"] == m]
        agg.append(
            {
                "method": m,
                "mean_len": float(np.mean([r["eval_mean_len"] for r in sub])),
                "median_len": float(np.median([r["eval_mean_len"] for r in sub])),
                "success_800_rate": float(np.mean([r["eval_mean_len"] >= 800 for r in sub])),
            }
        )
    agg.sort(key=lambda x: x["mean_len"], reverse=True)
    js = {
        "source_mode": str(args.source_mode),
        "train_source": _label(train_row),
        "train_source_pid_mean_len": float(train_row["pid"]["mean_len"]),
        "train_source_ppo_mean_len": float(train_row["ppo"]["mean_len"]),
        "train_source_ppo_wins": bool(train_row.get("ppo_wins")),
        "train_steps_per_method": int(args.train_steps),
        "eval_seeds": list(args.seeds),
        "eval_max_steps": int(args.eval_max_steps),
        "train_return_gain": {k: float(v) for k, v in train_gain.items()},
        "method_summary": agg,
    }
    json_path = FIG_DATA / f"{PREFIX}_rl_methods_summary.json"
    json_path.write_text(json.dumps(js, indent=2, ensure_ascii=False), encoding="utf-8")

    report_path = EXP_DIR / "RL_METHODS_COMPARISON_REPORT.md"
    _write_report(
        path=report_path,
        train_row=train_row,
        seeds=list(args.seeds),
        max_steps=int(args.eval_max_steps),
        eval_rows=eval_rows,
    )

    print("Saved:", flush=True)
    for p in training_plots:
        print(" ", p, flush=True)
    print(" ", FIG / f"{PREFIX}_rl_methods_generalization_summary.png", flush=True)
    print(" ", FIG / f"{PREFIX}_rl_methods_target_heatmap.png", flush=True)
    print(" ", csv_path, flush=True)
    print(" ", json_path, flush=True)
    print(" ", report_path, flush=True)


if __name__ == "__main__":
    main()
