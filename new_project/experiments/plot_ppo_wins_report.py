"""
Отчёт по 6 конфигам ppo_wins (свип param_sweep, phase3):
  1) графики обучения PPO (переобучение с сохранением history, если нет CSV)
  2) сравнение PID / нечёткий / PPO
  3) θ(t), θ̇(t), координаты конца стержня x(t), y(t)

Запуск из new_project/:
  python experiments/plot_ppo_wins_report.py
  python experiments/plot_ppo_wins_report.py --skip-retrain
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
VAULT_FIG = Path(r"C:\Users\vvguba\OneDrive\Документы\Obsidian Vault\Muscle_Pole\figures")
VAULT_REPORT = Path(r"C:\Users\vvguba\OneDrive\Документы\Obsidian Vault\Muscle_Pole\REPORT.md")
for p in (ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from classic_controllers import DiscretePIDController, FuzzyBalanceController  # noqa: E402
from checklist_runner_phase3 import eval_classic  # noqa: E402
from param_sweep_pid_vs_ppo import LIF_PRESETS, _cfg_id, _make_env  # noqa: E402
from plot_balance_phase_portrait import _PpoCfg  # noqa: E402
from ppo_checkpoint import freeze_running_stats, load_ppo_agent  # noqa: E402
from run_experiments import rollout_env  # noqa: E402
from train_balance_policy import (  # noqa: E402
    TRAIN_PLOT_WINDOW,
    _reset,
    eval_policy,
    plot_training,
    save_training_csv,
    train_ppo,
)

COLORS = {"PID": "#4a90d9", "Нечёткий": "#e6a23c", "PPO": "#2ca02c"}
DEFAULT_SWEEP = EXP_DIR / "runs" / "param_sweep_pid_ppo_20260603_011505"
PREFIX = "37"


def _row_to_cfg(row: dict) -> dict:
    preset = str(row["lif_preset"])
    return {
        "muscle_parameter_set": str(row["muscle_parameter_set"]),
        "muscle_N": int(row["muscle_N"]),
        "muscle_w": float(row["muscle_w"]),
        "lif_preset": preset,
        "lif_params": dict(row.get("lif_params") or LIF_PRESETS[preset]),
    }


def _label(row: dict) -> str:
    return (
        f"{row['muscle_parameter_set']} N={row['muscle_N']} w={row['muscle_w']} "
        f"{row['lif_preset']}"
    )


def _short_label(row: dict) -> str:
    return f"{row['muscle_parameter_set']}\nN={row['muscle_N']} w={row['muscle_w']}\n{row['lif_preset']}"


def _pole_xy(theta: np.ndarray, length: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    x = length * np.sin(theta)
    y = length * np.cos(theta)
    return x, y


def rollout_ppo(agent, env, max_steps: int, seed: int) -> dict:
    freeze_running_stats(agent)
    obs = _reset(env, seed)
    agent.network.eval()
    thetas, wds, forces = [], [], []
    total_r = 0.0
    for _ in range(max_steps):
        with torch.no_grad():
            ns = agent.normalize_state(obs)
            st = torch.FloatTensor(ns).unsqueeze(0)
            probs, _ = agent.network(st)
            a = int(torch.argmax(probs).item())
        obs, r, term, trunc, _ = env.step(a)
        total_r += float(r)
        thetas.append(float(env.state[0]))
        wds.append(float(env.state[1]))
        forces.append(env.episode_forces[-1] if env.episode_forces else 0.0)
        if term or trunc:
            break
    th = np.array(thetas)
    return {
        "length": len(thetas),
        "reward": total_r,
        "theta": th,
        "theta_dot": np.array(wds),
        "force": np.array(forces),
        "x_tip": _pole_xy(th)[0],
        "y_tip": _pole_xy(th)[1],
    }


def _history_csv_candidates(sweep_dir: Path, cid: str) -> list[Path]:
    return [
        sweep_dir / cid / "training_history.csv",
        FIG_DATA / f"training_{cid}.csv",
    ]


def _persist_history(history: dict, sweep_dir: Path, cid: str, row: dict) -> Path:
    out_cfg = sweep_dir / cid
    out_cfg.mkdir(parents=True, exist_ok=True)
    (out_cfg / "figures").mkdir(exist_ok=True)
    csv_global = save_training_csv(history, f"training_{cid}", window=TRAIN_PLOT_WINDOW)
    hist_csv = out_cfg / "training_history.csv"
    hist_csv.write_bytes(csv_global.read_bytes())
    plot_training(
        history,
        out_cfg / "figures" / "training_curve.png",
        title=f"PPO: {_label(row)}",
        window=TRAIN_PLOT_WINDOW,
    )
    return hist_csv


def _ensure_training_history(
    cfg: dict,
    row: dict,
    sweep_dir: Path,
    train_steps: int,
    skip_retrain: bool,
    force: bool = False,
) -> tuple[Path | None, dict | None]:
    cid = row.get("config_id") or _cfg_id(cfg)
    out_cfg = sweep_dir / cid
    hist_png = out_cfg / "figures" / "training_curve.png"
    for p in _history_csv_candidates(sweep_dir, cid):
        if p.is_file() and (skip_retrain or not force):
            return hist_png if hist_png.is_file() else None, None
    if skip_retrain:
        return None, None

    print(f"  train {train_steps} steps -> {cid}", flush=True)
    theta_deg = float(row.get("theta_threshold_deg", 24.0))
    reward_mode = str(row.get("reward_mode", "phase3"))
    env = _make_env(cfg, theta_deg, reward_mode=reward_mode)
    agent, history = train_ppo(env, steps=int(train_steps), train_seed=0, max_episode_steps=2000)
    env.close()
    _persist_history(history, sweep_dir, cid, row)
    from ppo_checkpoint import save_ppo_agent

    save_ppo_agent(agent, out_cfg / "models" / "ppo_balance.pt")
    print(f"  saved history: {out_cfg / 'training_history.csv'}", flush=True)
    return hist_png, history


def _load_history_csv(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    return {
        "ep_len": [float(r["ep_len"]) for r in rows],
        "ep_return_mean": [float(r.get("ep_return_mean", r.get("ep_return", 0))) for r in rows],
    }


def plot_training_grid(wins: list[dict], sweep_dir: Path, out_png: Path, skip_retrain: bool, train_steps: int):
    n = len(wins)
    ncol = 3
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.8 * nrow))
    axes = np.atleast_2d(axes)
    w = TRAIN_PLOT_WINDOW
    for idx, row in enumerate(wins):
        r, c = divmod(idx, ncol)
        ax = axes[r, c]
        cfg = _row_to_cfg(row)
        cid = row.get("config_id") or _cfg_id(cfg)
        hist = None
        for p in _history_csv_candidates(sweep_dir, cid):
            hist = _load_history_csv(p)
            if hist is not None:
                break
        if hist is None and not skip_retrain:
            _ensure_training_history(cfg, row, sweep_dir, train_steps, skip_retrain=False)
            for p in _history_csv_candidates(sweep_dir, cid):
                hist = _load_history_csv(p)
                if hist is not None:
                    break
        if hist is None:
            ax.text(0.5, 0.5, "нет history\nзапустите\n--retrain-only", ha="center", va="center", fontsize=9)
            ax.set_title(_short_label(row), fontsize=8)
            continue
        ep_len = np.array(hist["ep_len"])
        ep_rps = np.array(hist["ep_return_mean"])
        ep = np.arange(len(ep_len))
        if len(ep_len) >= w:
            k = np.ones(w) / w
            smooth_len = np.convolve(ep_len, k, mode="valid")
            smooth_rps = np.convolve(ep_rps, k, mode="valid")
            xe = ep[w - 1 :]
        else:
            smooth_len, smooth_rps, xe = ep_len, ep_rps, ep
        ax2 = ax.twinx()
        ax.plot(xe, smooth_len, color="#2ca02c", lw=1.2, label="длина эп.")
        ax2.plot(xe, smooth_rps, color="#9467bd", lw=1.0, alpha=0.85, label="r/step")
        ax.axhline(2000, color="gray", ls="--", lw=0.6, alpha=0.5)
        ax.set_title(_short_label(row), fontsize=8)
        ax.set_xlabel("эпизод", fontsize=7)
        ax.set_ylabel("шаги", fontsize=7)
        ax.grid(True, alpha=0.25)
    for idx in range(n, nrow * ncol):
        r, c = divmod(idx, ncol)
        axes[r, c].axis("off")
    fig.suptitle("Обучение PPO на конфигах ppo_wins (phase3, сглаживание w=5)", fontsize=11)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_compare_grid(
    wins: list[dict],
    sweep_dir: Path,
    seeds: list[int],
    max_steps: int,
    out_png: Path,
) -> dict:
    n = len(wins)
    ncol = 3
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 4 * nrow))
    axes = np.atleast_2d(axes)
    summary = []
    for idx, row in enumerate(wins):
        r, c = divmod(idx, ncol)
        ax = axes[r, c]
        cfg = _row_to_cfg(row)
        cid = row.get("config_id") or _cfg_id(cfg)
        theta_deg = float(row.get("theta_threshold_deg", 24.0))
        reward_mode = str(row.get("reward_mode", "phase3"))
        env = _make_env(cfg, theta_deg, reward_mode=reward_mode)
        pid = DiscretePIDController()
        fuzz = FuzzyBalanceController()
        m_pid = eval_classic(env, pid, seeds, max_steps=max_steps)
        m_fz = eval_classic(env, fuzz, seeds, max_steps=max_steps)
        ckpt = sweep_dir / cid / "models" / "ppo_balance.pt"
        agent = load_ppo_agent(env, ckpt, _PpoCfg())
        freeze_running_stats(agent)
        m_ppo = eval_policy(env, agent, seeds, max_steps=max_steps)
        env.close()
        names = ["PID", "Нечёткий", "PPO"]
        means = [m_pid["mean_len"], m_fz["mean_len"], m_ppo["mean_len"]]
        stds = [m_pid["std_len"], m_fz["std_len"], m_ppo["std_len"]]
        x = np.arange(3)
        ax.bar(x, means, yerr=stds, capsize=4, color=[COLORS[n] for n in names], alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8)
        ax.axhline(max_steps, color="gray", ls="--", lw=0.6, alpha=0.5)
        ax.set_title(_short_label(row), fontsize=8)
        ax.set_ylabel("mean_len")
        ax.grid(True, axis="y", alpha=0.3)
        summary.append({"label": _label(row), "PID": m_pid, "Fuzzy": m_fz, "PPO": m_ppo})
    for idx in range(n, nrow * ncol):
        r, c = divmod(idx, ncol)
        axes[r, c].axis("off")
    fig.suptitle(
        f"PID / нечёткий / PPO на конфигах ppo_wins (θ=24°, {len(seeds)} seeds)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return summary


def plot_timeseries_page(
    wins: list[dict],
    sweep_dir: Path,
    seed: int,
    max_steps: int,
    out_theta: Path,
    out_coords: Path,
) -> None:
    n = len(wins)
    ncol = 2
    nrow = (n + ncol - 1) // ncol
    fig_th, axes_th = plt.subplots(nrow * 2, ncol, figsize=(7 * ncol, 2.8 * nrow * 2), sharex=True)
    fig_xy, axes_xy = plt.subplots(nrow * 2, ncol, figsize=(7 * ncol, 2.8 * nrow * 2), sharex=True)
    if ncol == 1:
        axes_th = axes_th.reshape(-1, 1)
        axes_xy = axes_xy.reshape(-1, 1)

    csv_rows = []
    for idx, row in enumerate(wins):
        cfg = _row_to_cfg(row)
        cid = row.get("config_id") or _cfg_id(cfg)
        theta_deg = float(row.get("theta_threshold_deg", 24.0))
        reward_mode = str(row.get("reward_mode", "phase3"))
        env = _make_env(cfg, theta_deg, reward_mode=reward_mode)
        dt = float(env.tau)
        pid = DiscretePIDController()
        fuzz = FuzzyBalanceController()
        ckpt = sweep_dir / cid / "models" / "ppo_balance.pt"
        agent = load_ppo_agent(env, ckpt, _PpoCfg())
        rolls = {
            "PID": rollout_env(pid, env, max_steps=max_steps, seed=seed),
            "Нечёткий": rollout_env(fuzz, env, max_steps=max_steps, seed=seed),
            "PPO": rollout_ppo(agent, env, max_steps, seed),
        }
        for name, roll in rolls.items():
            th = roll["theta"]
            x_tip, y_tip = _pole_xy(th)
            rolls[name]["x_tip"] = x_tip
            rolls[name]["y_tip"] = y_tip
        env.close()

        col = idx % ncol
        row_b = (idx // ncol) * 2
        ax_th0 = axes_th[row_b, col]
        ax_th1 = axes_th[row_b + 1, col]
        ax_x0 = axes_xy[row_b, col]
        ax_x1 = axes_xy[row_b + 1, col]
        subtitle = _short_label(row).replace("\n", ", ")

        for name, roll in rolls.items():
            t = np.arange(len(roll["theta"])) * dt
            c = COLORS[name]
            ax_th0.plot(t, np.degrees(roll["theta"]), lw=0.85, color=c, label=f"{name} L={roll['length']}")
            ax_th1.plot(t, np.degrees(roll["theta_dot"]), lw=0.85, color=c, label=name)
            ax_x0.plot(t, roll["x_tip"], lw=0.85, color=c, label=name)
            ax_x1.plot(t, roll["y_tip"], lw=0.85, color=c, label=name)
            for i in range(len(roll["theta"])):
                csv_rows.append(
                    {
                        "config": _label(row),
                        "controller": name,
                        "seed": seed,
                        "step": i,
                        "t_s": float(i * dt),
                        "theta_deg": float(np.degrees(roll["theta"][i])),
                        "theta_dot_deg_s": float(np.degrees(roll["theta_dot"][i])),
                        "x_tip_m": float(roll["x_tip"][i]),
                        "y_tip_m": float(roll["y_tip"][i]),
                        "length": int(roll["length"]),
                    }
                )

        for ax in (ax_th0, ax_th1, ax_x0, ax_x1):
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=6, loc="best")
        ax_th0.axhline(theta_deg, color="r", ls="--", lw=0.5, alpha=0.4)
        ax_th0.axhline(-theta_deg, color="r", ls="--", lw=0.5, alpha=0.4)
        ax_th0.set_ylabel(r"$\theta$, °")
        ax_th1.set_ylabel(r"$\dot\theta$, °/с")
        ax_x0.set_ylabel(r"$x$, м")
        ax_x1.set_ylabel(r"$y$, м")
        ax_th0.set_title(subtitle, fontsize=8)
        if row_b + 1 == nrow * 2 - 1:
            ax_th1.set_xlabel("t, с")
            ax_x1.set_xlabel("t, с")

    fig_th.suptitle(f"Угол и скорость (seed={seed})", fontsize=11)
    fig_xy.suptitle(f"Координаты конца стержня (seed={seed})", fontsize=11)
    fig_th.tight_layout()
    fig_xy.tight_layout()
    fig_th.savefig(out_theta, dpi=150)
    fig_xy.savefig(out_coords, dpi=150)
    plt.close(fig_th)
    plt.close(fig_xy)

    csv_path = FIG_DATA / f"{PREFIX}_ppo_wins_timeseries.csv"
    FIG_DATA.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)


def _append_report_section(paths: dict, wins: list[dict], sweep_dir: Path):
    if not VAULT_REPORT.is_file():
        return
    lines = [
        "",
        "---",
        "",
        "### 11.17. Отчёт по 6 конфигам «PID fail, PPO ok» (phase3, свип `011505`)",
        "",
        "**Скрипт:** `experiments/plot_ppo_wins_report.py`.",
        "",
        "| set | N | w | LIF | PID | PPO |",
        "|-----|---|---|-----|-----|-----|",
    ]
    for row in wins:
        lines.append(
            f"| {row['muscle_parameter_set']} | {row['muscle_N']} | {row['muscle_w']} | "
            f"{row['lif_preset']} | {row['pid']['mean_len']:.0f} | {row['ppo']['mean_len']:.0f} |"
        )
    lines.extend(
        [
            "",
            "#### 1. Обучение PPO",
            "",
            "![Обучение PPO на ppo_wins](figures/37_ppo_wins_training_grid.png)",
            "",
            "#### 2. Сравнение PID / нечёткий / PPO",
            "",
            "![Сравнение регуляторов](figures/37_ppo_wins_compare_pid_fuzzy_ppo.png)",
            "",
            "#### 3. Временные ряды θ, θ̇ и координаты конца стержня",
            "",
            "![θ и θ̇](figures/37_ppo_wins_timeseries_theta.png)",
            "",
            "![x, y конца стержня](figures/37_ppo_wins_timeseries_coords.png)",
            "",
            f"CSV: `new_project/experiments/figure_data/{PREFIX}_ppo_wins_timeseries.csv`",
            "",
            f"Модели: `experiments/runs/param_sweep_pid_ppo_20260603_011505/<config_id>/models/ppo_balance.pt`",
            "",
        ]
    )
    text = VAULT_REPORT.read_text(encoding="utf-8")
    marker = "### 11.17."
    if marker in text:
        head = text.split(marker)[0].rstrip()
        VAULT_REPORT.write_text(head + "\n".join(lines), encoding="utf-8")
    else:
        with VAULT_REPORT.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-dir", type=Path, default=DEFAULT_SWEEP)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--portrait-seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--train-steps", type=int, default=200_000)
    ap.add_argument("--skip-retrain", action="store_true", help="не переобучать; только eval-графики")
    ap.add_argument("--retrain-only", action="store_true", help="только сохранить кривые обучения")
    args = ap.parse_args()

    data = json.loads((args.sweep_dir / "sweep_results.json").read_text(encoding="utf-8"))
    wins = [r for r in data["rows"] if r.get("ppo_wins")]
    if not wins:
        raise SystemExit("Нет ppo_wins в sweep_results.json")

    print(f"Конфигов ppo_wins: {len(wins)}", flush=True)
    FIG.mkdir(parents=True, exist_ok=True)

    if not args.retrain_only:
        p_cmp = FIG / f"{PREFIX}_ppo_wins_compare_pid_fuzzy_ppo.png"
        summary = plot_compare_grid(wins, args.sweep_dir, args.seeds, args.max_steps, p_cmp)
        (args.sweep_dir / "compare_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        plot_timeseries_page(
            wins,
            args.sweep_dir,
            args.portrait_seed,
            args.max_steps,
            FIG / f"{PREFIX}_ppo_wins_timeseries_theta.png",
            FIG / f"{PREFIX}_ppo_wins_timeseries_coords.png",
        )
        print("Сравнение и временные ряды:", p_cmp, flush=True)

    p_train = FIG / f"{PREFIX}_ppo_wins_training_grid.png"
    if not args.skip_retrain:
        for i, row in enumerate(wins):
            cfg = _row_to_cfg(row)
            print(f"[{i+1}/{len(wins)}] retrain {_label(row)}", flush=True)
            _ensure_training_history(cfg, row, args.sweep_dir, args.train_steps, skip_retrain=False)
            plot_training_grid(wins, args.sweep_dir, p_train, skip_retrain=True, train_steps=args.train_steps)
            VAULT_FIG.mkdir(parents=True, exist_ok=True)
            (VAULT_FIG / p_train.name).write_bytes(p_train.read_bytes())

    plot_training_grid(wins, args.sweep_dir, p_train, skip_retrain=True, train_steps=args.train_steps)

    VAULT_FIG.mkdir(parents=True, exist_ok=True)
    for p in FIG.glob(f"{PREFIX}_ppo_wins_*.png"):
        (VAULT_FIG / p.name).write_bytes(p.read_bytes())

    paths = {p.name: str(p) for p in FIG.glob(f"{PREFIX}_ppo_wins_*.png")}
    _append_report_section(paths, wins, args.sweep_dir)
    print("Готово:", paths, flush=True)


if __name__ == "__main__":
    main()
