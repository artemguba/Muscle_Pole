"""
θ(t) и θ̇(t) для обученной политики балансировки.

Запуск из new_project/:
  python experiments/plot_balance_timeseries.py
  python experiments/plot_balance_timeseries.py --run-dir experiments/runs/balance_train_20260602_225215
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
FIG = EXP_DIR / "figures"
FIG_DATA = EXP_DIR / "figure_data"
for p in (ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
FIG_DATA.mkdir(parents=True, exist_ok=True)

from plot_balance_phase_portrait import (  # noqa: E402
    DEFAULT_RUN,
    _PpoCfg,
    _load_agent,
    _load_results,
    _make_env_from_results,
    rollout_balance,
)

DEFAULT_RUN_LATEST = EXP_DIR / "runs" / "balance_train_20260602_225215"


def _save_csv(
    path: Path,
    seed: int,
    t_s: np.ndarray,
    theta_deg: np.ndarray,
    theta_dot_deg_s: np.ndarray,
    roll: dict,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["seed", "step", "t_s", "theta_deg", "theta_dot_deg_s", "roll_length"],
        )
        w.writeheader()
        for i in range(len(t_s)):
            w.writerow(
                {
                    "seed": seed,
                    "step": i,
                    "t_s": float(t_s[i]),
                    "theta_deg": float(theta_deg[i]),
                    "theta_dot_deg_s": float(theta_dot_deg_s[i]),
                    "roll_length": int(roll["length"]),
                }
            )


def plot_timeseries(
    roll: dict,
    dt_s: float,
    seed: int,
    theta_thr_deg: float,
    out_png: Path,
    env_label: str,
) -> None:
    n = len(roll["theta"])
    t = np.arange(n, dtype=float) * float(dt_s)
    theta_deg = np.degrees(roll["theta"])
    theta_dot_deg_s = np.degrees(roll["theta_dot"])

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax0.plot(t, theta_deg, lw=1.0, color="#2ca02c", label=r"$\theta$")
    ax0.axhline(0, color="k", lw=0.4, alpha=0.35)
    ax0.axhline(theta_thr_deg, color="r", ls="--", lw=0.8, alpha=0.5)
    ax0.axhline(-theta_thr_deg, color="r", ls="--", lw=0.8, alpha=0.5)
    ax0.set_ylabel(r"$\theta$, °")
    ax0.set_title(f"Балансировка PPO (seed={seed}, L={roll['length']} шаг, dt={dt_s*1000:.0f} мс)\n{env_label}")
    ax0.legend(loc="upper right", fontsize=8)
    ax0.grid(True, alpha=0.3)

    ax1.plot(t, theta_dot_deg_s, lw=1.0, color="#1f77b4", label=r"$\dot\theta$")
    ax1.axhline(0, color="k", lw=0.4, alpha=0.35)
    ax1.set_ylabel(r"$\dot\theta$, °/с")
    ax1.set_xlabel("время, с")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(True, alpha=0.3)

    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_LATEST)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--output-prefix", type=str, default="31")
    ap.add_argument("--recalibrate", action="store_true")
    args = ap.parse_args()

    res = _load_results(args.run_dir)
    env = _make_env_from_results(res)
    dt_s = float(env.tau)
    theta_thr = float(res["env"].get("theta_threshold_deg", 60.0))
    model_path = args.run_dir / "models" / "ppo_balance.pth"
    full_ckpt = model_path.with_suffix(".pt")
    warmup = int(res.get("train_steps", 80_000))

    agent = _load_agent(env, model_path, full_ckpt, warmup, args.recalibrate)
    roll = rollout_balance(agent, env, args.max_steps, args.seed)
    env.close()

    env_label = (
        f"N={res['env']['muscle_N']}, w={res['env']['muscle_w']}, "
        f"θ_end=±{theta_thr:.0f}°"
    )
    pref = str(args.output_prefix)
    out_png = FIG / f"{pref}_balance_theta_theta_dot_vs_time.png"
    out_run = args.run_dir / "figures" / "balance_theta_theta_dot_vs_time.png"
    plot_timeseries(roll, dt_s, args.seed, theta_thr, out_png, env_label)
    out_run.parent.mkdir(parents=True, exist_ok=True)
    out_run.write_bytes(out_png.read_bytes())

    t = np.arange(len(roll["theta"])) * dt_s
    csv_path = FIG_DATA / f"{pref}_balance_theta_theta_dot_vs_time.csv"
    _save_csv(
        csv_path,
        args.seed,
        t,
        np.degrees(roll["theta"]),
        np.degrees(roll["theta_dot"]),
        roll,
    )

    print(f"Шагов: {roll['length']}, T={roll['length']*dt_s:.2f} с")
    th = np.degrees(roll["theta"])
    wd = np.degrees(roll["theta_dot"])
    print(f"theta:  min={th.min():.2f} deg, max={th.max():.2f} deg, mean={th.mean():.2f} deg")
    print(f"theta_dot: min={wd.min():.2f} deg/s, max={wd.max():.2f} deg/s")
    print("Сохранено:", out_png, out_run, csv_path)


if __name__ == "__main__":
    main()
