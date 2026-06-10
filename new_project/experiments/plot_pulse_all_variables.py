"""
Визуализация всех переменных при коротком прямоугольном импульсе тока.

Пример запуска из new_project/:
  python experiments/plot_pulse_all_variables.py
  python experiments/plot_pulse_all_variables.py --current-pa 100 --pulse-steps 5 --steps 80
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from environment import MusclePoleEnvWithData, U_PULSE_AMPLITUDE_V, U_PULSE_DURATION_MS  # noqa: E402

FIG = Path(__file__).resolve().parent / "figures"
FIG_DATA = Path(__file__).resolve().parent / "figure_data"
FIG.mkdir(parents=True, exist_ok=True)
FIG_DATA.mkdir(parents=True, exist_ok=True)

ACTION_LEFT = 0
MAX_FORCE = 1200.0

VAR_SPECS = [
    ("I_left", "I_L, пА", "C0", False),
    ("spikes_left", "спайки L/шаг", "C1", True),
    ("F_left", "F_L, Н", "r", False),
    ("theta_deg", "θ, °", "purple", False),
    ("theta_dot_deg_s", "θ̇, °/с", "brown", False),
]


def _env_reset(env, seed: int = 42):
    try:
        env.reset(seed=seed)
    except TypeError:
        env.reset()


def run_pulse_trace(current_pa: float, pulse_steps: int, steps: int, seed: int) -> dict:
    env = MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        include_muscle_internal=True,
        include_neuron_state=True,
        current_levels=(float(current_pa), 0.0),
    )
    _env_reset(env, seed=seed)
    tau = float(env.tau)
    action_rest = int(env.action_space.n - 1)

    keys = [k for k, _, _, _ in VAR_SPECS]
    data = {k: [] for k in keys}
    data["t"] = []
    stopped_early = False

    for step in range(int(steps)):
        action = ACTION_LEFT if step < int(pulse_steps) else action_rest
        obs, reward, term, trunc, _ = env.step(action)
        d = env.episode_data[-1]
        f = float(d["force"])
        if not math.isfinite(f) or abs(f) > MAX_FORCE:
            stopped_early = True
            break

        data["t"].append(step * tau)
        values = {
            "action": float(action),
            "I_left": float(d["I_left"]),
            "I_right": float(d["I_right"]),
            "V_left": float(d["V1"]),
            "V_right": float(d["V2"]),
            "spikes_left": float(env.lif1.n_spikes_last_step),
            "spikes_right": float(env.lif2.n_spikes_last_step),
            "u_left": float(d["u_left"]),
            "u_right": float(d["u_right"]),
            "Cn_left": float(np.real(d["Cn_left"])),
            "Cn_right": float(np.real(d["Cn_right"])),
            "x_left": float(np.real(d["x_left"])),
            "x_right": float(np.real(d["x_right"])),
            "F_left": float(np.real(d["F_left"])),
            "F_right": float(np.real(d["F_right"])),
            "force_net": f,
            "theta_deg": float(np.degrees(obs[0])),
            "theta_dot_deg_s": float(np.degrees(obs[1])),
            "act_left": float(d["left_activation"]),
            "act_right": float(d["right_activation"]),
            "reward": float(reward),
        }
        for key in data:
            if key == "t":
                continue
            data[key].append(values[key])

        if term or trunc:
            stopped_early = True
            break

    env.close()
    out = {
        "current_pa": float(current_pa),
        "pulse_steps": int(pulse_steps),
        "tau": tau,
        "stopped_early": bool(stopped_early),
    }
    for k, v in data.items():
        out[k] = np.asarray(v, dtype=float)
    return out


def _plot(trace: dict, out_path: Path):
    nvars = len(VAR_SPECS)
    ncols = 4
    nrows = int(np.ceil(nvars / ncols))
    fig_side = 24
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_side, fig_side), sharex=True)
    axes = np.asarray(axes).reshape(nrows, ncols)
    t = trace["t"]
    pulse_t = trace["pulse_steps"] * trace["tau"]

    for i, (key, ylab, color, step_plot) in enumerate(VAR_SPECS):
        r = i // ncols
        c = i % ncols
        ax = axes[r, c]
        y = trace[key]
        if step_plot:
            ax.step(t, y, where="post", color=color, lw=1.0)
        else:
            ax.plot(t, y, color=color, lw=1.0)
        if key in ("V_left", "V_right"):
            ax.axhline(-56.0, color="r", ls="--", lw=0.5, alpha=0.35)
        if key in ("F_left", "F_right", "force_net") and len(y) > 0:
            m = np.percentile(np.abs(y), 99) * 1.15 + 1e-9
            m = min(150.0, float(m))
            ax.set_ylim(-m, m)
            ax.axhline(0, color="gray", lw=0.4, alpha=0.4)
        if key == "u_left":
            ax.set_ylim(-0.5, U_PULSE_AMPLITUDE_V * 1.1)
        ax.axvline(pulse_t, color="gray", ls="--", lw=0.7, alpha=0.6)
        ax.set_ylabel(ylab, fontsize=10)
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("t, с", fontsize=10)
        ax.tick_params(labelsize=9)

    for j in range(nvars, nrows * ncols):
        r = j // ncols
        c = j % ncols
        axes[r, c].axis("off")

    fig.suptitle(
        f"Все переменные: короткий прямоугольный импульс тока I={trace['current_pa']:.0f} пА "
        f"(длительность {trace['pulse_steps']} шагов, затем покой)",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_csv(trace: dict, out_path: Path):
    fields = ["t_s"] + [k for k, _, _, _ in VAR_SPECS]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i in range(len(trace["t"])):
            row = {"t_s": float(trace["t"][i])}
            for key, _, _, _ in VAR_SPECS:
                row[key] = float(trace[key][i])
            w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--current-pa", type=float, default=100.0)
    ap.add_argument("--pulse-steps", type=int, default=5, help="длина импульса в шагах среды")
    ap.add_argument("--steps", type=int, default=60, help="общая длительность записи")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prefix", type=str, default="40")
    args = ap.parse_args()

    trace = run_pulse_trace(
        current_pa=float(args.current_pa),
        pulse_steps=int(args.pulse_steps),
        steps=int(args.steps),
        seed=int(args.seed),
    )
    stem = f"{args.prefix}_pulse_i{int(args.current_pa):03d}_all_variables"
    p_png = FIG / f"{stem}.png"
    p_csv = FIG_DATA / f"{stem}.csv"
    _plot(trace, p_png)
    _save_csv(trace, p_csv)
    print("Saved:", p_png)
    print("Saved:", p_csv)


if __name__ == "__main__":
    main()
