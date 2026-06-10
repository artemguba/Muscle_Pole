"""
Все переменные цепочки I → LIF → u → мышца → стержень во времени при разных токах.

Постоянный ток на левый LIF (действие 0), правая мышца в покое.

Запуск из new_project/:
  python experiments/plot_all_variables_by_current.py
  python experiments/plot_all_variables_by_current.py --currents 0 100 200 300 400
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

DEFAULT_CURRENTS = [0, 80, 140, 220, 320, 450]
N_STEPS = 40
MAX_PLOT_FORCE = 150.0
ACTION_LEFT = 0
MUSCLE_PARAMETER_SET = "set1"
OUTPUT_PREFIX = "23"
OUTPUT_SUFFIX = ""


def _env_reset(env, seed: int = 42):
    try:
        env.reset(seed=seed)
    except TypeError:
        env.reset()


def _png_name(stem: str) -> str:
    return f"{OUTPUT_PREFIX}_{stem}{OUTPUT_SUFFIX}.png"


def _csv_name(stem: str) -> str:
    return f"{OUTPUT_PREFIX}_{stem}{OUTPUT_SUFFIX}.csv"


def _make_env(I_pA: float) -> MusclePoleEnvWithData:
    return MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        include_muscle_internal=True,
        include_neuron_state=True,
        current_levels=(float(I_pA), 0.0),
        muscle_parameter_set=MUSCLE_PARAMETER_SET,
    )


def run_trace(I_pA: float, n_steps: int = N_STEPS, seed: int = 42) -> dict:
    env = _make_env(I_pA)
    _env_reset(env, seed)
    tau = env.tau
    keys = [
        "I_left", "I_right", "V_left", "V_right", "spikes_left", "spikes_right",
        "u_left", "u_right", "Cn_left", "Cn_right", "x_left", "x_right",
        "F_left", "F_right", "force_net", "theta_deg", "theta_dot_deg_s",
        "act_left", "act_right", "reward",
    ]
    data = {k: [] for k in keys}
    data["t"] = []
    stopped = False

    for k in range(n_steps):
        obs, r, term, trunc, _ = env.step(ACTION_LEFT)
        d = env.episode_data[-1]
        f = float(d["force"])
        if not math.isfinite(f) or abs(f) > MAX_PLOT_FORCE * 8:
            stopped = True
            break

        data["t"].append(k * tau)
        data["I_left"].append(float(d["I_left"]))
        data["I_right"].append(float(d["I_right"]))
        data["V_left"].append(float(d["V1"]))
        data["V_right"].append(float(d["V2"]))
        data["spikes_left"].append(int(env.lif1.n_spikes_last_step))
        data["spikes_right"].append(int(env.lif2.n_spikes_last_step))
        data["u_left"].append(float(d["u_left"]))
        data["u_right"].append(float(d["u_right"]))
        data["Cn_left"].append(float(np.real(d["Cn_left"])))
        data["Cn_right"].append(float(np.real(d["Cn_right"])))
        data["x_left"].append(float(np.real(d["x_left"])))
        data["x_right"].append(float(np.real(d["x_right"])))
        data["F_left"].append(float(np.real(d["F_left"])))
        data["F_right"].append(float(np.real(d["F_right"])))
        data["force_net"].append(f)
        data["theta_deg"].append(float(np.degrees(obs[0])))
        data["theta_dot_deg_s"].append(float(np.degrees(obs[1])))
        data["act_left"].append(float(d["left_activation"]))
        data["act_right"].append(float(d["right_activation"]))
        data["reward"].append(float(r))

        if term or trunc:
            stopped = True
            break

    env.close()
    out = {"I_pA": I_pA, "stopped_early": stopped, "muscle_parameter_set": MUSCLE_PARAMETER_SET}
    for k, v in data.items():
        out[k] = np.asarray(v, dtype=float)
    return out


def _save_trace_csv(stem: str, traces: list[dict]) -> Path:
    p = FIG_DATA / _csv_name(stem)
    fieldnames = [
        "muscle_parameter_set",
        "current_pA",
        "t_s",
        "I_left",
        "I_right",
        "V_left",
        "V_right",
        "spikes_left",
        "spikes_right",
        "u_left",
        "u_right",
        "Cn_left",
        "Cn_right",
        "x_left",
        "x_right",
        "F_left",
        "F_right",
        "force_net",
        "theta_deg",
        "theta_dot_deg_s",
        "act_left",
        "act_right",
        "reward",
        "stopped_early",
    ]
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for tr in traces:
            n = len(tr["t"])
            for i in range(n):
                w.writerow(
                    {
                        "muscle_parameter_set": str(tr["muscle_parameter_set"]),
                        "current_pA": float(tr["I_pA"]),
                        "t_s": float(tr["t"][i]),
                        "I_left": float(tr["I_left"][i]),
                        "I_right": float(tr["I_right"][i]),
                        "V_left": float(tr["V_left"][i]),
                        "V_right": float(tr["V_right"][i]),
                        "spikes_left": float(tr["spikes_left"][i]),
                        "spikes_right": float(tr["spikes_right"][i]),
                        "u_left": float(tr["u_left"][i]),
                        "u_right": float(tr["u_right"][i]),
                        "Cn_left": float(tr["Cn_left"][i]),
                        "Cn_right": float(tr["Cn_right"][i]),
                        "x_left": float(tr["x_left"][i]),
                        "x_right": float(tr["x_right"][i]),
                        "F_left": float(tr["F_left"][i]),
                        "F_right": float(tr["F_right"][i]),
                        "force_net": float(tr["force_net"][i]),
                        "theta_deg": float(tr["theta_deg"][i]),
                        "theta_dot_deg_s": float(tr["theta_dot_deg_s"][i]),
                        "act_left": float(tr["act_left"][i]),
                        "act_right": float(tr["act_right"][i]),
                        "reward": float(tr["reward"][i]),
                        "stopped_early": int(tr["stopped_early"]),
                    }
                )
    return p


# (key, ylabel, color or None for auto, step_plot)
VAR_SPECS = [
    ("I_left", "I_L, пА", "C0", False),
    ("I_right", "I_R, пА", "C0", False),
    ("V_left", "V_L, мВ", "k", False),
    ("V_right", "V_R, мВ", "gray", False),
    ("spikes_left", "спайки L / шаг", "C1", True),
    ("spikes_right", "спайки R / шаг", "C2", True),
    ("u_left", f"u_L, В (имп. {U_PULSE_AMPLITUDE_V}×{U_PULSE_DURATION_MS}мс)", "r", False),
    ("u_right", "u_R, В", "b", False),
    ("Cn_left", "Cn_L", "r", False),
    ("Cn_right", "Cn_R", "b", False),
    ("x_left", "x_L", "g", False),
    ("x_right", "x_R", "teal", False),
    ("F_left", "F_L, Н", "r", False),
    ("F_right", "F_R, Н", "b", False),
    ("force_net", "F_net, Н", "k", False),
    ("theta_deg", "θ, °", "purple", False),
    ("theta_dot_deg_s", "θ̇, °/с", "brown", False),
    ("act_left", "активация L", "r", False),
    ("act_right", "активация R", "b", False),
    ("reward", "награда / шаг", "olive", False),
]


def _ylim_force(ax, y: np.ndarray):
    if len(y) == 0:
        return
    m = min(MAX_PLOT_FORCE, np.percentile(np.abs(y), 99) * 1.15 + 1e-9)
    ax.set_ylim(-m, m)
    ax.axhline(0, color="gray", lw=0.4, alpha=0.5)


def plot_matrix_all_vars(traces: list[dict]) -> Path:
    """Строки = переменные, столбцы = ток I."""
    nrows = len(VAR_SPECS)
    ncols = len(traces)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 1.35 * nrows), sharex=True)
    if ncols == 1:
        axes = axes.reshape(-1, 1)

    for j, tr in enumerate(traces):
        t = tr["t"]
        for i, (key, ylab, col, step) in enumerate(VAR_SPECS):
            ax = axes[i, j]
            y = tr[key]
            if step:
                ax.step(t, y, where="post", color=col, lw=0.9)
            else:
                ax.plot(t, y, color=col, lw=0.9)
            if key in ("V_left", "V_right"):
                ax.axhline(-56, color="r", ls="--", lw=0.5, alpha=0.35)
            if key.startswith("F") or key == "force_net":
                _ylim_force(ax, y)
            if key == "u_left":
                ax.set_ylim(-0.5, U_PULSE_AMPLITUDE_V * 1.1)
            ax.grid(True, alpha=0.22)
            if i == 0:
                ax.set_title(f"I = {tr['I_pA']:.0f} пА", fontsize=8)
            if j == 0:
                ax.set_ylabel(ylab, fontsize=7)
            if i == nrows - 1:
                ax.set_xlabel("t, с", fontsize=7)

    fig.suptitle(
        "Все переменные vs время (постоянный ток на левый LIF)\n"
        f"u = {U_PULSE_AMPLITUDE_V} V × {U_PULSE_DURATION_MS} ms после спайка; шаг среды 20 ms",
        fontsize=10,
    )
    fig.tight_layout()
    p = FIG / _png_name("all_variables_matrix_by_current")
    fig.savefig(p, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_stacked_per_current(traces: list[dict]) -> Path:
    """Для каждого тока — один столбец со всеми переменными."""
    n = len(traces)
    nvar = len(VAR_SPECS)
    fig, axes = plt.subplots(n, nvar, figsize=(0.55 * nvar, 1.1 * n), sharex=True)
    if n == 1:
        axes = axes.reshape(1, -1)

    for i, tr in enumerate(traces):
        t = tr["t"]
        label = f"I = {tr['I_pA']:.0f} пА"
        if tr["stopped_early"]:
            label += " *"
        for j, (key, ylab, col, step) in enumerate(VAR_SPECS):
            ax = axes[i, j]
            y = tr[key]
            if step:
                ax.step(t, y, where="post", color=col, lw=0.8)
            else:
                ax.plot(t, y, color=col, lw=0.8)
            if key.startswith("F") or key == "force_net":
                _ylim_force(ax, y)
            ax.grid(True, alpha=0.2)
            if i == 0:
                ax.set_title(ylab.split(",")[0], fontsize=6, rotation=45, ha="left")
            if j == 0:
                ax.set_ylabel(label, fontsize=7)
            if i == n - 1:
                ax.set_xlabel("t", fontsize=6)

    fig.suptitle("Все переменные: строка = ток", fontsize=10)
    fig.tight_layout()
    p = FIG / _png_name("all_variables_stacked_by_current")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_per_current_full_page(traces: list[dict]) -> list[Path]:
    """Отдельный лист на каждый ток — крупные осциллограммы."""
    paths = []
    for tr in traces:
        t = tr["t"]
        I = tr["I_pA"]
        fig, axes = plt.subplots(len(VAR_SPECS), 1, figsize=(11, 0.45 * len(VAR_SPECS)), sharex=True)
        for ax, (key, ylab, col, step) in zip(axes, VAR_SPECS):
            y = tr[key]
            if step:
                ax.step(t, y, where="post", color=col, lw=1.0)
            else:
                ax.plot(t, y, color=col, lw=1.0)
            ax.set_ylabel(ylab, fontsize=8)
            ax.grid(True, alpha=0.3)
            if key in ("V_left",):
                ax.axhline(-56, color="r", ls="--", alpha=0.4, label="V_th")
            if key.startswith("F") or key == "force_net":
                _ylim_force(ax, y)
        axes[-1].set_xlabel("t, с")
        fig.suptitle(f"Все переменные при I = {I:.0f} пА (левый LIF)", fontsize=11)
        fig.tight_layout()
        p = FIG / _png_name(f"timeseries_I{int(I):03d}pA")
        fig.savefig(p, dpi=140, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)
    return paths


def plot_overlay_key(traces: list[dict]) -> Path:
    """Наложение ключевых величин для сравнения токов."""
    fig, axes = plt.subplots(5, 1, figsize=(12, 11), sharex=True)
    colors = plt.cm.plasma(np.linspace(0.05, 0.95, len(traces)))
    panels = [
        ("V_left", "V_L, мВ"),
        ("u_left", f"u_L, В"),
        ("F_left", "F_L, Н"),
        ("force_net", "F_net, Н"),
        ("theta_deg", "θ, °"),
    ]
    for tr, c in zip(traces, colors):
        lbl = f"{tr['I_pA']:.0f} пА"
        for ax, (key, ylab) in zip(axes, panels):
            ax.plot(tr["t"], tr[key], color=c, lw=1.1, label=lbl)
    axes[0].axhline(-56, color="k", ls="--", alpha=0.3)
    for ax, (_, ylab) in zip(axes, panels):
        ax.set_ylabel(ylab)
        ax.legend(fontsize=7, ncol=3, loc="upper right")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("t, с")
    fig.suptitle("Сравнение ключевых переменных при разных токах", fontsize=11)
    fig.tight_layout()
    p = FIG / _png_name("key_variables_overlay_by_current")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_chain_blocks(traces: list[dict]) -> Path:
    """По токам: 4 блока (нейрон | u | мышца | маятник)."""
    n = len(traces)
    fig, axes = plt.subplots(n, 4, figsize=(14, 2.5 * n), sharex=True)
    if n == 1:
        axes = axes.reshape(1, -1)

    for i, tr in enumerate(traces):
        t, I = tr["t"], tr["I_pA"]
        # LIF
        ax = axes[i, 0]
        ax.plot(t, tr["V_left"], "k", lw=1, label="V_L")
        ax.step(t, tr["spikes_left"], where="post", color="C1", alpha=0.5, label="сп./шаг")
        ax.axhline(-56, color="r", ls="--", alpha=0.35)
        ax.set_ylabel(f"I={I:.0f}\nLIF")
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.3)
        # u
        ax = axes[i, 1]
        ax.plot(t, tr["u_left"], "r", lw=1.2)
        ax.set_ylabel("u_L, В")
        ax.set_ylim(-0.2, U_PULSE_AMPLITUDE_V * 1.05)
        ax.grid(True, alpha=0.3)
        # muscle
        ax = axes[i, 2]
        ax.plot(t, tr["Cn_left"], "r", lw=1, label="Cn")
        ax.plot(t, tr["x_left"], "g", lw=1, label="x")
        ax2 = ax.twinx()
        ax2.plot(t, tr["F_left"], "b", lw=1, alpha=0.8, label="F")
        ax.set_ylabel("Cn / x")
        ax2.set_ylabel("F, Н", color="b")
        ax.legend(fontsize=6, loc="upper left")
        ax.grid(True, alpha=0.3)
        # pole
        ax = axes[i, 3]
        ax.plot(t, tr["theta_deg"], "purple", lw=1.2, label="θ")
        ax.plot(t, tr["force_net"], "k", lw=1, alpha=0.7, label="F_net")
        ax.set_ylabel("θ / F_net")
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.3)

    for j in range(4):
        axes[-1, j].set_xlabel("t, с")
    titles = ["LIF (V, спайки)", "u(t)", "Мышца (Cn, x, F)", "Стержень (θ, F_net)"]
    for j, ti in enumerate(titles):
        axes[0, j].set_title(ti, fontsize=10)
    fig.suptitle("Цепочка сигналов при разном входном токе", fontsize=12)
    fig.tight_layout()
    p = FIG / _png_name("chain_blocks_by_current")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    global MUSCLE_PARAMETER_SET, OUTPUT_PREFIX, OUTPUT_SUFFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--currents", type=float, nargs="*", default=None)
    ap.add_argument("--steps", type=int, default=N_STEPS)
    ap.add_argument("--no-pages", action="store_true", help="не сохранять отдельные PNG на каждый ток")
    ap.add_argument("--muscle-parameter-set", type=str, default="set1", choices=("set1", "set2", "set3"))
    ap.add_argument("--output-prefix", type=str, default="23", help="префикс имени файла (например 38)")
    ap.add_argument("--output-suffix", type=str, default="", help="суффикс имени файла (например _set1)")
    args = ap.parse_args()

    MUSCLE_PARAMETER_SET = str(args.muscle_parameter_set)
    OUTPUT_PREFIX = str(args.output_prefix)
    OUTPUT_SUFFIX = str(args.output_suffix)
    currents = args.currents if args.currents else DEFAULT_CURRENTS
    print(
        f"set={MUSCLE_PARAMETER_SET}, токи: {currents}, шагов: {args.steps}, "
        f"prefix={OUTPUT_PREFIX}, suffix='{OUTPUT_SUFFIX}'"
    )
    traces = [run_trace(I, n_steps=args.steps) for I in currents]

    paths = [
        plot_matrix_all_vars(traces),
        plot_stacked_per_current(traces),
        plot_overlay_key(traces),
        plot_chain_blocks(traces),
    ]
    if not args.no_pages:
        paths.extend(plot_per_current_full_page(traces))
    _save_trace_csv("all_variables_matrix_by_current", traces)
    _save_trace_csv("all_variables_stacked_by_current", traces)
    _save_trace_csv("key_variables_overlay_by_current", traces)
    _save_trace_csv("chain_blocks_by_current", traces)
    for tr in traces:
        _save_trace_csv(f"timeseries_I{int(tr['I_pA']):03d}pA", [tr])

    print("Сохранено:")
    for p in paths:
        print(" ", p)


if __name__ == "__main__":
    main()
