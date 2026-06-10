"""
Осциллограммы мышц при постоянном токе I на левый LIF (правая мышца в покое).

Запуск из new_project/:
  python experiments/plot_muscle_oscillograms.py
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from environment import MusclePoleEnvWithData  # noqa: E402

FIG = Path(__file__).resolve().parent / "figures"
FIG_DATA = Path(__file__).resolve().parent / "figure_data"
FIG.mkdir(parents=True, exist_ok=True)
FIG_DATA.mkdir(parents=True, exist_ok=True)

CURRENTS_PA = [0, 80, 140, 220, 320, 450]
N_STEPS = 35  # 0.7 с
MAX_PLOT_FORCE = 120.0
ACTION_LEFT = 0
ACTION_REST = 2


def _env_reset(env, seed: int = 42):
    try:
        env.reset(seed=seed)
    except TypeError:
        env.reset()
        env.np_random = np.random.default_rng(seed)


def _make_env(I_pA: float) -> MusclePoleEnvWithData:
    return MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        include_muscle_internal=True,
        include_neuron_state=False,
        current_levels=(float(I_pA), 0.0),
    )


def run_trace(I_pA: float, n_steps: int = N_STEPS, seed: int = 42) -> dict:
    """Постоянный ток влево; запись переменных мышцы и LIF."""
    env = _make_env(I_pA)
    _env_reset(env, seed)
    tau = env.tau
    t, u_l, u_r = [], [], []
    Cn_l, Cn_r, x_l, x_r, F_l, F_r = [], [], [], [], [], []
    F_net, sp_l, sp_r, V_l = [], [], [], []
    stopped = False

    for k in range(n_steps):
        env.step(ACTION_LEFT)
        d = env.episode_data[-1]
        f = float(d["force"])
        if not math.isfinite(f) or abs(f) > MAX_PLOT_FORCE * 5:
            stopped = True
            break
        t.append(k * tau)
        u_l.append(d["u_left"])
        u_r.append(d["u_right"])
        Cn_l.append(float(np.real(d["Cn_left"])))
        Cn_r.append(float(np.real(d["Cn_right"])))
        x_l.append(float(np.real(d["x_left"])))
        x_r.append(float(np.real(d["x_right"])))
        F_l.append(float(np.real(d["F_left"])))
        F_r.append(float(np.real(d["F_right"])))
        F_net.append(f)
        sp_l.append(env.lif1.n_spikes_last_step)
        sp_r.append(env.lif2.n_spikes_last_step)
        V_l.append(float(d["neuron1_state"][0]))
    env.close()

    return {
        "I_pA": I_pA,
        "t": np.array(t),
        "u_left": np.array(u_l),
        "u_right": np.array(u_r),
        "Cn_left": np.array(Cn_l),
        "Cn_right": np.array(Cn_r),
        "x_left": np.array(x_l),
        "x_right": np.array(x_r),
        "F_left": np.array(F_l),
        "F_right": np.array(F_r),
        "force_net": np.array(F_net),
        "spikes_left": np.array(sp_l),
        "spikes_right": np.array(sp_r),
        "V_left": np.array(V_l),
        "stopped_early": stopped,
    }


def _save_long_traces_csv(stem: str, traces: list[dict]) -> Path:
    p = FIG_DATA / f"{stem}.csv"
    fieldnames = [
        "current_pA",
        "t_s",
        "u_left",
        "u_right",
        "Cn_left",
        "Cn_right",
        "x_left",
        "x_right",
        "F_left",
        "F_right",
        "force_net",
        "spikes_left",
        "spikes_right",
        "V_left",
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
                        "current_pA": float(tr["I_pA"]),
                        "t_s": float(tr["t"][i]),
                        "u_left": float(tr["u_left"][i]),
                        "u_right": float(tr["u_right"][i]),
                        "Cn_left": float(tr["Cn_left"][i]),
                        "Cn_right": float(tr["Cn_right"][i]),
                        "x_left": float(tr["x_left"][i]),
                        "x_right": float(tr["x_right"][i]),
                        "F_left": float(tr["F_left"][i]),
                        "F_right": float(tr["F_right"][i]),
                        "force_net": float(tr["force_net"][i]),
                        "spikes_left": float(tr["spikes_left"][i]),
                        "spikes_right": float(tr["spikes_right"][i]),
                        "V_left": float(tr["V_left"][i]),
                        "stopped_early": int(tr["stopped_early"]),
                    }
                )
    return p


def plot_stacked_by_current(traces: list[dict] | None = None):
    """Отдельная колонка осциллограмм на каждый ток I."""
    traces = traces if traces is not None else [run_trace(I) for I in CURRENTS_PA]
    n = len(traces)
    fig, axes = plt.subplots(n, 4, figsize=(14, 2.4 * n), sharex=True)

    for i, tr in enumerate(traces):
        t = tr["t"]
        I = tr["I_pA"]
        label = f"I={I:.0f} пА" + (" (обр.)" if tr["stopped_early"] else "")

        ax = axes[i, 0]
        ax.plot(t, tr["u_left"], "r", lw=1.2, label="u_L (5V)")
        ax.plot(t, tr["u_right"], "b", lw=1, alpha=0.7, label="u_R")
        ax.set_ylabel(f"{label}\nu")
        ax.legend(fontsize=6, loc="upper right")
        ax.grid(True, alpha=0.3)

        ax = axes[i, 1]
        ax.plot(t, tr["Cn_left"], "r", lw=1.2, label="Cn_L")
        ax.plot(t, tr["x_left"], "g", lw=1, label="x_L")
        ax.set_ylabel("Cn / x")
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.3)

        ax = axes[i, 2]
        ax.plot(t, tr["F_left"], "r", lw=1.2, label="F_L")
        ax.plot(t, tr["F_right"], "b", lw=1, label="F_R")
        ax.axhline(0, color="k", lw=0.5, alpha=0.3)
        ax.set_ylabel("F, Н")
        ax.legend(fontsize=6)
        y = np.concatenate([tr["F_left"], tr["F_right"], tr["force_net"]])
        if len(y):
            m = min(MAX_PLOT_FORCE, np.percentile(np.abs(y), 99) * 1.2 + 1e-6)
            ax.set_ylim(-m, m)
        ax.grid(True, alpha=0.3)

        ax = axes[i, 3]
        ax.plot(t, tr["force_net"], "k", lw=1.3, label="F_net")
        ax.step(t, tr["spikes_left"], where="post", color="C1", alpha=0.6, label="спайки/шаг L")
        ax.set_ylabel("F_net / сп.")
        ax.legend(fontsize=6)
        if len(tr["force_net"]):
            m = min(MAX_PLOT_FORCE, np.percentile(np.abs(tr["force_net"]), 99) * 1.2 + 1e-6)
            ax.set_ylim(-m, max(m, 1.0))
        ax.grid(True, alpha=0.3)

    for j in range(4):
        axes[-1, j].set_xlabel("t, с")
    axes[0, 0].set_title("u: 5 V × 3 ms после спайка", fontsize=10)
    axes[0, 1].set_title("Медиатор Cn и активация x (левая)", fontsize=10)
    axes[0, 2].set_title("Силы мышц", fontsize=10)
    axes[0, 3].set_title("Суммарная сила и спайки LIF", fontsize=10)

    fig.suptitle(
        "Осциллограммы мышц при постоянном токе на левый LIF (правая мышца: покой)",
        fontsize=12,
    )
    fig.tight_layout()
    p = FIG / "22_muscle_oscillograms_by_current.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_overlay_forces(traces: list[dict] | None = None):
    """Наложение F_net и u_left для всех токов."""
    traces = traces if traces is not None else [run_trace(I) for I in CURRENTS_PA]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    colors = plt.cm.viridis(np.linspace(0.1, 0.95, len(traces)))

    for tr, c in zip(traces, colors):
        lbl = f"I={tr['I_pA']:.0f} пА"
        axes[0].plot(tr["t"], tr["u_left"], color=c, lw=1.2, label=lbl)
        axes[1].plot(tr["t"], tr["force_net"], color=c, lw=1.2, label=lbl)

    axes[0].set_ylabel("u_left")
    axes[0].set_title("u_left: прямоугольник 5 V × 3 ms после спайка")
    axes[0].legend(fontsize=8, ncol=3)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_ylabel("F_net, Н")
    axes[1].set_xlabel("t, с")
    axes[1].set_title("Суммарная сила F_right − F_left")
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].legend(fontsize=8, ncol=3)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(-MAX_PLOT_FORCE, MAX_PLOT_FORCE)

    fig.tight_layout()
    p = FIG / "22_muscle_u_force_overlay.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_grid_muscle_vars(traces: list[dict] | None = None):
    """Сетка: строки = переменные, столбцы = ток I."""
    traces = traces if traces is not None else [run_trace(I) for I in CURRENTS_PA]
    vars_ = [
        ("u_left", "u_L", "r"),
        ("Cn_left", "Cn_L", "r"),
        ("x_left", "x_L", "g"),
        ("F_left", "F_L", "r"),
        ("force_net", "F_net", "k"),
    ]
    nrows, ncols = len(vars_), len(traces)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.8 * ncols, 2.0 * nrows), sharex=True)

    for j, tr in enumerate(traces):
        t = tr["t"]
        for i, (key, title, col) in enumerate(vars_):
            ax = axes[i, j]
            y = tr[key]
            ax.plot(t, y, col, lw=1.0)
            if key.startswith("F"):
                ax.axhline(0, color="gray", lw=0.4)
                m = min(MAX_PLOT_FORCE, np.percentile(np.abs(y), 99) * 1.15 + 1e-9) if len(y) else 1
                ax.set_ylim(-m, m)
            ax.grid(True, alpha=0.25)
            if i == 0:
                ax.set_title(f"I={tr['I_pA']:.0f} пА", fontsize=9)
            if j == 0:
                ax.set_ylabel(title, fontsize=9)
            if i == nrows - 1:
                ax.set_xlabel("t, с", fontsize=8)

    fig.suptitle("Мышца (левая стимуляция): переменные vs время", fontsize=11)
    fig.tight_layout()
    p = FIG / "22_muscle_grid_vars_vs_current.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_lif_and_muscle_combined(traces: list[dict] | None = None):
    """V_L, u_L, F_L, F_net для каждого тока (4 панели в столбец)."""
    traces = traces if traces is not None else [run_trace(I) for I in CURRENTS_PA]
    n = len(traces)
    fig, axes = plt.subplots(n, 4, figsize=(14, 2.2 * n), sharex=True)
    for i, tr in enumerate(traces):
        t, I = tr["t"], tr["I_pA"]
        axes[i, 0].plot(t, tr["V_left"], "k", lw=1)
        axes[i, 0].axhline(-56, color="r", ls="--", alpha=0.4)
        axes[i, 0].set_ylabel(f"I={I:.0f}\nV, мВ")
        axes[i, 1].plot(t, tr["u_left"], "C0", lw=1.2)
        axes[i, 1].set_ylabel("u_L")
        axes[i, 2].plot(t, tr["F_left"], "r", lw=1.2)
        axes[i, 2].set_ylabel("F_L, Н")
        axes[i, 3].plot(t, tr["force_net"], "k", lw=1.2)
        axes[i, 3].set_ylabel("F_net")
        for ax in axes[i]:
            ax.grid(True, alpha=0.3)
    for j in range(4):
        axes[-1, j].set_xlabel("t, с")
        axes[0, j].set_title(["V_LIF", "u→мышца", "F_left", "F_net"][j], fontsize=10)
    fig.suptitle("Цепочка LIF → мышца при разном входном токе", fontsize=12)
    fig.tight_layout()
    p = FIG / "22_lif_muscle_chain_by_current.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    traces = [run_trace(I) for I in CURRENTS_PA]
    paths = [
        plot_stacked_by_current(traces),
        plot_overlay_forces(traces),
        plot_grid_muscle_vars(traces),
        plot_lif_and_muscle_combined(traces),
    ]
    _save_long_traces_csv("22_muscle_oscillograms_by_current", traces)
    _save_long_traces_csv("22_muscle_u_force_overlay", traces)
    _save_long_traces_csv("22_muscle_grid_vars_vs_current", traces)
    _save_long_traces_csv("22_lif_muscle_chain_by_current", traces)
    print("Сохранено:")
    for p in paths:
        print(" ", p)


if __name__ == "__main__":
    main()
