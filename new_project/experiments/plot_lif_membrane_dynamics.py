"""
Осциллограммы мембранного потенциала LIF при разных I и наборах параметров.

Запуск из new_project/:
  python experiments/plot_lif_membrane_dynamics.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurons import LIFNeuron  # noqa: E402

FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(parents=True, exist_ok=True)

DT_ENV_MS = 20.0  # шаг среды, как в MusclePoleEnv
N_ENV_STEPS = 25  # 0.5 с симуляции
CURRENTS_PA = [0, 80, 140, 220, 320, 450]

# Наборы констант нейрона (название → kwargs для LIFNeuron)
PARAM_SETS = {
    "текущий (среда)": dict(tau_m=10.0, V_th=-56.0, g_L=4.0, tref=2.0, E_L=-75.0),
    "старый g_L=10": dict(tau_m=10.0, V_th=-55.0, g_L=10.0, tref=2.0, E_L=-75.0),
    "высокий вход g_L=3": dict(tau_m=10.0, V_th=-56.0, g_L=3.0, tref=2.0, E_L=-75.0),
    "медленная τ_m=20": dict(tau_m=20.0, V_th=-56.0, g_L=4.0, tref=2.0, E_L=-75.0),
    "быстрая τ_m=5": dict(tau_m=5.0, V_th=-56.0, g_L=4.0, tref=2.0, E_L=-75.0),
    "длинный рефр. t_ref=5": dict(tau_m=10.0, V_th=-56.0, g_L=4.0, tref=5.0, E_L=-75.0),
}


def simulate_V_trace(I_pA: float, neuron_kwargs: dict, dt_env_ms: float = DT_ENV_MS, n_steps: int = N_ENV_STEPS):
    """Запись V на субшагах без дублирования логики step (inline интегратор)."""
    tau_m = neuron_kwargs.get("tau_m", 10.0)
    V_th = neuron_kwargs.get("V_th", -56.0)
    V_reset = neuron_kwargs.get("V_reset", -75.0)
    g_L = neuron_kwargs.get("g_L", 4.0)
    E_L = neuron_kwargs.get("E_L", -75.0)
    tref = neuron_kwargs.get("tref", 2.0)
    dt_sub = float(max(neuron_kwargs.get("dt_sub_ms", 0.5), 0.05))

    V = float(neuron_kwargs.get("V_init", E_L))
    t_ref = 0.0
    t_ms, V_hist, spike_times = [], [], []
    t_global = 0.0

    for _ in range(n_steps):
        dt_rem = dt_env_ms
        while dt_rem > 1e-9:
            h = min(dt_sub, dt_rem)
            t_now = t_global + (dt_env_ms - dt_rem) + h
            if t_ref > 0:
                V = V_reset
                t_ref = max(0.0, t_ref - h)
            else:
                V += (-(V - E_L) + I_pA / g_L) * (h / tau_m)
                if V >= V_th:
                    spike_times.append(t_now)
                    V = V_reset
                    t_ref = tref
            t_ms.append(t_now)
            V_hist.append(V)
            dt_rem -= h
        t_global += dt_env_ms

    return np.array(t_ms), np.array(V_hist), spike_times, V_th, E_L


def plot_by_param_sets():
    """Строки — наборы параметров; на каждой панели — несколько токов I."""
    n_sets = len(PARAM_SETS)
    fig, axes = plt.subplots(n_sets, 1, figsize=(12, 2.6 * n_sets), sharex=True)
    if n_sets == 1:
        axes = [axes]

    colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(CURRENTS_PA)))

    for ax, (title, kw) in zip(axes, PARAM_SETS.items()):
        for I, c in zip(CURRENTS_PA, colors):
            t, V, spikes, vth, el = simulate_V_trace(I, kw)
            ax.plot(t / 1000.0, V, color=c, lw=1.0, label=f"I={I:.0f} пА")
            if spikes:
                ax.scatter(
                    np.array(spikes) / 1000.0,
                    [vth] * len(spikes),
                    color=c,
                    s=12,
                    marker="|",
                    zorder=5,
                )
        ax.axhline(vth, color="r", ls="--", lw=0.8, alpha=0.5)
        ax.axhline(el, color="gray", ls=":", lw=0.8, alpha=0.5)
        p = kw
        ax.set_title(
            f"{title}: τ_m={p['tau_m']} мс, V_th={p['V_th']} мВ, g_L={p['g_L']} нС, t_ref={p['tref']} мс",
            fontsize=10,
        )
        ax.set_ylabel("V, мВ")
        ax.legend(loc="upper right", fontsize=7, ncol=3)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-80, -50)

    axes[-1].set_xlabel("t, с")
    fig.suptitle(
        "Динамика мембранного потенциала LIF: зависимость от входного тока при разных константах",
        fontsize=12,
        y=1.002,
    )
    fig.tight_layout()
    p = FIG / "21_lif_V_dynamics_by_params.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_grid_current_vs_params():
    """Сетка: строки = ток I, столбцы = набор параметров."""
    names = list(PARAM_SETS.keys())
    nrows, ncols = len(CURRENTS_PA), len(names)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.2 * nrows), sharex=True)

    for j, (name, kw) in enumerate(PARAM_SETS.items()):
        vth = kw.get("V_th", -56.0)
        el = kw.get("E_L", -75.0)
        for i, I in enumerate(CURRENTS_PA):
            ax = axes[i, j]
            t, V, spikes, _, _ = simulate_V_trace(I, kw)
            ax.plot(t / 1000.0, V, "k", lw=0.9)
            for st in spikes:
                ax.axvline(st / 1000.0, color="C1", alpha=0.25, lw=0.6)
            ax.axhline(vth, color="r", ls="--", lw=0.6, alpha=0.6)
            ax.set_ylim(-80, -52)
            ax.grid(True, alpha=0.25)
            if i == 0:
                ax.set_title(name.split("(")[0].strip(), fontsize=8)
            if j == 0:
                ax.set_ylabel(f"I={I}\nмВ", fontsize=8)
            if i == nrows - 1:
                ax.set_xlabel("t, с", fontsize=8)

    fig.suptitle("V(t): строки — ток (пА), столбцы — набор констант", fontsize=11)
    fig.tight_layout()
    p = FIG / "21_lif_V_grid_I_vs_params.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_current_only_default():
    """Детальная осциллограмма для текущих параметров среды."""
    kw = PARAM_SETS["текущий (среда)"]
    fig, axes = plt.subplots(len(CURRENTS_PA), 1, figsize=(11, 2.0 * len(CURRENTS_PA)), sharex=True)
    for ax, I in zip(axes, CURRENTS_PA):
        t, V, spikes, vth, el = simulate_V_trace(I, kw, n_steps=30)
        ax.plot(t / 1000.0, V, "b", lw=1.2)
        ax.axhline(vth, color="r", ls="--", label=f"порог {vth} мВ")
        ax.axhline(el, color="k", ls=":", alpha=0.4, label=f"покой {el} мВ")
        n_sp = len(spikes)
        ax.set_ylabel(f"I={I} пА\nV, мВ")
        ax.set_title(f"спайков за 0.6 с: {n_sp}", fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("t, с")
    fig.suptitle("Текущий LIF среды: V(t) при постоянном токе", fontsize=12)
    fig.tight_layout()
    p = FIG / "21_lif_V_traces_default_params.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    paths = [
        plot_by_param_sets(),
        plot_grid_current_vs_params(),
        plot_current_only_default(),
    ]
    print("Сохранено:")
    for p in paths:
        print(" ", p)


if __name__ == "__main__":
    main()
