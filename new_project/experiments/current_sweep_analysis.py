"""
Полный эксперимент: зависимости всех наблюдаемых параметров от входного тока I (пА).

Запуск из new_project/:
  python experiments/current_sweep_analysis.py
  python experiments/current_sweep_analysis.py --fine   # плотная сетка 0..500 пА
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from environment import MusclePoleEnvWithData, advance_lif_muscle_channel, U_PULSE_AMPLITUDE_V, U_PULSE_DURATION_MS  # noqa: E402
from models import SimpleAdaptedMuscle  # noqa: E402
from neurons import LIFNeuron  # noqa: E402

EXP = Path(__file__).resolve().parent
FIG = EXP / "figures"
RUNS = EXP / "runs"
FIG.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)

# Сетка токов (пА): базовая и плотная
COARSE_CURRENTS = [0, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 260, 300, 350, 400, 450, 500]
FINE_CURRENTS = list(range(0, 501, 25))

STIM_STEPS = 12  # длина импульса тока (рабочий режим без раздувания F)
REST_STEPS = 28
BURST_CYCLES = 3
MAX_ABS_FORCE = 150.0  # порог численной нестабильности мышцы
CALIB_STOP_FORCE = 50.0  # окончание рабочего окна калибровки (до раздувания F)


def _env_reset(env, seed: int):
    try:
        env.reset(seed=seed)
    except TypeError:
        env.reset()
        env.np_random = np.random.default_rng(seed)


def run_lif_isolated(currents: list[float], seed: int = 0) -> list[dict]:
    """LIF без среды: dt=20 мс (как шаг среды), субшаги 0.5 мс внутри LIFNeuron.step."""
    dt_ms = 20.0
    n_steps = 80
    warmup = 20
    rows = []
    for I in currents:
        n = LIFNeuron()
        V_hist, spikes_per_step, total_spikes = [], [], 0
        for _ in range(n_steps):
            n.step(dt=dt_ms, I=I)
            V_hist.append(float(n.V))
            ns = int(n.n_spikes_last_step)
            spikes_per_step.append(ns)
            total_spikes += ns
        rec_v = V_hist[warmup:]
        rec_sp = spikes_per_step[warmup:]
        n_rec = len(rec_sp)
        duration_s = n_rec * dt_ms / 1000.0
        rows.append(
            {
                "I_pA": I,
                "V_mean_mV": float(np.mean(rec_v)),
                "V_max_mV": float(np.max(rec_v)),
                "V_min_mV": float(np.min(rec_v)),
                "spikes_per_step_mean": float(np.mean(rec_sp)),
                "spikes_per_step_max": int(max(rec_sp)) if rec_sp else 0,
                "spike_rate_hz": float(total_spikes / duration_s) if duration_s > 0 else 0.0,
                "spike_count": int(sum(rec_sp)),
                "spike_fraction": float(np.mean([1 if s > 0 else 0 for s in rec_sp])),
            }
        )
    return rows


def _burst_chain_step(I_on: float, syn_tau: float = 0.0, u_gain: float = 0.0, seed: int = 0) -> dict:
    """Один цикл: STIM_STEPS с током I_on, REST_STEPS с I=0; u = прямоугольный импульс 5 V × 3 мс после спайка."""
    dt_ms = 20.0
    n = LIFNeuron()
    m = SimpleAdaptedMuscle(parameter_set="set1", N=100)
    pulse_ms = 0.0
    t_ms = 0.0
    on = {"u": [], "F": [], "Cn": [], "x": [], "sp": [], "V": []}
    diverged = False
    for phase, I, n_steps in (("on", I_on, STIM_STEPS), ("off", 0.0, REST_STEPS)):
        bucket = on if phase == "on" else None
        for _ in range(n_steps):
            pulse_ms, u, n_sp = advance_lif_muscle_channel(
                n, m, I, pulse_ms, t_ms, dt_ms, U_PULSE_AMPLITUDE_V, U_PULSE_DURATION_MS
            )
            t_ms += dt_ms
            F = float(m.F)
            if not math.isfinite(F) or abs(F) > MAX_ABS_FORCE:
                diverged = True
                break
            if bucket is not None:
                bucket["u"].append(u)
                bucket["F"].append(F)
                bucket["Cn"].append(float(np.real(m.Cn)))
                bucket["x"].append(float(np.real(m.x)))
                bucket["sp"].append(n_sp)
                bucket["V"].append(float(n.V))
        if diverged:
            break
    if not on["F"]:
        return {"stable": False, "diverged": True}
    return {
        "stable": not diverged,
        "diverged": diverged,
        "spike_rate_on": float(np.mean(on["sp"])),
        "u_mean_on": float(np.mean(on["u"])),
        "u_max_on": float(np.max(on["u"])),
        "Cn_mean_on": float(np.mean(on["Cn"])),
        "x_mean_on": float(np.mean(on["x"])),
        "F_mean_on": float(np.mean(on["F"])),
        "F_peak_on": float(np.max(np.abs(on["F"]))),
        "V_mean_on": float(np.mean(on["V"])),
    }


def run_muscle_isolated(currents: list[float], syn_tau: float, u_gain: float) -> list[dict]:
    """Цепочка LIF → фильтр → мышца, импульсная стимуляция (без маятника)."""
    rows = []
    for I in currents:
        acc = []
        for c in range(BURST_CYCLES):
            acc.append(_burst_chain_step(I, syn_tau, u_gain))
        stable = all(a.get("stable") for a in acc)
        if not stable:
            rows.append({"I_pA": I, "stable": False})
            continue
        rows.append(
            {
                "I_pA": I,
                "stable": True,
                "spike_rate": float(np.mean([a["spike_rate_on"] for a in acc])),
                "u_mean": float(np.mean([a["u_mean_on"] for a in acc])),
                "u_max": float(np.max([a["u_max_on"] for a in acc])),
                "Cn_mean": float(np.mean([a["Cn_mean_on"] for a in acc])),
                "x_mean": float(np.mean([a["x_mean_on"] for a in acc])),
                "F_mean_N": float(np.mean([a["F_mean_on"] for a in acc])),
                "F_peak_N": float(np.max([a["F_peak_on"] for a in acc])),
                "V_mean_mV": float(np.mean([a["V_mean_on"] for a in acc])),
            }
        )
    return rows


def _make_env_for_current(I: float) -> MusclePoleEnvWithData:
    """Среда с одним уровнем тока: action 0 = I влево, action 1 = I вправо, action 2 = покой."""
    return MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        include_muscle_internal=True,
        include_neuron_state=True,
        current_levels=(float(I), 0.0),  # минимум 2 уровня; правый канал = 0
    )


ACTION_LEFT = 0
ACTION_REST = 2  # 2 * n_levels при alternate layout


def run_full_env_burst(currents: list[float], seed: int = 42) -> list[dict]:
    """Полная среда: импульсы тока влево; статистика только на фазе стимула."""
    rows = []
    for I in currents:
        env = _make_env_for_current(I)
        _env_reset(env, seed)
        on_steps = []
        diverged = False
        term = False
        for _ in range(BURST_CYCLES):
            for _ in range(STIM_STEPS):
                _, _, term, _, _ = env.step(ACTION_LEFT)
                d = env.episode_data[-1]
                f = float(d["force"])
                if not math.isfinite(f) or abs(f) > MAX_ABS_FORCE:
                    diverged = True
                    break
                on_steps.append(d)
                if term:
                    break
            if diverged:
                break
            if term:
                break
            for _ in range(REST_STEPS):
                env.step(ACTION_REST)
        env.close()
        if len(on_steps) < 3:
            rows.append({"I_pA": I, "stable": False})
            continue
        n1 = np.array([c["neuron1_state"] for c in on_steps])
        th = [c["theta"] for c in on_steps]
        rows.append(
            {
                "I_pA": I,
                "stable": not diverged,
                "spike1_rate": float(np.mean(n1[:, 1])),
                "V1_mean_mV": float(np.mean(n1[:, 0])),
                "u_left_mean": float(np.mean([c["u_left"] for c in on_steps])),
                "u_left_max": float(np.max([c["u_left"] for c in on_steps])),
                "Cn_left_mean": float(np.mean([c["Cn_left"] for c in on_steps])),
                "F_left_mean": float(np.mean([c["F_left"] for c in on_steps])),
                "F_left_peak": float(np.max(np.abs([c["F_left"] for c in on_steps]))),
                "x_left_mean": float(np.mean([c["x_left"] for c in on_steps])),
                "force_net_mean": float(np.mean([c["force"] for c in on_steps])),
                "force_net_peak": float(np.max(np.abs([c["force"] for c in on_steps]))),
                "dtheta_stim_window": float(th[-1] - th[0]),
            }
        )
    return rows


def run_single_step_response(currents: list[float], seed: int = 0) -> list[dict]:
    """Один шаг среды с заданным I — мгновенный отклик цепи."""
    rows = []
    for I in currents:
        env = _make_env_for_current(I)
        _env_reset(env, seed)
        th0 = float(env.state[0])
        env.step(ACTION_LEFT)
        d = env.episode_data[-1]
        n1 = d["neuron1_state"]
        rows.append(
            {
                "I_pA": I,
                "spike1": float(n1[1]),
                "V1_mV": float(n1[0]),
                "u_left": float(d["u_left"]),
                "Cn_left": float(d["Cn_left"]),
                "x_left": float(d["x_left"]),
                "F_left": float(d["F_left"]),
                "force_net": float(d["force"]),
                "dtheta_rad": float(d["theta"] - th0),
                "theta_dot": float(d["theta_dot"]),
            }
        )
        env.close()
    return rows


def run_env_calibration_steady(currents: list[float], seed: int = 123) -> list[dict]:
    """
    Прогрев 40 шагов + запись 40–79 (как run_experiments plot_action_currents_to_force).
    Сброс на каждом I; нестабильность только при |F|>MAX или non-finite.
    """
    rows = []
    for I in currents:
        env = _make_env_for_current(I)
        _env_reset(env, seed)
        forces, fl_vals, u_vals, sp_vals, th_vals = [], [], [], [], []
        diverged = False
        for k in range(80):
            _, _, term, _, _ = env.step(ACTION_LEFT)
            d = env.episode_data[-1]
            f = float(d["force"])
            if not math.isfinite(f) or abs(f) > MAX_ABS_FORCE:
                diverged = True
                break
            if k >= 40:
                forces.append(f)
                fl_vals.append(float(d["F_left"]))
                u_vals.append(d["u_left"])
                sp_vals.append(d["neuron1_state"][1])
                th_vals.append(d["theta"])
            if abs(f) > CALIB_STOP_FORCE or term:
                break
        env.close()
        if len(forces) < 10:
            rows.append({"I_pA": I, "stable": False})
            continue
        rows.append(
            {
                "I_pA": I,
                "stable": not diverged,
                "spike1_rate": float(np.mean(sp_vals)),
                "u_left_mean": float(np.mean(u_vals)),
                "u_left_max": float(np.max(u_vals)),
                "F_left_mean": float(np.mean(fl_vals)),
                "force_net_mean": float(np.mean(forces)),
                "force_net_std": float(np.std(forces)),
                "force_net_peak": float(np.max(np.abs(forces))),
                "dtheta_window": float(th_vals[-1] - th_vals[0]) if th_vals else 0.0,
                "theta_end_deg": float(np.degrees(th_vals[-1])) if th_vals else 0.0,
            }
        )
    return rows


def run_default_env_actions(seed: int = 42) -> list[dict]:
    """Стандартная среда (11 действий) — токи 80..450 пА."""
    from environment import DEFAULT_CURRENT_LEVELS

    env = MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        include_muscle_internal=True,
        include_neuron_state=True,
        current_levels=DEFAULT_CURRENT_LEVELS,
    )
    rows = []
    for a in range(env.action_space.n):
        Il, Ir = env.action_to_currents(a)
        _env_reset(env, seed)
        on = []
        for _ in range(STIM_STEPS):
            env.step(a)
            on.append(env.episode_data[-1])
        for _ in range(REST_STEPS):
            env.step(10)
        d0, d1 = on[0], on[-1]
        rows.append(
            {
                "action": a,
                "I_left": Il,
                "I_right": Ir,
                "spike1_rate": float(np.mean([x["neuron1_state"][1] for x in on])),
                "spike2_rate": float(np.mean([x["neuron2_state"][1] for x in on])),
                "u_left_mean": float(np.mean([x["u_left"] for x in on])),
                "u_right_mean": float(np.mean([x["u_right"] for x in on])),
                "F_left_peak": float(max(abs(x["F_left"]) for x in on)),
                "F_right_peak": float(max(abs(x["F_right"]) for x in on)),
                "force_net_peak": float(max(abs(x["force"]) for x in on)),
                "dtheta_stim": float(d1["theta"] - d0["theta"]),
            }
        )
    env.close()
    return rows


def plot_curves(data: list[dict], x_key: str, y_keys: list[tuple[str, str]], title: str, path: Path, stable_only: bool = True):
    """Несколько кривых y(I) на одном графике."""
    pts = [r for r in data if r.get("stable", True) and x_key in r]
    if not pts:
        return
    I = [r[x_key] for r in pts]
    fig, ax = plt.subplots(figsize=(9, 5))
    for yk, label in y_keys:
        y = [r.get(yk, np.nan) for r in pts]
        ax.plot(I, y, "o-", lw=1.5, ms=5, label=label)
    ax.set_xlabel("Входной ток I, пА")
    ax.set_ylabel("значение")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_grid_env(env_data: list[dict], prefix: str):
    """Сетка графиков для полной среды."""
    stable = [r for r in env_data if r.get("stable", True)]
    if not stable:
        return []
    I = np.array([r["I_pA"] for r in stable])
    panels = [
        ("spike1_rate", "Частота спайков LIF (лев.)"),
        ("V1_mean_mV", "Средний V мембраны, мВ"),
        ("u_left_mean", "Средний u (фильтр спайков)"),
        ("Cn_left_mean", "Средний Cn левой мышцы"),
        ("x_left_mean", "Средний x (активация)"),
        ("F_left_mean", "Средняя сила F_left, Н"),
        ("F_left_peak", "Пик |F_left|, Н"),
        ("force_net_mean", "Средняя F_net, Н"),
        ("force_net_peak", "Пик |F_net|, Н"),
        ("dtheta_stim_window", "Δθ за импульс, рад"),
    ]
    n = len(panels)
    ncol = 3
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 3.2 * nrow))
    axes = np.atleast_1d(axes).flatten()
    for ax, (key, title) in zip(axes, panels):
        y = [r[key] for r in stable]
        ax.plot(I, y, "o-", lw=1.5, ms=4)
        ax.set_xlabel("I, пА")
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)
    for ax in axes[len(panels) :]:
        ax.axis("off")
    fig.suptitle("Зависимости от I (импульс %d шагов, левый канал)" % STIM_STEPS, fontsize=12)
    fig.tight_layout()
    p = FIG / f"{prefix}_env_vs_current_grid.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return [p]


def plot_timeseries_sample(currents_show: list[float], seed: int = 42):
    """Осциллограммы для нескольких уровней тока."""
    fig, axes = plt.subplots(len(currents_show), 1, figsize=(12, 2.8 * len(currents_show)), sharex=True)
    if len(currents_show) == 1:
        axes = [axes]
    t_end = None
    for ax, I in zip(axes, currents_show):
        env = _make_env_for_current(I)
        _env_reset(env, seed)
        t, V, sp, u, F, th = [], [], [], [], [], []
        step_i = 0
        for _ in range(BURST_CYCLES):
            for _ in range(STIM_STEPS):
                env.step(ACTION_LEFT)
                d = env.episode_data[-1]
                t.append(step_i * env.tau)
                step_i += 1
                V.append(d["neuron1_state"][0])
                sp.append(d["neuron1_state"][1])
            for _ in range(REST_STEPS):
                env.step(ACTION_REST)
                d = env.episode_data[-1]
                t.append(step_i * env.tau)
                step_i += 1
                V.append(d["neuron1_state"][0])
                sp.append(d["neuron1_state"][1])
        env.close()
        t_end = t
        ax2 = ax.twinx()
        ax.plot(t, V, "k-", lw=1, label="V, мВ")
        ax.axhline(-55, color="r", ls="--", alpha=0.5)
        ax2.step(t, sp, where="post", color="C1", alpha=0.7, label="спайк")
        ax.set_ylabel(f"I={I:.0f} пА\nV / спайк")
        ax.grid(True, alpha=0.3)
        ax.set_title(f"Ток {I:.0f} пА: V и спайки", fontsize=10)
    axes[-1].set_xlabel("t, с")
    fig.tight_layout()
    p = FIG / "18_timeseries_V_spike_vs_current.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(len(currents_show), 1, figsize=(12, 2.5 * len(currents_show)), sharex=True)
    if len(currents_show) == 1:
        axes = [axes]
    for ax, I in zip(axes, currents_show):
        env = _make_env_for_current(I)
        _env_reset(env, seed)
        t, u, Fl, Fn, th = [], [], [], [], []
        step_i = 0
        for _ in range(BURST_CYCLES):
            for _ in range(STIM_STEPS):
                env.step(ACTION_LEFT)
                d = env.episode_data[-1]
                t.append(step_i * env.tau)
                step_i += 1
                u.append(d["u_left"])
                Fl.append(d["F_left"])
                Fn.append(d["force"])
                th.append(np.degrees(d["theta"]))
            for _ in range(REST_STEPS):
                env.step(ACTION_REST)
                d = env.episode_data[-1]
                t.append(step_i * env.tau)
                step_i += 1
                u.append(d["u_left"])
                Fl.append(d["F_left"])
                Fn.append(d["force"])
                th.append(np.degrees(d["theta"]))
        env.close()
        ax.plot(t, u, label="u")
        ax.plot(t, Fl, label="F_left")
        ax.plot(t, Fn, label="F_net")
        ax2 = ax.twinx()
        ax2.plot(t, th, "g--", lw=1, label="θ, °")
        ax.set_ylabel(f"I={I:.0f} пА")
        ax.legend(loc="upper left", fontsize=7)
        ax2.legend(loc="upper right", fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.set_title(f"Ток {I:.0f} пА: u, силы, угол", fontsize=10)
    axes[-1].set_xlabel("t, с")
    fig.tight_layout()
    p2 = FIG / "19_timeseries_u_force_theta_vs_current.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    return [p, p2]


def save_csv(rows: list[dict], path: Path):
    if not rows:
        return
    keys = list(rows[0].keys())
    lines = [",".join(keys)]
    for r in rows:
        lines.append(",".join(str(r.get(k, "")) for k in keys))
    path.write_text("\n".join(lines), encoding="utf-8")


def write_report_md(
    out_path: Path,
    meta: dict,
    lif_rows: list[dict],
    chain_rows: list[dict],
    env_rows: list[dict],
    calib_rows: list[dict],
    single_rows: list[dict],
    action_rows: list[dict],
    figure_paths: list[str],
):
    def table(rows, cols):
        if not rows:
            return "_нет данных_\n"
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for r in rows:
            lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
        return "\n".join(lines) + "\n"

    stable_env = [r for r in env_rows if r.get("stable", True)]
    with out_path.open("w", encoding="utf-8") as f:
        f.write("# Зависимости параметров от входного тока\n\n")
        f.write(f"**Дата:** {meta['timestamp']}\n\n")
        f.write(f"**Скрипт:** `experiments/current_sweep_analysis.py`\n\n")
        f.write("## Протокол\n\n")
        f.write(
            f"- Сетка токов: {len(meta['currents'])} точек от {min(meta['currents']):.0f} до {max(meta['currents']):.0f} пА\n"
        )
        f.write(f"- Шаг среды τ = 0.02 с (20 мс на шаг LIF)\n")
        f.write(
            f"- Импульсный протокол: {STIM_STEPS} шагов тока + {REST_STEPS} покой, "
            f"{BURST_CYCLES} цикла\n"
        )
        f.write(
            f"- **u(t)**: прямоугольный импульс **{U_PULSE_AMPLITUDE_V} V** на **{U_PULSE_DURATION_MS} мс** "
            "с момента каждого спайка LIF (субшаг 0.5 мс)\n\n"
        )

        f.write("## 1. Цепочка сигналов\n\n")
        f.write("```\n")
        f.write("I (пА) → LIF (V, spike) → u=5V×3ms → мышца (Cn, x, F) → F_net → θ, θ̇\n")
        f.write("```\n\n")

        f.write("## 2. LIF (изолированно)\n\n")
        f.write(
            table(
                lif_rows,
                ["I_pA", "V_mean_mV", "spikes_per_step_mean", "spike_rate_hz", "spike_count"],
            )
        )
        f.write(
            "\n**Вывод:** с субшаговой интеграцией (0.5 мс) число спайков за шаг 20 мс "
            "монотонно растёт с током до насыщения рефрактерностью.\n\n"
        )

        f.write("## 3. LIF → фильтр → мышца (без маятника)\n\n")
        f.write(
            table(
                [r for r in chain_rows if r.get("stable", True)],
                ["I_pA", "spike_rate", "u_mean", "Cn_mean", "x_mean", "F_mean_N"],
            )
        )
        f.write("\n## 4. Полная среда (импульс тока влево, фаза стимула)\n\n")
        f.write(
            table(
                stable_env,
                [
                    "I_pA",
                    "spike1_rate",
                    "u_left_mean",
                    "F_left_mean",
                    "F_left_peak",
                    "force_net_peak",
                    "dtheta_stim_window",
                ],
            )
        )
        unstable = [r["I_pA"] for r in env_rows if not r.get("stable", True)]
        if unstable:
            f.write(f"\nНестабильные точки burst (|F|>{MAX_ABS_FORCE}): {unstable}\n\n")

        f.write("## 4b. Полная среда — калибровка силы (80 шагов, окно 40–79)\n\n")
        f.write(
            table(
                [r for r in calib_rows if r.get("stable", True)],
                ["I_pA", "spike1_rate", "u_left_mean", "force_net_mean", "force_net_peak", "theta_end_deg"],
            )
        )
        cal_unstable = [r["I_pA"] for r in calib_rows if not r.get("stable", True)]
        if cal_unstable:
            f.write(f"\nНестабильные при длительной стимуляции: {cal_unstable}\n\n")

        f.write("## 5. Один шаг среды (мгновенный отклик)\n\n")
        f.write(
            table(
                single_rows,
                ["I_pA", "spike1", "u_left", "F_left", "force_net", "dtheta_rad"],
            )
        )

        f.write("\n## 6. Стандартные действия среды (0..10)\n\n")
        f.write(
            table(
                action_rows,
                [
                    "action",
                    "I_left",
                    "I_right",
                    "spike1_rate",
                    "u_left_mean",
                    "force_net_peak",
                    "dtheta_stim",
                ],
            )
        )

        f.write("\n## 7. Сводная таблица зависимостей\n\n")
        f.write("| Параметр | Зависимость от I |\n")
        f.write("|----------|------------------|\n")
        deps = [
            ("V мембраны", "рост до плато; при I<~100 пА близок к покою −75 мВ"),
            ("Частота спайков", "порог ~120–140 пА; выше — насыщение (~0.5 спайк/шаг)"),
            ("u (команда мышцы)", f"прямоугольник {U_PULSE_AMPLITUDE_V} V × {U_PULSE_DURATION_MS} мс после спайка"),
            ("Cn", "интеграл от u; растёт за импульс, падает в паузе"),
            ("x, activation", "следуют за Cn (степень m=2.5); малы при коротком импульсе"),
            ("F_left, F_right", "интегратор; пик силы за импульс растёт с I (до ~10–100 Н)"),
            ("F_net", "F_right − F_left; знак → направление момента"),
            ("θ, θ̇", "Δθ за импульс растёт с |F_net|; без управления шест падает"),
        ]
        for p, d in deps:
            f.write(f"| {p} | {d} |\n")

        f.write("\n**Ограничение:** при постоянном токе >100 пА >40 шагов модель мышцы численно раздувается; "
                "используйте импульсы или действия 0..10 с паузами.\n\n")

        f.write("## 8. Графики\n\n")
        for p in figure_paths:
            name = Path(p).name
            f.write(f"![{name}](figures/{name})\n\n")

        f.write("## 9. Файлы данных\n\n")
        f.write(f"- JSON: `runs/{meta['run_id']}/current_sweep_results.json`\n")
        f.write(f"- CSV: `runs/{meta['run_id']}/*.csv`\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fine", action="store_true", help="плотная сетка 0..500 шаг 25 пА")
    args = ap.parse_args()
    currents = FINE_CURRENTS if args.fine else COARSE_CURRENTS

    run_id = f"current_sweep_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Сетка токов: {len(currents)} точек")
    print("1/5 LIF изолированно...")
    lif_rows = run_lif_isolated(currents)

    print("2/5 LIF -> u -> muscle...")
    chain_rows = run_muscle_isolated(currents, syn_tau=0.12, u_gain=0.35)

    print("3/7 Full env burst...")
    env_rows = run_full_env_burst(currents)

    print("4/7 Single-step response...")
    single_rows = run_single_step_response(currents)

    print("5/7 Calibration steady (80 steps)...")
    calib_rows = run_env_calibration_steady(currents)

    print("6/7 Default actions 0..10...")
    action_rows = run_default_env_actions()

    results = {
        "meta": {
            "timestamp": datetime.now().isoformat(),
            "run_id": run_id,
            "currents": currents,
            "stim_steps": STIM_STEPS,
            "rest_steps": REST_STEPS,
            "burst_cycles": BURST_CYCLES,
            "protocol": f"burst_{STIM_STEPS}_{REST_STEPS}_x{BURST_CYCLES}",
        },
        "lif_isolated": lif_rows,
        "chain_no_pole": chain_rows,
        "full_env_burst": env_rows,
        "full_env_calibration": calib_rows,
        "single_step": single_rows,
        "default_actions": action_rows,
    }
    json_path = run_dir / "current_sweep_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"JSON: {json_path}")

    for name, rows in (
        ("lif", lif_rows),
        ("chain", chain_rows),
        ("env_burst", env_rows),
        ("env_calibration", calib_rows),
        ("single_step", single_rows),
        ("actions", action_rows),
    ):
        save_csv(rows, run_dir / f"{name}.csv")

    print("7/7 Plots...")
    fig_paths = []
    plot_curves(
        lif_rows,
        "I_pA",
        [
            ("spikes_per_step_mean", "спайков за шаг 20 мс"),
            ("spike_rate_hz", "частота, Гц"),
            ("V_mean_mV", "V среднее"),
        ],
        "LIF: число спайков vs ток (субшаги 0.5 мс)",
        FIG / "18_lif_spike_V_vs_current.png",
    )
    fig_paths.append(str(FIG / "18_lif_spike_V_vs_current.png"))

    stable_chain = [r for r in chain_rows if r.get("stable", True)]
    plot_curves(
        stable_chain,
        "I_pA",
        [
            ("u_mean", "u среднее"),
            ("F_mean_N", "F среднее"),
            ("Cn_mean", "Cn"),
            ("x_mean", "x"),
        ],
        "Цепочка без маятника vs I",
        FIG / "18_chain_u_F_vs_current.png",
    )
    fig_paths.append(str(FIG / "18_chain_u_F_vs_current.png"))

    fig_paths.extend(plot_grid_env(env_rows, "18"))
    fig_paths.extend(
        plot_timeseries_sample([80, 140, 220, 450], seed=42)
    )

    stable_cal = [r for r in calib_rows if r.get("stable", True)]
    plot_curves(
        stable_cal,
        "I_pA",
        [("force_net_mean", "F_net mean"), ("u_left_mean", "u mean"), ("spike1_rate", "spikes")],
        "Калибровка: F_net, u, спайки vs I",
        FIG / "20_calibration_force_vs_current.png",
    )
    fig_paths.append(str(FIG / "20_calibration_force_vs_current.png"))

    plot_curves(
        stable_cal,
        "I_pA",
        [("theta_end_deg", "theta end deg")],
        "Калибровка: угол в конце окна vs I",
        FIG / "20_calibration_theta_vs_current.png",
    )
    fig_paths.append(str(FIG / "20_calibration_theta_vs_current.png"))

    plot_curves(
        single_rows,
        "I_pA",
        [("u_left", "u"), ("F_left", "F_left"), ("dtheta_rad", "Δθ 1 шаг")],
        "Один шаг: u, F, Δθ vs I",
        FIG / "20_single_step_vs_current.png",
        stable_only=False,
    )
    fig_paths.append(str(FIG / "20_single_step_vs_current.png"))

    report_path = EXP / "CURRENT_DEPENDENCIES_REPORT.md"
    write_report_md(
        report_path,
        results["meta"],
        lif_rows,
        chain_rows,
        env_rows,
        calib_rows,
        single_rows,
        action_rows,
        [Path(p).name for p in fig_paths],
    )
    print(f"Отчёт: {report_path}")

    # Краткая вставка в конец REPORT.md
    main_report = EXP / "REPORT.md"
    marker = "## 9. Зависимости всех параметров от входного тока"
    section = (
        f"\n\n{marker}\n\n"
        f"Полный прогон: `{run_id}` ({results['meta']['timestamp']}).\n\n"
        f"Детальный отчёт: [CURRENT_DEPENDENCIES_REPORT.md](CURRENT_DEPENDENCIES_REPORT.md)\n\n"
        f"Данные: [runs/{run_id}/current_sweep_results.json](runs/{run_id}/current_sweep_results.json)\n\n"
        f"Графики: `figures/18_*`, `figures/19_*`, `figures/20_*`.\n"
    )
    text = main_report.read_text(encoding="utf-8")
    if marker in text:
        text = text.split(marker)[0].rstrip() + section
    else:
        text = text.rstrip() + section
    main_report.write_text(text, encoding="utf-8")
    print("Обновлён REPORT.md (секция 9)")


if __name__ == "__main__":
    main()
