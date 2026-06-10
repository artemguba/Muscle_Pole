"""
Генерация графиков и чисел для отчёта.

Запуск (из `new_project/`):
  python experiments/run_experiments.py --quick
  python experiments/run_experiments.py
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
for p in (ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

FIG = EXP_DIR / "figures"
FIG_DATA = EXP_DIR / "figure_data"
MODELS = EXP_DIR / "models"
FIG.mkdir(parents=True, exist_ok=True)
FIG_DATA.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

from environment import MusclePoleEnvWithData, NINE_CURRENT_LEVELS, RewardConfig  # noqa: E402
from models import SimpleAdaptedMuscle  # noqa: E402
from neurons import LIFNeuron  # noqa: E402
from agents import PPOAgent  # noqa: E402
from classic_controllers import DiscretePIDController, FuzzyBalanceController  # noqa: E402


def _save_csv_rows(name: str, fieldnames: list[str], rows: list[dict]):
    p = FIG_DATA / f"{name}.csv"
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return p


def _env_reset(env, seed=None):
    if seed is None:
        return env.reset()
    try:
        return env.reset(seed=seed)
    except TypeError:
        if hasattr(env, "seed"):
            env.seed(seed)
        return env.reset()


def plot_muscle_open_loop():
    m = SimpleAdaptedMuscle(parameter_set="set1", N=100)
    dt = 0.02
    t, F, x = [], [], []
    rows = []
    for k in range(400):
        u = 1.0 if k < 100 else 0.0
        f = m.step(dt, u)
        t.append(k * dt)
        F.append(f)
        x.append(m.activation)
        rows.append(
            {
                "t_s": k * dt,
                "u": float(u),
                "F": float(f),
                "x": float(m.activation),
            }
        )
    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    ax[0].plot(t, F, "b-", lw=1.2)
    ax[0].set_ylabel("Сила F")
    ax[0].set_title("Мышца: отклик на u=1, затем u=0")
    ax[0].grid(True, alpha=0.3)
    ax[1].plot(t, x, "g-", lw=1.2)
    ax[1].set_ylabel("Активация x")
    ax[1].set_xlabel("t, с")
    ax[1].grid(True, alpha=0.3)
    fig.tight_layout()
    p = FIG / "01_muscle_openloop.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    _save_csv_rows("01_muscle_openloop", ["t_s", "u", "F", "x"], rows)
    return p


def plot_lif_spikes():
    n = LIFNeuron()
    dt = 20.0
    t_ms, V, sp = [], [], []
    T = 0.0
    rows = []
    for k in range(200):
        I = 120.0 if 20 <= k < 120 else 0.0
        n.step(dt=dt, I=I, current_time=T)
        T += dt
        t_ms.append(T)
        V.append(n.V)
        sp.append(n.n_spikes_last_step)
        rows.append(
            {
                "t_s": float(T / 1000.0),
                "I_pA": float(I),
                "V_mV": float(n.V),
                "spikes_per_step": int(n.n_spikes_last_step),
            }
        )
    fig, ax = plt.subplots(2, 1, figsize=(8, 4), sharex=True)
    ax[0].plot(np.array(t_ms) / 1000.0, V, "k", lw=1)
    ax[0].axhline(-56.0, color="r", ls="--", alpha=0.5, label="порог")
    ax[0].set_ylabel("V, мВ")
    ax[0].legend()
    ax[0].set_title("LIF: потенциал и спайки при ступенчатом токе")
    ax[0].grid(True, alpha=0.3)
    ax[1].step(np.array(t_ms) / 1000.0, sp, where="post", color="C1")
    ax[1].set_ylabel("спайков/шаг")
    ax[1].set_xlabel("t, с")
    ax[1].grid(True, alpha=0.3)
    fig.tight_layout()
    p = FIG / "02_lif_response.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    _save_csv_rows("02_lif_response", ["t_s", "I_pA", "V_mV", "spikes_per_step"], rows)
    return p


def rollout_env(controller, env: MusclePoleEnvWithData, max_steps: int = 500, seed: int = 0):
    _env_reset(env, seed)
    if hasattr(controller, "reset"):
        controller.reset()
    thetas, theta_dots, forces, rewards = [], [], [], []
    total_r = 0.0
    for _ in range(max_steps):
        th, wd = float(env.state[0]), float(env.state[1])
        if isinstance(controller, DiscretePIDController):
            a = controller(th, wd, env.tau)
        elif isinstance(controller, FuzzyBalanceController):
            a = controller(th, wd, env.theta_threshold_radians, env.max_angular_velocity)
        else:
            raise TypeError(controller)
        s, r, term, trunc, _ = env.step(a)
        total_r += r
        thetas.append(s[0])
        theta_dots.append(s[1])
        forces.append(env.episode_forces[-1] if env.episode_forces else 0.0)
        rewards.append(r)
        if term or trunc:
            break
    return {
        "length": len(thetas),
        "reward": total_r,
        "theta": np.array(thetas),
        "theta_dot": np.array(theta_dots),
        "force": np.array(forces),
    }


def plot_chain_episode():
    env = MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        include_muscle_internal=True,
        include_neuron_state=True,
    )
    _env_reset(env, 42)
    n_steps = 300
    theta, F, a_l, a_r, sp1, sp2, u_l, u_r, I_l, I_r = [], [], [], [], [], [], [], [], [], []
    actions = []
    for t in range(n_steps):
        if t < 80:
            a = 4
        elif t < 160:
            a = 9
        else:
            a = 10
        s, _, term, _, _ = env.step(a)
        theta.append(s[0])
        F.append(env.episode_forces[-1])
        a_l.append(env.muscle_left.activation)
        a_r.append(env.muscle_right.activation)
        sp1.append(env.lif1.spike)
        sp2.append(env.lif2.spike)
        u_l.append(env.u_left)
        u_r.append(env.u_right)
        I_l.append(env.episode_data[-1]["I_left"])
        I_r.append(env.episode_data[-1]["I_right"])
        actions.append(int(a))
        if term:
            break
    t_axis = np.arange(len(theta)) * env.tau
    fig, ax = plt.subplots(6, 1, figsize=(10, 10), sharex=True)
    ax[0].plot(t_axis, np.degrees(theta), lw=1.2)
    ax[0].set_ylabel("θ, °")
    ax[0].set_title("Цепь: ток → LIF → u(t) мышцы → сила → угол → спайки")
    ax[0].grid(True, alpha=0.3)
    ax[1].plot(t_axis, F, color="C0")
    ax[1].set_ylabel("Сила (сумм.)")
    ax[1].grid(True, alpha=0.3)
    ax[2].plot(t_axis, I_l, label="I_left (пА)")
    ax[2].plot(t_axis, I_r, label="I_right (пА)")
    ax[2].legend(fontsize=8)
    ax[2].set_ylabel("ток")
    ax[2].grid(True, alpha=0.3)
    ax[3].step(t_axis, sp1, where="post", label="LIF лев.")
    ax[3].step(t_axis, sp2, where="post", label="LIF пр.")
    ax[3].legend(fontsize=8)
    ax[3].set_ylabel("спайк")
    ax[3].grid(True, alpha=0.3)
    ax[4].plot(t_axis, u_l, label="u_left (5V×3ms)")
    ax[4].plot(t_axis, u_r, label="u_right (фильтр)")
    ax[4].legend(fontsize=8)
    ax[4].set_ylabel("u(t)")
    ax[4].grid(True, alpha=0.3)
    ax[5].plot(t_axis, a_l, label="мышца лев.: x")
    ax[5].plot(t_axis, a_r, label="мышца прав.: x")
    ax[5].legend(fontsize=8)
    ax[5].set_ylabel("активация x")
    ax[5].set_xlabel("t, с")
    ax[5].grid(True, alpha=0.3)
    fig.tight_layout()
    p = FIG / "03_chain_theta_force_spikes.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    rows = []
    for i, tt in enumerate(t_axis):
        rows.append(
            {
                "t_s": float(tt),
                "action": int(actions[i]),
                "theta_deg": float(np.degrees(theta[i])),
                "force_net": float(F[i]),
                "I_left_pA": float(I_l[i]),
                "I_right_pA": float(I_r[i]),
                "spike_left": int(sp1[i]),
                "spike_right": int(sp2[i]),
                "u_left": float(u_l[i]),
                "u_right": float(u_r[i]),
                "act_left": float(a_l[i]),
                "act_right": float(a_r[i]),
            }
        )
    _save_csv_rows(
        "03_chain_theta_force_spikes",
        [
            "t_s",
            "action",
            "theta_deg",
            "force_net",
            "I_left_pA",
            "I_right_pA",
            "spike_left",
            "spike_right",
            "u_left",
            "u_right",
            "act_left",
            "act_right",
        ],
        rows,
    )
    env.close()
    return p


def plot_full_internal_states_episode():
    """
    Графики всех величин мышцы и нейрона из одного диагностического эпизода.
    """
    env = MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        include_muscle_internal=True,
        include_neuron_state=True,
    )
    _env_reset(env, 7)
    n_steps = 260
    for t in range(n_steps):
        if t < 60:
            a = 4
        elif t < 120:
            a = 9
        else:
            a = 10
        _, _, term, _, _ = env.step(a)
        if term:
            break

    t_axis = np.arange(len(env.episode_data)) * env.tau
    d = env.episode_data

    # Мышцы: Cn/F/x/activation (левая/правая)
    fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    ax[0].plot(t_axis, [row["I_left"] for row in d], label="I_left")
    ax[0].plot(t_axis, [row["I_right"] for row in d], label="I_right")
    ax[0].set_ylabel("I, пА")
    ax[0].legend(fontsize=8)
    ax[0].grid(True, alpha=0.3)
    ax[0].set_title("Все величины мышц (внутренние состояния)")

    ax[1].plot(t_axis, [env.muscle_left.Cn for _ in d], alpha=0.0)  # якорь масштаба
    ax[1].plot(t_axis, [row["u_left"] for row in d], label="u_left")
    ax[1].plot(t_axis, [row["u_right"] for row in d], label="u_right")
    ax[1].set_ylabel("u(t)")
    ax[1].legend(fontsize=8)
    ax[1].grid(True, alpha=0.3)

    ax[2].plot(t_axis, [row["x_left"] for row in d], label="x_left")
    ax[2].plot(t_axis, [row["x_right"] for row in d], label="x_right")
    ax[2].set_ylabel("x")
    ax[2].legend(fontsize=8)
    ax[2].grid(True, alpha=0.3)

    ax[3].plot(t_axis, [row["F_left"] for row in d], label="F_left")
    ax[3].plot(t_axis, [row["F_right"] for row in d], label="F_right")
    ax[3].plot(t_axis, [row["force"] for row in d], label="force (F_right-F_left)", alpha=0.8)
    ax[3].set_ylabel("F")
    ax[3].set_xlabel("t, c")
    ax[3].legend(fontsize=8)
    ax[3].grid(True, alpha=0.3)
    fig.tight_layout()
    p1 = FIG / "10_muscle_all_variables.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    rows_m = []
    for i, tt in enumerate(t_axis):
        row = d[i]
        rows_m.append(
            {
                "t_s": float(tt),
                "I_left_pA": float(row["I_left"]),
                "I_right_pA": float(row["I_right"]),
                "u_left": float(row["u_left"]),
                "u_right": float(row["u_right"]),
                "x_left": float(row["x_left"]),
                "x_right": float(row["x_right"]),
                "F_left": float(row["F_left"]),
                "F_right": float(row["F_right"]),
                "force_net": float(row["force"]),
            }
        )
    _save_csv_rows(
        "10_muscle_all_variables",
        ["t_s", "I_left_pA", "I_right_pA", "u_left", "u_right", "x_left", "x_right", "F_left", "F_right", "force_net"],
        rows_m,
    )

    # Нейроны: все 8 величин из get_observable_state() для обоих нейронов
    fig, ax = plt.subplots(6, 1, figsize=(10, 13), sharex=True)
    ax[0].plot(t_axis, [row["V1"] for row in d], label="V1")
    ax[0].plot(t_axis, [row["V2"] for row in d], label="V2")
    ax[0].axhline(-55.0, color="r", ls="--", alpha=0.4, label="V_th (пример)")
    ax[0].set_ylabel("V, мВ")
    ax[0].legend(fontsize=8)
    ax[0].grid(True, alpha=0.3)
    ax[0].set_title("Все величины нейронов (наблюдаемые состояния)")

    ax[1].step(t_axis, [row["spike1"] for row in d], where="post", label="spike1")
    ax[1].step(t_axis, [row["spike2"] for row in d], where="post", label="spike2")
    ax[1].set_ylabel("spike")
    ax[1].legend(fontsize=8)
    ax[1].grid(True, alpha=0.3)

    ax[2].plot(t_axis, [row["neuron1_state"][2] for row in d], label="t_ref_remaining_1")
    ax[2].plot(t_axis, [row["neuron2_state"][2] for row in d], label="t_ref_remaining_2")
    ax[2].set_ylabel("t_ref, мс")
    ax[2].legend(fontsize=8)
    ax[2].grid(True, alpha=0.3)

    ax[3].plot(t_axis, [row["neuron1_state"][4] for row in d], label="I_incoming_1")
    ax[3].plot(t_axis, [row["neuron2_state"][4] for row in d], label="I_incoming_2")
    ax[3].set_ylabel("I_in, пА")
    ax[3].legend(fontsize=8)
    ax[3].grid(True, alpha=0.3)

    ax[4].plot(t_axis, [row["neuron1_state"][6] for row in d], label="spike_count_1")
    ax[4].plot(t_axis, [row["neuron2_state"][6] for row in d], label="spike_count_2")
    ax[4].set_ylabel("count")
    ax[4].legend(fontsize=8)
    ax[4].grid(True, alpha=0.3)

    ax[5].plot(t_axis, [row["neuron1_state"][7] for row in d], label="last_spike_time_1, ms")
    ax[5].plot(t_axis, [row["neuron2_state"][7] for row in d], label="last_spike_time_2, ms")
    ax[5].set_ylabel("t_last, мс")
    ax[5].set_xlabel("t, c")
    ax[5].legend(fontsize=8)
    ax[5].grid(True, alpha=0.3)

    fig.tight_layout()
    p2 = FIG / "11_neuron_all_variables.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    rows_n = []
    for i, tt in enumerate(t_axis):
        row = d[i]
        rows_n.append(
            {
                "t_s": float(tt),
                "V1_mV": float(row["V1"]),
                "V2_mV": float(row["V2"]),
                "spike1": int(row["spike1"]),
                "spike2": int(row["spike2"]),
                "t_ref_remaining_1_ms": float(row["neuron1_state"][2]),
                "t_ref_remaining_2_ms": float(row["neuron2_state"][2]),
                "I_incoming_1_pA": float(row["neuron1_state"][4]),
                "I_incoming_2_pA": float(row["neuron2_state"][4]),
                "spike_count_1": float(row["neuron1_state"][6]),
                "spike_count_2": float(row["neuron2_state"][6]),
                "last_spike_time_1_ms": float(row["neuron1_state"][7]),
                "last_spike_time_2_ms": float(row["neuron2_state"][7]),
            }
        )
    _save_csv_rows(
        "11_neuron_all_variables",
        [
            "t_s",
            "V1_mV",
            "V2_mV",
            "spike1",
            "spike2",
            "t_ref_remaining_1_ms",
            "t_ref_remaining_2_ms",
            "I_incoming_1_pA",
            "I_incoming_2_pA",
            "spike_count_1",
            "spike_count_2",
            "last_spike_time_1_ms",
            "last_spike_time_2_ms",
        ],
        rows_n,
    )

    env.close()
    return p1, p2


def plot_action_currents_to_force():
    """
    Калибровка: действие (амплитуда тока) → средняя сила.
    Делаем короткие прогоны при фиксированном начальном состоянии.
    """
    env = MusclePoleEnvWithData(render_mode=None, include_muscle_state=True)
    levels = list(range(env.action_space.n))
    means = []
    stds = []
    rows = []
    for a in levels:
        _env_reset(env, 123)
        # прогреваем фильтр и мышцы несколько шагов
        forces = []
        for k in range(120):
            _, _, term, _, _ = env.step(a)
            if k >= 40:
                forces.append(env.episode_forces[-1])
            if term:
                break
        forces = np.array(forces, dtype=np.float64) if forces else np.array([0.0])
        means.append(float(forces.mean()))
        stds.append(float(forces.std()))
        rows.append(
            {
                "action": int(a),
                "mean_force": float(forces.mean()),
                "std_force": float(forces.std()),
                "n_samples": int(len(forces)),
            }
        )
    env.close()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.errorbar(levels, means, yerr=stds, fmt="o-", capsize=4, lw=1.2)
    ax.set_xlabel("действие (уровень прямоугольного тока)")
    ax.set_ylabel("средняя сила (после прогрева)")
    ax.set_title("Калибровка: действие → сила через LIF→u(t)→мышцу")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p = FIG / "09_action_to_force.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    _save_csv_rows("09_action_to_force", ["action", "mean_force", "std_force", "n_samples"], rows)
    return p


def plot_action_calibration_bc():
    """
    Варианты B (alternate, 9 уровней) и C (grid 3x3) — действие -> средняя сила (как 09).
    """
    outs = []
    for suffix, title, kw in (
        ("b", "B: alternate, 9 уровней тока", {"current_levels": NINE_CURRENT_LEVELS, "action_layout": "alternate"}),
        ("c", "C: grid 3x3 (90, 230, 400) пА", {"current_levels": (90.0, 230.0, 400.0), "action_layout": "grid", "grid_side": 3}),
    ):
        env = MusclePoleEnvWithData(render_mode=None, include_muscle_state=True, **kw)
        levels = list(range(env.action_space.n))
        means = []
        stds = []
        rows = []
        for a in levels:
            _env_reset(env, 123)
            forces = []
            for k in range(120):
                _, _, term, _, _ = env.step(a)
                if k >= 40:
                    forces.append(env.episode_forces[-1])
                if term:
                    break
            forces = np.array(forces, dtype=np.float64) if forces else np.array([0.0])
            means.append(float(forces.mean()))
            stds.append(float(forces.std()))
            rows.append(
                {
                    "action": int(a),
                    "mean_force": float(forces.mean()),
                    "std_force": float(forces.std()),
                    "n_samples": int(len(forces)),
                }
            )
        env.close()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.errorbar(levels, means, yerr=stds, fmt="o-", capsize=4, lw=1.2)
        ax.set_xlabel("действие (индекс)")
        ax.set_ylabel("средняя сила (после прогрева)")
        ax.set_title(f"Калибровка: действие -> сила ({title})")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        p = FIG / f"09{suffix}_action_to_force.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        _save_csv_rows(
            f"09{suffix}_action_to_force",
            ["action", "mean_force", "std_force", "n_samples"],
            rows,
        )
        outs.append(p)
    return outs


def eval_classic_and_plot():
    env = MusclePoleEnvWithData(render_mode=None, include_muscle_state=True)
    pid = DiscretePIDController()
    fuzz = FuzzyBalanceController()
    seeds = list(range(12))
    pid_lens, fz_lens, rnd_lens = [], [], []
    pid_roll = None
    fz_roll = None
    rnd_roll = None
    for sd in seeds:
        r1 = rollout_env(pid, env, max_steps=600, seed=sd)
        pid_lens.append(r1["length"])
        if pid_roll is None or r1["length"] > pid_roll["length"]:
            pid_roll = r1
        r2 = rollout_env(fuzz, env, max_steps=600, seed=sd)
        fz_lens.append(r2["length"])
        if fz_roll is None or r2["length"] > fz_roll["length"]:
            fz_roll = r2
        r3 = rollout_random(env, max_steps=600, seed=sd)
        rnd_lens.append(r3["length"])
        if rnd_roll is None or r3["length"] > rnd_roll["length"]:
            rnd_roll = r3
    env.close()

    fig, ax = plt.subplots(1, 1, figsize=(7, 4))
    ax.bar(
        [0, 1, 2],
        [np.mean(pid_lens), np.mean(fz_lens), np.mean(rnd_lens)],
        yerr=[np.std(pid_lens), np.std(fz_lens), np.std(rnd_lens)],
        capsize=6,
        color=["steelblue", "darkorange", "#888888"],
    )
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["PID", "Нечёткий", "Случайный"])
    ax.set_ylabel("Длина эпизода (шаги)")
    ax.set_title("Классические регуляторы и случайный baseline: средняя длина по 12 seed")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    p1 = FIG / "04_classic_episode_length.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    rows_len = []
    for i, sd in enumerate(seeds):
        rows_len.append(
            {
                "seed": int(sd),
                "pid_len": int(pid_lens[i]),
                "fuzzy_len": int(fz_lens[i]),
                "random_len": int(rnd_lens[i]),
            }
        )
    _save_csv_rows("04_classic_episode_length", ["seed", "pid_len", "fuzzy_len", "random_len"], rows_len)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.arange(len(pid_roll["theta"])) * 0.02, np.degrees(pid_roll["theta"]), label="PID (лучший seed)")
    ax.plot(np.arange(len(fz_roll["theta"])) * 0.02, np.degrees(fz_roll["theta"]), label="Нечёткий (лучший seed)")
    ax.plot(
        np.arange(len(rnd_roll["theta"])) * 0.02,
        np.degrees(rnd_roll["theta"]),
        label="Случайный (лучший seed)",
        color="#888888",
        ls="--",
    )
    ax.set_xlabel("t, с")
    ax.set_ylabel("θ, °")
    ax.legend()
    ax.set_title("Лучшие траектории θ")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p2 = FIG / "05_classic_theta_best.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    rows_theta = []
    max_len = max(len(pid_roll["theta"]), len(fz_roll["theta"]), len(rnd_roll["theta"]))
    for i in range(max_len):
        rows_theta.append(
            {
                "t_s": float(i * 0.02),
                "theta_pid_deg": float(np.degrees(pid_roll["theta"][i])) if i < len(pid_roll["theta"]) else "",
                "theta_fuzzy_deg": float(np.degrees(fz_roll["theta"][i])) if i < len(fz_roll["theta"]) else "",
                "theta_random_deg": float(np.degrees(rnd_roll["theta"][i])) if i < len(rnd_roll["theta"]) else "",
            }
        )
    _save_csv_rows("05_classic_theta_best", ["t_s", "theta_pid_deg", "theta_fuzzy_deg", "theta_random_deg"], rows_theta)
    return p1, p2, float(np.mean(pid_lens)), float(np.mean(fz_lens)), float(np.mean(rnd_lens))


def train_ppo_tagged(total_steps: int, reward_cfg: RewardConfig, include_integral: bool, tag: str):
    env = MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        include_theta_integral=include_integral,
        reward_config=reward_cfg,
    )
    agent = PPOAgent(env, lr=3e-4, update_epochs=4, batch_size=256, entropy_coef=0.02)
    state = env.reset()
    step_count = 0
    ep_reward = 0.0
    ep_returns = []
    window = 25
    returns_window = []

    while step_count < total_steps:
        action, log_prob, value = agent.select_action(state)
        next_state, reward, terminated, truncated, _ = env.step(int(action))
        done = terminated or truncated
        agent.store_transition(state, action, log_prob, value, reward, terminated)
        state = next_state
        ep_reward += reward
        step_count += 1
        if done:
            agent.update(last_value=0.0)
            ep_returns.append(ep_reward)
            returns_window.append(ep_reward)
            if len(returns_window) > window:
                returns_window.pop(0)
            state = env.reset()
            ep_reward = 0.0
            agent.reset_buffer()

    torch.save(agent.network.state_dict(), MODELS / f"ppo_{tag}.pth")
    env.close()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(ep_returns, alpha=0.35, label="награда эпизода")
    if len(ep_returns) >= window:
        mv = np.convolve(ep_returns, np.ones(window) / window, mode="valid")
        ax.plot(range(window - 1, len(ep_returns)), mv, lw=2, label=f"скользящее {window}")
    ax.set_xlabel("Эпизод")
    ax.set_ylabel("Суммарная награда")
    ax.set_title(f"PPO обучение ({tag})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    pf = FIG / f"06_ppo_learning_{tag}.png"
    fig.savefig(pf, dpi=150)
    plt.close(fig)
    rows = []
    if len(ep_returns) >= window:
        mv = np.convolve(ep_returns, np.ones(window) / window, mode="valid")
        for i, v in enumerate(ep_returns):
            ma = float(mv[i - (window - 1)]) if i >= window - 1 else ""
            rows.append({"episode": int(i), "ep_return": float(v), "moving_avg_return": ma})
    else:
        for i, v in enumerate(ep_returns):
            rows.append({"episode": int(i), "ep_return": float(v), "moving_avg_return": ""})
    _save_csv_rows(f"06_ppo_learning_{tag}", ["episode", "ep_return", "moving_avg_return"], rows)
    return pf, agent


def rollout_ppo(agent: PPOAgent, env: MusclePoleEnvWithData, max_steps: int = 600, seed: int = 0):
    obs = _env_reset(env, seed)
    state = np.asarray(obs, dtype=np.float32).copy()
    thetas = []
    theta_dots = []
    total_r = 0.0
    agent.network.eval()
    for _ in range(max_steps):
        with torch.no_grad():
            ns = agent.normalize_state(state)
            st = torch.FloatTensor(ns).unsqueeze(0)
            probs, _ = agent.network(st)
            action = int(torch.argmax(probs).item())
        state, r, term, trunc, _ = env.step(action)
        total_r += r
        thetas.append(state[0])
        theta_dots.append(state[1])
        if term or trunc:
            break
    return {
        "length": len(thetas),
        "reward": total_r,
        "theta": np.array(thetas),
        "theta_dot": np.array(theta_dots),
    }


def rollout_random(env: MusclePoleEnvWithData, max_steps: int = 600, seed: int = 0) -> dict:
    """Равномерный случайный выбор действия из `env.action_space` на каждом шаге (baseline)."""
    rng = np.random.default_rng(seed)
    _env_reset(env, seed)
    thetas, theta_dots, forces = [], [], []
    total_r = 0.0
    n_act = int(env.action_space.n)
    for _ in range(max_steps):
        a = int(rng.integers(0, n_act))
        s, r, term, trunc, _ = env.step(a)
        total_r += r
        thetas.append(s[0])
        theta_dots.append(s[1])
        forces.append(env.episode_forces[-1] if env.episode_forces else 0.0)
        if term or trunc:
            break
    return {
        "length": len(thetas),
        "reward": total_r,
        "theta": np.array(thetas),
        "theta_dot": np.array(theta_dots),
        "force": np.array(forces),
    }


def compare_all(quick: bool):
    rc = RewardConfig(
        angle_scale=1.8,
        velocity_penalty_coef=0.0008,
        effort_penalty_coef=0.0004,
        survival_bonus=0.12,
        survival_deg=6.0,
        upright_bonus_per_step=0.015,
        termination_penalty=-2.0,
    )
    steps = 35_000 if quick else 120_000
    tag = "quick" if quick else "full"
    _, agent = train_ppo_tagged(total_steps=steps, reward_cfg=rc, include_integral=True, tag=tag)

    env = MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        include_theta_integral=True,
        reward_config=rc,
    )
    pid = DiscretePIDController()
    fuzz = FuzzyBalanceController()

    wpath = MODELS / f"ppo_{tag}.pth"
    if wpath.exists():
        agent.network.load_state_dict(torch.load(wpath, map_location="cpu"))

    seeds = list(range(8))
    rows = []
    for sd in seeds:
        rp = rollout_env(pid, env, max_steps=600, seed=sd)
        rf = rollout_env(fuzz, env, max_steps=600, seed=sd)
        rnn = rollout_ppo(agent, env, max_steps=600, seed=sd)
        rr = rollout_random(env, max_steps=600, seed=sd)
        rows.append((rp["length"], rf["length"], rnn["length"], rr["length"]))
    env.close()
    rows = np.array(rows, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(4)
    ax.bar(x, rows.mean(0), yerr=rows.std(0), capsize=5, color=["#4a90d9", "#e6a23c", "#5cb85c", "#888888"])
    ax.set_xticks(x)
    ax.set_xticklabels(["PID", "Нечёткий", "PPO", "Случайный"])
    ax.set_ylabel("Длина эпизода")
    ax.set_title("Сравнение регуляторов (среднее по 8 seed)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    pcmp = FIG / "07_compare_lengths.png"
    fig.savefig(pcmp, dpi=150)
    plt.close(fig)
    rows_len = []
    for i, sd in enumerate(seeds):
        rows_len.append(
            {
                "seed": int(sd),
                "pid_len": float(rows[i, 0]),
                "fuzzy_len": float(rows[i, 1]),
                "ppo_len": float(rows[i, 2]),
                "random_len": float(rows[i, 3]),
            }
        )
    _save_csv_rows("07_compare_lengths", ["seed", "pid_len", "fuzzy_len", "ppo_len", "random_len"], rows_len)

    env = MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        include_theta_integral=True,
        reward_config=rc,
    )
    sd = 3
    tp = rollout_env(pid, env, seed=sd)
    tf = rollout_env(fuzz, env, seed=sd)
    if wpath.exists():
        agent.network.load_state_dict(torch.load(wpath, map_location="cpu"))
    tn = rollout_ppo(agent, env, seed=sd)
    tr = rollout_random(env, max_steps=600, seed=sd)
    env.close()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.arange(len(tp["theta"])) * 0.02, np.degrees(tp["theta"]), label="PID")
    ax.plot(np.arange(len(tf["theta"])) * 0.02, np.degrees(tf["theta"]), label="Нечёткий")
    ax.plot(np.arange(len(tn["theta"])) * 0.02, np.degrees(tn["theta"]), label="PPO")
    ax.plot(np.arange(len(tr["theta"])) * 0.02, np.degrees(tr["theta"]), label="Случайный", color="#888888", ls="--")
    ax.set_xlabel("t, с")
    ax.set_ylabel("θ, °")
    ax.legend()
    ax.set_title(f"Сравнение θ (seed={sd})")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    ptr = FIG / "08_compare_theta_one_seed.png"
    fig.savefig(ptr, dpi=150)
    plt.close(fig)
    theta_rows = []
    max_len = max(len(tp["theta"]), len(tf["theta"]), len(tn["theta"]), len(tr["theta"]))
    for i in range(max_len):
        theta_rows.append(
            {
                "t_s": float(i * 0.02),
                "theta_pid_deg": float(np.degrees(tp["theta"][i])) if i < len(tp["theta"]) else "",
                "theta_fuzzy_deg": float(np.degrees(tf["theta"][i])) if i < len(tf["theta"]) else "",
                "theta_ppo_deg": float(np.degrees(tn["theta"][i])) if i < len(tn["theta"]) else "",
                "theta_random_deg": float(np.degrees(tr["theta"][i])) if i < len(tr["theta"]) else "",
            }
        )
    _save_csv_rows(
        "08_compare_theta_one_seed",
        ["t_s", "theta_pid_deg", "theta_fuzzy_deg", "theta_ppo_deg", "theta_random_deg"],
        theta_rows,
    )

    summary = {
        "mode": tag,
        "ppo_training_steps": int(steps),
        "mean_episode_length_pid": float(rows.mean(0)[0]),
        "mean_episode_length_fuzzy": float(rows.mean(0)[1]),
        "mean_episode_length_ppo": float(rows.mean(0)[2]),
        "mean_episode_length_random": float(rows.mean(0)[3]),
        "std_pid": float(rows.std(0)[0]),
        "std_fuzzy": float(rows.std(0)[1]),
        "std_ppo": float(rows.std(0)[2]),
        "std_random": float(rows.std(0)[3]),
        "n_seeds_compare": len(seeds),
    }
    (EXP_DIR / "results_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return pcmp, ptr, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="короткое обучение PPO")
    ap.add_argument("--calibration-bc-only", action="store_true", help="только 09b/09c калибровка B/C")
    args = ap.parse_args()

    if args.calibration_bc_only:
        plot_action_calibration_bc()
        print("Готово. Файлы:", FIG / "09b_action_to_force.png", FIG / "09c_action_to_force.png")
        return

    print("1/5 Мышца (open-loop)...")
    plot_muscle_open_loop()
    print("2/5 LIF...")
    plot_lif_spikes()
    print("3/5 Цепь в среде...")
    plot_chain_episode()
    print("3.2/5 Полные состояния (мышца/нейрон)...")
    plot_full_internal_states_episode()
    print("3.5/5 Калибровка действие->сила...")
    plot_action_currents_to_force()
    print("3.6/5 Калибровка B/C (09b, 09c)...")
    plot_action_calibration_bc()
    print("4/5 Классика PID/нечёткий...")
    _, _, m_pid, m_fz, m_rnd = eval_classic_and_plot()
    print("5/5 PPO + сравнение...")
    _, _, summary = compare_all(quick=args.quick)
    summary["classic_12seeds_mean_length_pid"] = m_pid
    summary["classic_12seeds_mean_length_fuzzy"] = m_fz
    summary["classic_12seeds_mean_length_random"] = m_rnd
    (EXP_DIR / "results_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Готово. Графики:", FIG)


if __name__ == "__main__":
    main()

