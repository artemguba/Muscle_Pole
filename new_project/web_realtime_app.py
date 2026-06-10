"""
Web realtime UI (Streamlit) for MusclePoleEnvWithData.

Run (from new_project/):
  streamlit run web_realtime_app.py

Features
  - Slider to control termination angle (deg) in realtime
  - Controls to inject current left/right/rest
  - Live plots: theta, force, u, spikes, currents
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import streamlit as st

from environment import DEFAULT_CURRENT_LEVELS, MusclePoleEnvWithData


@dataclass
class Buffers:
    t: List[float]
    theta_deg: List[float]
    force: List[float]
    u_left: List[float]
    u_right: List[float]
    sp_l: List[float]
    sp_r: List[float]
    I_l: List[float]
    I_r: List[float]


def _new_buffers() -> Buffers:
    return Buffers(t=[], theta_deg=[], force=[], u_left=[], u_right=[], sp_l=[], sp_r=[], I_l=[], I_r=[])


def _make_env(current_levels=DEFAULT_CURRENT_LEVELS, muscle_N=10_000, muscle_w=50.0) -> MusclePoleEnvWithData:
    env = MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        include_muscle_internal=True,
        include_neuron_state=True,
        current_levels=current_levels,
        action_layout="alternate",
        muscle_N=int(muscle_N),
        muscle_w=float(muscle_w),
    )
    try:
        env.reset(seed=7)
    except TypeError:
        env.reset()
    return env


def _action(alayout: str, levels_n: int, level_idx: int, mode: str) -> int:
    # alternate: 0..L-1 left, L..2L-1 right, 2L rest
    if alayout != "alternate":
        raise ValueError("web_realtime_app supports action_layout='alternate' only")
    rest = 2 * levels_n
    if mode == "left":
        return int(level_idx)
    if mode == "right":
        return int(levels_n + level_idx)
    return int(rest)


st.set_page_config(page_title="Muscle Pole — realtime", layout="wide")

st.title("Muscle Pole — realtime web UI")

with st.sidebar:
    st.header("Episode termination")
    theta_thr_deg = st.slider("Угол завершения эпизода (°)", min_value=5.0, max_value=60.0, value=24.0, step=1.0)
    st.caption("Это соответствует `env.theta_threshold_radians`.")

    st.header("Control")
    mode = st.radio("Куда подаём ток", options=["rest", "left", "right"], horizontal=True)
    level_idx = st.select_slider("Уровень тока", options=list(range(1, 6)), value=1) - 1
    I_sel = float(DEFAULT_CURRENT_LEVELS[int(level_idx)])
    st.write(f"Выбранный ток: **{I_sel:.0f} пА**")

    st.header("Muscle scaling")
    muscle_N = st.select_slider("muscle_N (масштаб силы)", options=[100, 1000, 10000, 100000], value=10000)
    muscle_w = st.select_slider("muscle_w (чувствительность)", options=[0.5, 5.0, 20.0, 50.0, 100.0, 200.0], value=50.0)

    st.header("Simulation")
    dt = 0.02
    speed = st.slider("Скорость (шагов/сек)", min_value=1, max_value=50, value=25, step=1)
    window_s = st.slider("Окно графиков (сек)", min_value=2, max_value=30, value=10, step=1)

    c1, c2 = st.columns(2)
    with c1:
        do_reset = st.button("Reset", use_container_width=True)
    with c2:
        do_clear = st.button("Clear plots", use_container_width=True)


if "env" not in st.session_state:
    st.session_state.env = _make_env(muscle_N=muscle_N, muscle_w=muscle_w)
    st.session_state.buffers = _new_buffers()
    st.session_state.t = 0.0
    st.session_state.last_cfg = {"muscle_N": muscle_N, "muscle_w": muscle_w}

env: MusclePoleEnvWithData = st.session_state.env

# recreate env if muscle scaling changed
if st.session_state.last_cfg.get("muscle_N") != muscle_N or st.session_state.last_cfg.get("muscle_w") != muscle_w:
    try:
        env.close()
    except Exception:
        pass
    st.session_state.env = _make_env(muscle_N=muscle_N, muscle_w=muscle_w)
    st.session_state.last_cfg = {"muscle_N": muscle_N, "muscle_w": muscle_w}
    env = st.session_state.env
    st.session_state.t = 0.0
    st.session_state.buffers = _new_buffers()

# apply termination threshold live
env.theta_threshold_radians = float(theta_thr_deg) * math.pi / 180.0

if do_reset:
    try:
        env.reset(seed=7)
    except TypeError:
        env.reset()
    st.session_state.t = 0.0

if do_clear:
    st.session_state.buffers = _new_buffers()

buf: Buffers = st.session_state.buffers

# step once per rerun; autorefresh will drive realtime
act = _action(env.action_layout, len(env.current_levels), int(level_idx), mode)
obs, reward, terminated, truncated, _ = env.step(int(act))
row = env.episode_data[-1]

buf.t.append(float(st.session_state.t))
buf.theta_deg.append(float(np.degrees(row["theta"])))
buf.force.append(float(row["force"]))
buf.u_left.append(float(row["u_left"]))
buf.u_right.append(float(row["u_right"]))
buf.sp_l.append(float(env.lif1.n_spikes_last_step))
buf.sp_r.append(float(env.lif2.n_spikes_last_step))
buf.I_l.append(float(row["I_left"]))
buf.I_r.append(float(row["I_right"]))
st.session_state.t += dt

if terminated or truncated:
    try:
        env.reset(seed=7)
    except TypeError:
        env.reset()
    st.session_state.t = 0.0

# crop to window
t_now = buf.t[-1]
t_min = max(0.0, t_now - float(window_s))
keep = [i for i, tt in enumerate(buf.t) if tt >= t_min]
if keep:
    i0 = keep[0]
    for k in buf.__dataclass_fields__.keys():
        v = getattr(buf, k)
        setattr(buf, k, v[i0:])

colA, colB = st.columns([1, 1])
with colA:
    st.subheader("State")
    st.write(
        {
            "theta_deg": buf.theta_deg[-1],
            "force": buf.force[-1],
            "I_left": buf.I_l[-1],
            "I_right": buf.I_r[-1],
            "u_left": buf.u_left[-1],
            "u_right": buf.u_right[-1],
            "spikes_L": buf.sp_l[-1],
            "spikes_R": buf.sp_r[-1],
            "terminated": bool(terminated),
        }
    )

with colB:
    st.subheader("Plots")
    x = np.asarray(buf.t, dtype=float)
    st.line_chart(
        {
            "theta_deg": np.asarray(buf.theta_deg),
            "force": np.asarray(buf.force),
        },
        x=x,
        height=240,
    )
    st.line_chart(
        {
            "u_left": np.asarray(buf.u_left),
            "u_right": np.asarray(buf.u_right),
        },
        x=x,
        height=200,
    )
    st.line_chart(
        {
            "spikes_L": np.asarray(buf.sp_l),
            "spikes_R": np.asarray(buf.sp_r),
        },
        x=x,
        height=180,
    )
    st.line_chart(
        {
            "I_left": np.asarray(buf.I_l),
            "I_right": np.asarray(buf.I_r),
        },
        x=x,
        height=180,
    )

# drive realtime updates
time.sleep(max(0.0, 1.0 / float(speed)))
st.rerun()

