"""
Realtime app: keyboard-controlled current injection + live plots.

Run (from new_project/):
  python realtime_app.py

Controls
  - Left / Right arrows: apply current to left / right LIF
  - Space: rest (no current)
  - Slider: set current amplitude (pA)
  - Slider: muscle force scale (N)
  - Slider: muscle responsiveness (w)
  - [ / ]: N ×10 (also moves N slider)
  - - / =: w ×2 (also moves w slider)
  - R: reset episode
  - Esc / Q: quit

Notes
  - Uses pygame for window + input + plotting (no external GUI toolkit).
  - One simulation step per frame (dt = env.tau = 0.02 s, ~50 Hz).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Deque, List, Tuple

from collections import deque

import numpy as np

from environment import DEFAULT_CURRENT_LEVELS, MusclePoleEnvWithData


@dataclass
class PlotSeries:
    name: str
    color: Tuple[int, int, int]
    ylim: Tuple[float, float] | None = None


@dataclass
class Slider:
    label: str
    rect: Tuple[int, int, int, int]
    vmin: float
    vmax: float
    value: float
    step: float = 1.0
    value_fmt: str = "{:.0f}"
    dragging: bool = False

    def set_value(self, v: float) -> None:
        v = float(v)
        v = _clamp(v, self.vmin, self.vmax)
        if self.step > 0:
            v = round(v / self.step) * self.step
        self.value = float(_clamp(v, self.vmin, self.vmax))

    def handle_event(self, event) -> bool:
        """Return True if value changed."""
        import pygame

        x, y, w, h = self.rect
        changed = False

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mx, my = event.pos
            if x <= mx <= x + w and y <= my <= y + h:
                self.dragging = True
                changed = self._set_from_mouse(mx) or changed
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            mx, _my = event.pos
            changed = self._set_from_mouse(mx) or changed

        return changed

    def _set_from_mouse(self, mx: int) -> bool:
        x, _y, w, _h = self.rect
        u = (mx - x) / float(max(1, w))
        v = self.vmin + _clamp(u, 0.0, 1.0) * (self.vmax - self.vmin)
        old = self.value
        self.set_value(v)
        return abs(self.value - old) > 1e-12

    def draw(self, screen, font) -> None:
        import pygame

        x, y, w, h = self.rect
        # background
        pygame.draw.rect(screen, (250, 250, 250), self.rect)
        pygame.draw.rect(screen, (200, 200, 200), self.rect, 1)

        # track
        track_y = y + h // 2
        pygame.draw.line(screen, (120, 120, 120), (x + 10, track_y), (x + w - 10, track_y), 3)

        # knob
        u = (self.value - self.vmin) / (self.vmax - self.vmin) if self.vmax != self.vmin else 0.0
        kx = x + 10 + int(_clamp(u, 0.0, 1.0) * (w - 20))
        pygame.draw.circle(screen, (60, 120, 255), (kx, track_y), 9)
        pygame.draw.circle(screen, (30, 60, 140), (kx, track_y), 9, 2)

        # label
        unit = "°" if "angle" in self.label.lower() else ""
        txt = font.render(f"{self.label}: {self.value_fmt.format(self.value)}{unit}", True, (20, 20, 20))
        screen.blit(txt, (x + 8, y + 6))


def _clamp(x: float, lo: float, hi: float) -> float:
    return float(min(hi, max(lo, x)))


def _to_screen(points, rect, x_min, x_max, y_min, y_max):
    """Map (x,y) points to pygame pixel coords inside rect."""
    x0, y0, w, h = rect
    out = []
    dx = (x_max - x_min) if (x_max - x_min) != 0 else 1.0
    dy = (y_max - y_min) if (y_max - y_min) != 0 else 1.0
    for x, y in points:
        u = (x - x_min) / dx
        v = (y - y_min) / dy
        px = x0 + int(u * w)
        py = y0 + int((1.0 - v) * h)
        out.append((px, py))
    return out


def _draw_axes(screen, rect, label: str, fg=(40, 40, 40), bg=(250, 250, 250)):
    import pygame

    x, y, w, h = rect
    pygame.draw.rect(screen, bg, rect)
    pygame.draw.rect(screen, (200, 200, 200), rect, 1)
    font = pygame.font.SysFont("consolas", 14)
    txt = font.render(label, True, fg)
    screen.blit(txt, (x + 6, y + 4))


def _draw_timeseries(
    screen,
    rect,
    t_buf: Deque[float],
    y_buf: Deque[float],
    series: PlotSeries,
    window_s: float,
):
    import pygame

    if len(t_buf) < 2:
        _draw_axes(screen, rect, series.name)
        return

    t_now = t_buf[-1]
    t_min = max(t_buf[0], t_now - window_s)
    t_max = t_now

    # slice indices for visible window
    ts = np.asarray(t_buf, dtype=float)
    ys = np.asarray(y_buf, dtype=float)
    mask = ts >= t_min
    ts = ts[mask]
    ys = ys[mask]
    if len(ts) < 2:
        _draw_axes(screen, rect, series.name)
        return

    if series.ylim is not None:
        y_min, y_max = series.ylim
    else:
        y_min = float(np.percentile(ys, 1))
        y_max = float(np.percentile(ys, 99))
        if abs(y_max - y_min) < 1e-9:
            y_min -= 1.0
            y_max += 1.0
        pad = 0.08 * (y_max - y_min)
        y_min -= pad
        y_max += pad

    _draw_axes(screen, rect, f"{series.name}  [{y_min:.2f}, {y_max:.2f}]")
    pts = list(zip(ts, ys))
    pix = _to_screen(pts, rect, t_min, t_max, y_min, y_max)
    pygame.draw.lines(screen, series.color, False, pix, 2)


@dataclass
class EpisodeLengthStats:
    """Статистика длительности эпизодов (как при обучении PPO)."""

    maxlen: int = 500
    lengths: Deque[int] = field(default_factory=lambda: deque(maxlen=500))
    returns: Deque[float] = field(default_factory=lambda: deque(maxlen=500))
    ep_steps: int = 0
    ep_return: float = 0.0

    def on_step(self, reward: float) -> None:
        self.ep_steps += 1
        self.ep_return += float(reward)

    def on_episode_end(self) -> None:
        if self.ep_steps <= 0:
            return
        self.lengths.append(int(self.ep_steps))
        self.returns.append(float(self.ep_return))
        self.ep_steps = 0
        self.ep_return = 0.0

    def clear(self) -> None:
        self.lengths.clear()
        self.returns.clear()
        self.ep_steps = 0
        self.ep_return = 0.0

    def table_rows(self) -> List[Tuple[str, str]]:
        if not self.lengths:
            return [
                ("Эпизодов", "0"),
                ("Текущий (шаг)", str(self.ep_steps)),
                ("Средняя длина", "—"),
                ("σ", "—"),
                ("Мин / макс", "—"),
                ("Среднее (25)", "—"),
                ("Лучший (макс)", "—"),
            ]
        arr = np.asarray(self.lengths, dtype=float)
        last_n = arr[-25:] if len(arr) >= 1 else arr
        return [
            ("Эпизодов", str(len(arr))),
            ("Текущий (шаг)", str(self.ep_steps)),
            ("Последний", f"{int(arr[-1])}"),
            ("Средняя длина", f"{float(np.mean(arr)):.1f}"),
            ("σ", f"{float(np.std(arr)):.1f}"),
            ("Мин / макс", f"{int(np.min(arr))} / {int(np.max(arr))}"),
            ("Среднее (25)", f"{float(np.mean(last_n)):.1f}"),
            ("Лучший (макс)", f"{int(np.max(arr))}"),
        ]


def _draw_stats_table(screen, rect, title: str, rows: List[Tuple[str, str]], font_title, font_cell) -> None:
    import pygame

    x, y, w, h = rect
    pygame.draw.rect(screen, (252, 252, 252), rect)
    pygame.draw.rect(screen, (190, 190, 190), rect, 1)
    screen.blit(font_title.render(title, True, (30, 30, 30)), (x + 8, y + 6))

    col1_x = x + 10
    col2_x = x + w - 10
    row_y = y + 28
    row_h = 18
    for label, val in rows:
        screen.blit(font_cell.render(label, True, (70, 70, 70)), (col1_x, row_y))
        val_surf = font_cell.render(val, True, (10, 10, 10))
        screen.blit(val_surf, (col2_x - val_surf.get_width(), row_y))
        row_y += row_h


def _draw_pole(screen, rect, theta_rad: float, force: float):
    """Simple pole visualization."""
    import pygame

    x, y, w, h = rect
    pygame.draw.rect(screen, (255, 255, 255), rect)
    pygame.draw.rect(screen, (200, 200, 200), rect, 1)

    cx = x + w // 2
    cy = y + int(h * 0.85)
    L = int(min(w, h) * 0.38)

    end_x = cx + int(L * math.sin(theta_rad))
    end_y = cy - int(L * math.cos(theta_rad))
    pygame.draw.line(screen, (0, 0, 0), (cx, cy), (end_x, end_y), 6)
    pygame.draw.circle(screen, (180, 0, 0), (cx, cy), 8)

    # force arrow at pole tip
    fs = _clamp(force, -40.0, 40.0)
    dx = int(fs * 3.0)
    col = (40, 90, 255) if dx >= 0 else (255, 70, 70)
    pygame.draw.line(screen, col, (end_x, end_y), (end_x + dx, end_y), 3)


def run():
    try:
        import pygame
    except ImportError as e:
        raise SystemExit(
            "pygame is required for realtime_app.py.\n"
            "Install: pip install pygame\n"
        ) from e

    pygame.init()
    pygame.display.set_caption("Muscle Pole — realtime control")

    W, H = 1280, 860
    screen = pygame.display.set_mode((W, H))
    clock = pygame.time.Clock()

    muscle_N = 10_000
    muscle_w = 50.0

    def make_env() -> MusclePoleEnvWithData:
        e = MusclePoleEnvWithData(
            render_mode=None,
            include_muscle_state=True,
            include_muscle_internal=True,
            include_neuron_state=True,
            current_levels=DEFAULT_CURRENT_LEVELS,
            action_layout="alternate",
            muscle_N=muscle_N,
            muscle_w=muscle_w,
        )
        try:
            e.reset(seed=7)
        except TypeError:
            e.reset()
        return e

    env = make_env()

    # time series buffers
    window_s = 10.0
    buf_max = int(window_s / env.tau) + 5
    t_buf: Deque[float] = deque(maxlen=buf_max)
    theta_buf: Deque[float] = deque(maxlen=buf_max)
    force_buf: Deque[float] = deque(maxlen=buf_max)
    uL_buf: Deque[float] = deque(maxlen=buf_max)
    uR_buf: Deque[float] = deque(maxlen=buf_max)
    spL_buf: Deque[float] = deque(maxlen=buf_max)
    spR_buf: Deque[float] = deque(maxlen=buf_max)
    I_L_buf: Deque[float] = deque(maxlen=buf_max)
    I_R_buf: Deque[float] = deque(maxlen=buf_max)

    # control state
    level_idx = 0  # 0..4 -> DEFAULT_CURRENT_LEVELS
    hold_left = False
    hold_right = False

    font = pygame.font.SysFont("consolas", 16)
    font_small = pygame.font.SysFont("consolas", 13)
    font_table_title = pygame.font.SysFont("consolas", 14, bold=True)

    ep_stats = EpisodeLengthStats(maxlen=500)

    def current_level() -> float:
        return float(env.current_levels[int(level_idx)])

    def action_for_controls() -> int:
        # alternate: 0..L-1 left, L..2L-1 right, 2L rest
        L = len(env.current_levels)
        rest = 2 * L
        if hold_left and not hold_right:
            return int(level_idx)
        if hold_right and not hold_left:
            return int(L + level_idx)
        return int(rest)

    # layout
    pad = 10
    pole_rect = (pad, pad, 420, 420)
    slider_h = 42
    slider_gap = 6
    y0 = pad + pole_rect[3] + 56

    def _slider_row(i: int) -> Tuple[int, int, int, int]:
        return (pad, y0 + i * (slider_h + slider_gap), pole_rect[2], slider_h)

    term_slider = Slider(
        label="Episode end angle",
        rect=_slider_row(0),
        vmin=5.0,
        vmax=60.0,
        value=24.0,
        step=1.0,
        value_fmt="{:.0f}",
    )
    current_slider = Slider(
        label="Current amplitude (pA)",
        rect=_slider_row(1),
        vmin=0.0,
        vmax=500.0,
        value=220.0,
        step=10.0,
        value_fmt="{:.0f}",
    )
    muscleN_slider = Slider(
        label="Muscle force scale (N)",
        rect=_slider_row(2),
        vmin=100.0,
        vmax=100_000.0,
        value=float(muscle_N),
        step=500.0,
        value_fmt="{:.0f}",
    )
    musclew_slider = Slider(
        label="Muscle responsiveness (w)",
        rect=_slider_row(3),
        vmin=0.5,
        vmax=200.0,
        value=muscle_w,
        step=0.5,
        value_fmt="{:.1f}",
    )
    stats_rect = (
        pad,
        _slider_row(3)[1] + slider_h + slider_gap + 4,
        pole_rect[2],
        H - (_slider_row(3)[1] + slider_h + slider_gap + 4) - pad,
    )
    # right side plots (2 columns x 4 rows)
    plot_x = pole_rect[0] + pole_rect[2] + pad
    plot_w = W - plot_x - pad
    col_w = (plot_w - pad) // 2
    row_h = (H - 2 * pad - 3 * pad) // 4

    def plot_rect(r: int, c: int):
        x = plot_x + c * (col_w + pad)
        y = pad + r * (row_h + pad)
        return (x, y, col_w, row_h)

    series_specs = [
        ("θ (deg)", theta_buf, PlotSeries("θ (deg)", (140, 0, 180), ylim=(-30, 30)), plot_rect(0, 0)),
        ("F_net (N)", force_buf, PlotSeries("F_net (N)", (0, 0, 0), ylim=(-60, 60)), plot_rect(0, 1)),
        ("u_left (V)", uL_buf, PlotSeries("u_left (V)", (220, 30, 30), ylim=(-0.5, 5.5)), plot_rect(1, 0)),
        ("u_right (V)", uR_buf, PlotSeries("u_right (V)", (30, 60, 220), ylim=(-0.5, 5.5)), plot_rect(1, 1)),
        ("spikes_L / step", spL_buf, PlotSeries("spikes_L / step", (255, 140, 0), ylim=(-0.2, 6.2)), plot_rect(2, 0)),
        ("spikes_R / step", spR_buf, PlotSeries("spikes_R / step", (0, 200, 120), ylim=(-0.2, 6.2)), plot_rect(2, 1)),
        ("I_left (pA)", I_L_buf, PlotSeries("I_left (pA)", (40, 80, 255), ylim=(-10, 510)), plot_rect(3, 0)),
        ("I_right (pA)", I_R_buf, PlotSeries("I_right (pA)", (255, 120, 40), ylim=(-10, 510)), plot_rect(3, 1)),
    ]

    t = 0.0
    running = True
    while running:
        # events
        for event in pygame.event.get():
            # slider first (mouse-driven)
            if term_slider.handle_event(event):
                # applied below each frame as well; update immediately for responsiveness
                env.theta_threshold_radians = float(term_slider.value) * math.pi / 180.0
            current_slider.handle_event(event)
            if muscleN_slider.handle_event(event):
                muscle_N = int(muscleN_slider.value)
            if musclew_slider.handle_event(event):
                muscle_w = float(musclew_slider.value)

            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_LEFT:
                    hold_left = True
                elif event.key == pygame.K_RIGHT:
                    hold_right = True
                elif event.key == pygame.K_SPACE:
                    hold_left = False
                    hold_right = False
                elif event.key == pygame.K_r:
                    ep_stats.on_episode_end()
                    try:
                        env.reset(seed=7)
                    except TypeError:
                        env.reset()
                    t = 0.0
                    for b in (t_buf, theta_buf, force_buf, uL_buf, uR_buf, spL_buf, spR_buf, I_L_buf, I_R_buf):
                        b.clear()
                elif event.key == pygame.K_c:
                    ep_stats.clear()
                elif event.key == pygame.K_COMMA:  # ,
                    term_slider.set_value(term_slider.value - term_slider.step)
                elif event.key == pygame.K_PERIOD:  # .
                    term_slider.set_value(term_slider.value + term_slider.step)
                elif event.key == pygame.K_LEFTBRACKET:  # [
                    muscleN_slider.set_value(max(muscleN_slider.vmin, muscleN_slider.value / 10.0))
                    muscle_N = int(muscleN_slider.value)
                elif event.key == pygame.K_RIGHTBRACKET:  # ]
                    muscleN_slider.set_value(min(muscleN_slider.vmax, muscleN_slider.value * 10.0))
                    muscle_N = int(muscleN_slider.value)
                elif event.key == pygame.K_MINUS:  # -
                    musclew_slider.set_value(max(musclew_slider.vmin, musclew_slider.value / 2.0))
                    muscle_w = float(musclew_slider.value)
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):  # =
                    musclew_slider.set_value(min(musclew_slider.vmax, musclew_slider.value * 2.0))
                    muscle_w = float(musclew_slider.value)
                elif pygame.K_1 <= event.key <= pygame.K_5:
                    # keep for backward compatibility: map to 80..450 pA
                    level_idx = int(event.key - pygame.K_1)
                    current_slider.set_value(current_level())
            elif event.type == pygame.KEYUP:
                if event.key == pygame.K_LEFT:
                    hold_left = False
                elif event.key == pygame.K_RIGHT:
                    hold_right = False

        # apply termination threshold live
        env.theta_threshold_radians = float(term_slider.value) * math.pi / 180.0

        # sync from sliders (in case value changed without event)
        muscle_N = int(muscleN_slider.value)
        muscle_w = float(musclew_slider.value)
        env.muscle_left.set_strength(N=muscle_N, w=muscle_w)
        env.muscle_right.set_strength(N=muscle_N, w=muscle_w)

        # step simulation
        I = float(current_slider.value)
        I_left = I if hold_left else 0.0
        I_right = I if hold_right else 0.0
        obs, reward, terminated, truncated, _info = env.step_with_currents(I_left, I_right)
        ep_stats.on_step(reward)

        row = env.episode_data[-1]
        theta_deg = float(np.degrees(row["theta"]))
        force = float(row["force"])

        t_buf.append(t)
        theta_buf.append(theta_deg)
        force_buf.append(force)
        uL_buf.append(float(row["u_left"]))
        uR_buf.append(float(row["u_right"]))
        spL_buf.append(float(env.lif1.n_spikes_last_step))
        spR_buf.append(float(env.lif2.n_spikes_last_step))
        I_L_buf.append(float(row["I_left"]))
        I_R_buf.append(float(row["I_right"]))

        t += float(env.tau)

        if terminated or truncated:
            ep_stats.on_episode_end()
            try:
                env.reset(seed=7)
            except TypeError:
                env.reset()
            t = 0.0
            for b in (t_buf, theta_buf, force_buf, uL_buf, uR_buf, spL_buf, spR_buf, I_L_buf, I_R_buf):
                b.clear()

        # draw
        screen.fill((245, 245, 245))
        _draw_pole(screen, pole_rect, float(row["theta"]), force)

        # status text
        status = (
            f"I={I:.0f} pA | "
            f"Left={'ON' if hold_left else 'off'} Right={'ON' if hold_right else 'off'} | "
            f"muscle_N={muscle_N} muscle_w={muscle_w:.2f} | "
            f"end@{term_slider.value:.0f}° | theta={theta_deg:.1f} deg | F={force:.2f} N"
        )
        screen.blit(font.render(status, True, (20, 20, 20)), (pole_rect[0] + 8, pole_rect[1] + pole_rect[3] + 8))
        hint = "Keys: ←/→ current | SPACE rest | ,/. angle | [/] N | -/= w | R reset | C clear stats | Q quit"
        screen.blit(font.render(hint, True, (60, 60, 60)), (pole_rect[0] + 8, pole_rect[1] + pole_rect[3] + 30))
        term_slider.draw(screen, font)
        current_slider.draw(screen, font)
        muscleN_slider.draw(screen, font)
        musclew_slider.draw(screen, font)
        _draw_stats_table(
            screen,
            stats_rect,
            "Длина эпизода (шаги) — как при обучении",
            ep_stats.table_rows(),
            font_table_title,
            font_small,
        )

        for _name, buf, spec, rect in series_specs:
            _draw_timeseries(screen, rect, t_buf, buf, spec, window_s=window_s)

        pygame.display.flip()
        clock.tick(int(round(1.0 / env.tau)))  # ~50 fps

    env.close()
    pygame.quit()


if __name__ == "__main__":
    run()

