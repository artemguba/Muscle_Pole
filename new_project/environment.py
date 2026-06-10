import math
from dataclasses import dataclass
from typing import Optional, Tuple

import gym
import numpy as np
from gym import spaces

from models import SimpleAdaptedMuscle


@dataclass
class RewardConfig:
    """Параметры награды (удобно варьировать под RL)."""

    angle_scale: float = 2.0
    velocity_penalty_coef: float = 0.001
    effort_penalty_coef: float = 0.001
    survival_bonus: float = 0.1
    survival_deg: float = 5.0
    upright_bonus_per_step: float = 0.0
    termination_penalty: float = 0.0
    # Бонус ∝ sqrt(шагов без падения) — смещает оптимум RL к более длинным эпизодам (MusclePoleEnvWithData)
    progress_bonus_coef: float = 0.0
    # Множитель итоговой награды за шаг (1.0 = без изменений; 2.0 ≈ удвоение потолка при θ≈0)
    reward_scale: float = 1.0
    # Награда/штрафы относительно (θ, θ̇) в момент reset, а не абсолютного нуля
    center_on_reset: bool = False
    # Доп. штраф k·(Δθ/θ_thr)² + k·(Δθ̇/ω_max)² — тянет к точке reset
    origin_drift_penalty_coef: float = 0.0
    origin_velocity_drift_coef: float = 0.0
    # upright_bonus только если |Δθ| < upright_bonus_max_deg
    upright_bonus_max_deg: float = 360.0


DEFAULT_CURRENT_LEVELS = (80.0, 140.0, 220.0, 320.0, 450.0)

# Прямоугольный сигнал u(t) после каждого спайка LIF
U_PULSE_AMPLITUDE_V = 5.0
U_PULSE_DURATION_MS = 3.0


def advance_lif_muscle_channel(
    lif,
    muscle,
    I_pA: float,
    pulse_ms: float,
    t_start_ms: float,
    dt_ms: float,
    u_amplitude_v: float = U_PULSE_AMPLITUDE_V,
    u_duration_ms: float = U_PULSE_DURATION_MS,
) -> tuple[float, float, int]:
    """
    Субшаговая цепочка LIF → прямоугольный u(t) → мышца.
    При спайке: u = u_amplitude_v на u_duration_ms; иначе u = 0.
    """
    h = lif.dt_sub_ms
    dt_rem = float(dt_ms)
    t_elapsed = 0.0
    n_spikes = 0
    u_last = 0.0

    while dt_rem > 1e-9:
        hs = min(h, dt_rem)
        if lif.integrate_substep(hs, I_pA, t_start_ms + t_elapsed):
            n_spikes += 1
            pulse_ms = u_duration_ms
        else:
            pulse_ms = max(0.0, pulse_ms - hs)

        u_last = u_amplitude_v if pulse_ms > 0 else 0.0
        muscle.step(dt=hs / 1000.0, u=u_last)
        dt_rem -= hs
        t_elapsed += hs

    return pulse_ms, u_last, n_spikes
# Вариант B: больше ступеней тока (равномерно по диапазону)
NINE_CURRENT_LEVELS = tuple(50.0 + i * 50.0 for i in range(9))  # 50..450 пА


class MusclePoleEnv(gym.Env):
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 50,
    }

    def __init__(
        self,
        render_mode: Optional[str] = None,
        muscle_parameter_set: str = "set1",
        muscle_N: int = 100,
        muscle_w: float = 0.5,
        include_muscle_state: bool = True,
        include_muscle_internal: bool = False,
        include_neuron_state: bool = False,
        include_theta_integral: bool = False,
        reward_config: Optional[RewardConfig] = None,
        current_levels: Tuple[float, ...] = DEFAULT_CURRENT_LEVELS,
        action_layout: str = "alternate",
        grid_side: int = 3,
        theta_threshold_deg: float = 24.0,
    ):
        self.gravity = 9.8
        self.masspole = 0.1
        self.length = 0.5
        self.total_length = 2 * self.length
        self.tau = 0.02
        
        self.theta_threshold_radians = float(theta_threshold_deg) * math.pi / 180.0
        self.max_angular_velocity = 15.0
        
        self.current_levels = tuple(float(x) for x in current_levels)
        if len(self.current_levels) < 2:
            raise ValueError("current_levels must have at least 2 levels")
        self.action_layout = str(action_layout)
        # alternate: 0..L-1 левый, L..2L-1 правый, 2L — покой
        # grid: пары (i,j) по сетке G×G из первых G уровней, G*G — покой
        self._levels_n = len(self.current_levels)
        self._grid_g = int(min(max(2, grid_side), self._levels_n))
        if self.action_layout == "alternate":
            self.action_space = spaces.Discrete(2 * self._levels_n + 1)
        elif self.action_layout == "grid":
            self.action_space = spaces.Discrete(self._grid_g * self._grid_g + 1)
        else:
            raise ValueError("action_layout must be 'alternate' or 'grid'")

        self.include_muscle_state = include_muscle_state
        self.include_muscle_internal = include_muscle_internal
        self.include_neuron_state = include_neuron_state
        self.include_theta_integral = include_theta_integral
        self.reward_config = reward_config or RewardConfig()

        high_list = [
            self.theta_threshold_radians * 2,
            self.max_angular_velocity,
        ]
        if include_muscle_state:
            # минимум: активации двух мышц
            high_list.extend([1.0, 1.0])
        if include_muscle_internal:
            # для каждой мышцы: Cn, F, x (activation уже есть)
            # границы выбраны заведомо широкими, чтобы Box был ограничен
            high_list.extend([5.0, 250.0, 1.0])  # left
            high_list.extend([5.0, 250.0, 1.0])  # right
        if include_neuron_state:
            # 2 нейрона × 8 значений из get_observable_state()
            # V, spike, t_ref, activation, I, V_prev, spike_count, last_spike_time
            for _ in range(2):
                high_list.extend([120.0, 1.0, 10.0, 1.0, 600.0, 120.0, 5000.0, 1_000_000.0])
        if include_theta_integral:
            high_list.append(5.0)
        high = np.array(high_list, dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)
        self.render_mode = render_mode
        
        self.screen = None
        self.clock = None
        self.isopen = True
        self.state = None
        
        # Мышцы (масштаб усилия N и чувствительность w можно настраивать)
        self.muscle_N = int(muscle_N)
        self.muscle_w = float(muscle_w)
        self.muscle_left = SimpleAdaptedMuscle(parameter_set=muscle_parameter_set, N=self.muscle_N, w=self.muscle_w)
        self.muscle_right = SimpleAdaptedMuscle(parameter_set=muscle_parameter_set, N=self.muscle_N, w=self.muscle_w)
        
        self.episode_forces = []
        self.episode_angles = []
        self.steps_without_falling = 0
        self.theta_integral = 0.0
        self._reward_theta_ref = 0.0
        self._reward_theta_dot_ref = 0.0

    def _reward_angle_error(self, theta: float) -> float:
        if self.reward_config.center_on_reset:
            return float(theta) - float(self._reward_theta_ref)
        return float(theta)

    def _reward_velocity_error(self, theta_dot: float) -> float:
        if self.reward_config.center_on_reset:
            return float(theta_dot) - float(self._reward_theta_dot_ref)
        return float(theta_dot)

    def _origin_drift_penalty(self, d_theta: float, d_theta_dot: float) -> float:
        rc = self.reward_config
        pen = 0.0
        if rc.origin_drift_penalty_coef > 0.0:
            x = 2.0 * d_theta / self.theta_threshold_radians
            pen += float(rc.origin_drift_penalty_coef) * (x * x)
        if rc.origin_velocity_drift_coef > 0.0:
            y = d_theta_dot / self.max_angular_velocity
            pen += float(rc.origin_velocity_drift_coef) * (y * y)
        return pen

    def _upright_step_bonus(self, terminated: bool, d_theta: float) -> float:
        if terminated:
            return 0.0
        rc = self.reward_config
        if abs(d_theta) > math.radians(rc.upright_bonus_max_deg):
            return 0.0
        return float(rc.upright_bonus_per_step)

    def _build_state(self, theta: float, theta_dot: float) -> np.ndarray:
        parts = [float(theta), float(theta_dot)]
        if self.include_muscle_state:
            parts.extend(
                [
                    float(np.real(self.muscle_left.activation)),
                    float(np.real(self.muscle_right.activation)),
                ]
            )
        if self.include_muscle_internal:
            parts.extend(
                [
                    float(np.real(self.muscle_left.Cn)),
                    float(np.real(self.muscle_left.F)),
                    float(np.real(self.muscle_left.x)),
                    float(np.real(self.muscle_right.Cn)),
                    float(np.real(self.muscle_right.F)),
                    float(np.real(self.muscle_right.x)),
                ]
            )
        if self.include_neuron_state:
            # В базовой среде нейронов нет — заполняем нулями.
            # В MusclePoleEnvWithData эти значения будут перезаписаны в override.
            parts.extend([0.0] * (2 * 8))
        if self.include_theta_integral:
            parts.append(float(np.clip(self.theta_integral, -5.0, 5.0)))
        return np.array(parts, dtype=np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        action = int(action)  # ✅ Гарантируем int
        assert self.action_space.contains(action), f"Invalid action {action}"
        
        theta, theta_dot = float(self.state[0]), float(self.state[1])

        # Базовая среда оставлена «мышца управляется напрямую» для простых тестов.
        # Для полноценной цепи «ток→LIF→мышца→стержень» используйте MusclePoleEnvWithData.
        # Здесь интерпретируем action как «уровень команды» 0..10 и переводим к u∈[0,1].
        I_left, I_right = self.action_to_currents(action)
        # Нормировка 0..1 (по максимуму уровней)
        Imax = max(self.current_levels)
        u_left = float(np.clip(I_left / Imax, 0.0, 1.0))
        u_right = float(np.clip(I_right / Imax, 0.0, 1.0))
        fl = self.muscle_left.step(dt=self.tau, u=u_left)
        fr = self.muscle_right.step(dt=self.tau, u=u_right)
        force = float(fr - fl)
        
        self.episode_forces.append(force)
        self.episode_angles.append(theta)
        
        # Физика маятника
        sintheta = math.sin(theta)
        costheta = math.cos(theta)
        I = (1/3) * self.masspole * (self.total_length)**2
        
        torque_gravity = self.masspole * self.gravity * self.length * sintheta
        torque_force = force * self.total_length * costheta
        total_torque = torque_gravity + torque_force
        
        thetaacc = total_torque / I
        theta_dot += thetaacc * self.tau
        theta += theta_dot * self.tau
        theta_dot = np.clip(theta_dot, -self.max_angular_velocity, self.max_angular_velocity)
        
        self.theta_integral += theta * self.tau
        self.theta_integral = float(np.clip(self.theta_integral, -10.0, 10.0))

        self.state = self._build_state(theta, theta_dot)
        
        terminated = abs(theta) > self.theta_threshold_radians
        
        rc = self.reward_config
        d_theta = self._reward_angle_error(theta)
        d_theta_dot = self._reward_velocity_error(theta_dot)
        angle_reward = np.exp(
            -rc.angle_scale * (2 * d_theta / self.theta_threshold_radians) ** 2
        )
        velocity_penalty = rc.velocity_penalty_coef * (d_theta_dot / self.max_angular_velocity) ** 2
        effort_penalty = rc.effort_penalty_coef * abs(force)
        survival_bonus = (
            rc.survival_bonus
            if abs(d_theta) < math.radians(rc.survival_deg)
            else 0.0
        )
        drift_penalty = self._origin_drift_penalty(d_theta, d_theta_dot)
        upright_step = self._upright_step_bonus(terminated, d_theta)
        reward = (
            angle_reward
            - velocity_penalty
            - effort_penalty
            - drift_penalty
            + survival_bonus
            + upright_step
        )
        if terminated:
            reward += rc.termination_penalty
        reward = float(reward) * float(rc.reward_scale)
        
        # ✅ Отслеживание шагов без падения
        if not terminated:
            self.steps_without_falling += 1
        
        if self.render_mode == "human":
            self.render()
        
        return self.state, reward, terminated, False, {}

    def reset(self, **kwargs) -> np.ndarray:
        super().reset(**kwargs)
        # ✅ ИСПРАВЛЕНИЕ 5: Меньший начальный разброс
        low, high = -0.01, 0.01
        theta = self.np_random.uniform(low=low, high=high)
        theta_dot = self.np_random.uniform(low=low/2, high=high/2)
        
        self.muscle_left.reset()
        self.muscle_right.reset()
        self.theta_integral = 0.0
        
        self.state = self._build_state(theta, theta_dot)
        self._reward_theta_ref = float(theta)
        self._reward_theta_dot_ref = float(theta_dot)
        
        self.episode_forces = []
        self.episode_angles = []
        self.steps_without_falling = 0
        
        if self.render_mode == "human":
            self.render()
        
        return self.state

    def action_to_currents(self, action: int) -> Tuple[float, float]:
        """
        alternate: 0..L-1 левый, L..2L-1 правый, 2L покой.
        grid: индекс i*G+j для i,j in 0..G-1, G*G покой (оба тока могут быть ненулевыми).
        """
        a = int(action)
        if self.action_layout == "alternate":
            rest = 2 * self._levels_n
            if a == rest:
                return 0.0, 0.0
            if a < 0 or a >= rest:
                raise ValueError(f"action must be 0..{rest}, got {a}")
            if a < self._levels_n:
                return self.current_levels[a], 0.0
            return 0.0, self.current_levels[a - self._levels_n]
        # grid
        G = self._grid_g
        rest = G * G
        if a == rest:
            return 0.0, 0.0
        if a < 0 or a > rest:
            raise ValueError(f"action must be 0..{rest}, got {a}")
        i = a // G
        j = a % G
        return self.current_levels[i], self.current_levels[j]

    def render(self):
        if self.render_mode is None:
            return
        try:
            import pygame
            from pygame import gfxdraw
        except ImportError:
            raise gym.error.DependencyNotInstalled("Install pygame for rendering")
        
        if self.screen is None:
            pygame.init()
            self.screen_width = 600
            self.screen_height = 400
            if self.render_mode == "human":
                self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
            else:
                self.screen = pygame.Surface((self.screen_width, self.screen_height))
            pygame.display.set_caption("Muscle Pole Environment")
            self.clock = pygame.time.Clock()
        
        self.screen.fill((255, 255, 255))
        scale = self.screen_width / 2.5
        pole_width = 10.0
        pivot_x = self.screen_width // 2
        pivot_y = self.screen_height - 50
        
        pygame.draw.rect(self.screen, (50, 50, 50), (pivot_x - 30, pivot_y - 10, 60, 20))
        
        theta = self.state[0]
        end_x = pivot_x + scale * math.sin(theta) * self.total_length
        end_y = pivot_y - scale * math.cos(theta) * self.total_length
        
        pygame.draw.line(self.screen, (0, 0, 0), (pivot_x, pivot_y), (end_x, end_y), int(pole_width))
        pygame.draw.circle(self.screen, (200, 0, 0), (pivot_x, pivot_y), 12)
        
        if self.episode_forces:
            force = self.episode_forces[-1]
            force_scale = 6
            force_length = force * force_scale
            color = (0, 0, 255) if force_length > 0 else (255, 0, 0)
            pygame.draw.line(self.screen, color, (end_x, end_y), (end_x + force_length, end_y), 3)
        
        if self.render_mode == "human":
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2))

    def close(self):
        if self.screen is not None:
            import pygame
            pygame.display.quit()
            pygame.quit()
            self.isopen = False


class MusclePoleEnvWithData(MusclePoleEnv):
    def __init__(self, **kwargs):
        kwargs.pop("syn_tau", None)
        kwargs.pop("u_gain", None)
        # Для модели с u-импульсами (5V×3ms) базовый масштаб силы и чувствительность
        # должны быть выше, иначе F получается ~микроньютоны и не влияет на маятник.
        kwargs["muscle_N"] = int(kwargs.get("muscle_N", 10_000))
        kwargs["muscle_w"] = float(kwargs.get("muscle_w", 50.0))
        self.u_pulse_amplitude_v = float(kwargs.pop("u_pulse_amplitude_v", U_PULSE_AMPLITUDE_V))
        self.u_pulse_duration_ms = float(kwargs.pop("u_pulse_duration_ms", U_PULSE_DURATION_MS))
        lif_params = dict(kwargs.pop("lif_params", {}) or {})
        super().__init__(**kwargs)
        self.episode_data = []
        from neurons import LIFNeuron
        lif_defaults = dict(tau_m=10.0, V_th=-56.0, V_reset=-75.0, g_L=4.0, E_L=-75.0, tref=2.0)
        lif_defaults.update(lif_params)
        self.lif1 = LIFNeuron(**lif_defaults)
        self.lif2 = LIFNeuron(**lif_defaults)
        self._neuron_time_ms = 0.0
        self._u_pulse_left_ms = 0.0
        self._u_pulse_right_ms = 0.0
        self.u_left = 0.0
        self.u_right = 0.0

    def _neuron_obs(self, n) -> np.ndarray:
        s = np.asarray(n.get_observable_state(), dtype=np.float32)
        # Клипуем «хвостовые» значения, чтобы наблюдение оставалось ограниченным
        # индексы: 0 V,1 spike,2 t_ref,3 activation,4 I,5 V_prev,6 spike_count,7 last_spike_time
        s[0] = np.clip(s[0], -120.0, 120.0)
        s[1] = np.clip(s[1], 0.0, 1.0)
        s[2] = np.clip(s[2], 0.0, 10.0)
        s[3] = np.clip(s[3], 0.0, 1.0)
        s[4] = np.clip(s[4], 0.0, 600.0)
        s[5] = np.clip(s[5], -120.0, 120.0)
        s[6] = np.clip(s[6], 0.0, 5000.0)
        s[7] = np.clip(s[7], 0.0, 1_000_000.0)
        return s

    def _build_state(self, theta: float, theta_dot: float) -> np.ndarray:
        parts = [float(theta), float(theta_dot)]
        if self.include_muscle_state:
            parts.extend(
                [
                    float(np.real(self.muscle_left.activation)),
                    float(np.real(self.muscle_right.activation)),
                ]
            )
        if self.include_muscle_internal:
            parts.extend(
                [
                    float(np.real(self.muscle_left.Cn)),
                    float(np.real(self.muscle_left.F)),
                    float(np.real(self.muscle_left.x)),
                    float(np.real(self.muscle_right.Cn)),
                    float(np.real(self.muscle_right.F)),
                    float(np.real(self.muscle_right.x)),
                ]
            )
        if self.include_neuron_state:
            parts.extend(self._neuron_obs(self.lif1).tolist())
            parts.extend(self._neuron_obs(self.lif2).tolist())
        if self.include_theta_integral:
            parts.append(float(np.clip(self.theta_integral, -5.0, 5.0)))
        return np.array(parts, dtype=np.float32)

    def reset(self, **kwargs):
        self.episode_data = []
        self._neuron_time_ms = 0.0
        self.lif1.reset()
        self.lif2.reset()
        self._u_pulse_left_ms = 0.0
        self._u_pulse_right_ms = 0.0
        self.u_left = 0.0
        self.u_right = 0.0
        return super().reset(**kwargs)

    def step(self, action):
        action = int(action)
        assert self.action_space.contains(action), f"Invalid action {action}"

        theta, theta_dot = float(self.state[0]), float(self.state[1])

        # 1) Ток на шаг среды; 2) LIF + u(t) + мышца на субшагах 0.5 мс
        I_left, I_right = self.action_to_currents(action)
        return self._step_with_currents(I_left, I_right, action=action, theta=theta, theta_dot=theta_dot)

    def step_with_currents(self, I_left: float, I_right: float):
        """
        Шаг среды с прямой подачей токов (для realtime UI).
        Не использует дискретные действия; токи задаются в пА.
        """
        theta, theta_dot = float(self.state[0]), float(self.state[1])
        return self._step_with_currents(float(I_left), float(I_right), action=None, theta=theta, theta_dot=theta_dot)

    def _step_with_currents(self, I_left: float, I_right: float, action: int | None, theta: float, theta_dot: float):
        dt_ms = self.tau * 1000.0
        t0 = self._neuron_time_ms
        self._neuron_time_ms += dt_ms

        self._u_pulse_left_ms, self.u_left, n1 = advance_lif_muscle_channel(
            self.lif1,
            self.muscle_left,
            I_left,
            self._u_pulse_left_ms,
            t0,
            dt_ms,
            self.u_pulse_amplitude_v,
            self.u_pulse_duration_ms,
        )
        self._u_pulse_right_ms, self.u_right, n2 = advance_lif_muscle_channel(
            self.lif2,
            self.muscle_right,
            I_right,
            self._u_pulse_right_ms,
            t0,
            dt_ms,
            self.u_pulse_amplitude_v,
            self.u_pulse_duration_ms,
        )
        self.lif1.n_spikes_last_step = n1
        self.lif2.n_spikes_last_step = n2
        self.lif1.spike = 1 if n1 > 0 else 0
        self.lif2.spike = 1 if n2 > 0 else 0

        fl = float(self.muscle_left.F)
        fr = float(self.muscle_right.F)
        force = float(fr - fl)

        self.episode_forces.append(force)
        self.episode_angles.append(theta)

        # 4) Физика стержня (как в базовой среде)
        sintheta = math.sin(theta)
        costheta = math.cos(theta)
        I = (1 / 3) * self.masspole * (self.total_length) ** 2
        torque_gravity = self.masspole * self.gravity * self.length * sintheta
        torque_force = force * self.total_length * costheta
        total_torque = torque_gravity + torque_force
        thetaacc = total_torque / I
        theta_dot += thetaacc * self.tau
        theta += theta_dot * self.tau
        theta_dot = float(np.clip(theta_dot, -self.max_angular_velocity, self.max_angular_velocity))

        self.theta_integral += theta * self.tau
        self.theta_integral = float(np.clip(self.theta_integral, -10.0, 10.0))
        self.state = self._build_state(theta, theta_dot)

        terminated = abs(theta) > self.theta_threshold_radians

        rc = self.reward_config
        d_theta = self._reward_angle_error(theta)
        d_theta_dot = self._reward_velocity_error(theta_dot)
        angle_reward = np.exp(
            -rc.angle_scale * (2 * d_theta / self.theta_threshold_radians) ** 2
        )
        velocity_penalty = rc.velocity_penalty_coef * (d_theta_dot / self.max_angular_velocity) ** 2
        effort_penalty = rc.effort_penalty_coef * abs(force)
        survival_bonus = (
            rc.survival_bonus
            if abs(d_theta) < math.radians(rc.survival_deg)
            else 0.0
        )
        drift_penalty = self._origin_drift_penalty(d_theta, d_theta_dot)
        upright_step = self._upright_step_bonus(terminated, d_theta)
        progress_bonus = 0.0
        if not terminated and getattr(rc, "progress_bonus_coef", 0.0) > 0.0:
            progress_bonus = float(rc.progress_bonus_coef) * math.sqrt(float(max(0, self.steps_without_falling)))
        reward = (
            angle_reward
            - velocity_penalty
            - effort_penalty
            - drift_penalty
            + survival_bonus
            + upright_step
            + progress_bonus
        )
        if terminated:
            reward += rc.termination_penalty
        reward = float(reward) * float(rc.reward_scale)

        if not terminated:
            self.steps_without_falling += 1

        state, truncated, info = self.state, False, {}
        
        data = {
            'theta': self.state[0],
            'theta_dot': self.state[1],
            'left_activation': self.muscle_left.activation,
            'right_activation': self.muscle_right.activation,
            'force': self.episode_forces[-1] if self.episode_forces else 0,
            'u_left': self.u_left,
            'u_right': self.u_right,
            'I_left': I_left,
            'I_right': I_right,
            'Cn_left': self.muscle_left.Cn,
            'Cn_right': self.muscle_right.Cn,
            'F_left': self.muscle_left.F,
            'F_right': self.muscle_right.F,
            'x_left': self.muscle_left.x,
            'x_right': self.muscle_right.x,
            'neuron1_state': self.lif1.get_observable_state().copy(),
            'neuron2_state': self.lif2.get_observable_state().copy(),
            'V1': self.lif1.V,
            'V2': self.lif2.V,
            'spike1': self.lif1.spike,
            'spike2': self.lif2.spike,
            'reward': reward,
            'steps_without_falling': self.steps_without_falling
        }
        self.episode_data.append(data)
        return state, reward, terminated, truncated, info