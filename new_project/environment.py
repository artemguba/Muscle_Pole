import math
import numpy as np
import gym
from gym import spaces
from typing import Optional, Tuple
from models import SimpleAdaptedMuscle

class MusclePoleEnv(gym.Env):
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 50,
    }

    def __init__(self, 
                 render_mode: Optional[str] = None, 
                 muscle_parameter_set: str = 'set1',
                 include_muscle_state: bool = True):
        self.gravity = 9.8
        self.masspole = 0.1
        self.length = 0.5
        self.total_length = 2 * self.length
        self.tau = 0.02
        
        # ✅ ИСПРАВЛЕНИЕ 1: Увеличили порог завершения (24° вместо 12°)
        self.theta_threshold_radians = 24 * math.pi / 180
        self.max_angular_velocity = 15.0
        
        # ✅ ИСПРАВЛЕНИЕ 2: Дискретное пространство для DQN
        self.action_space = spaces.Discrete(10)
        
        self.include_muscle_state = include_muscle_state
        obs_size = 4 if include_muscle_state else 2
        high = np.array([
            self.theta_threshold_radians * 2,
            self.max_angular_velocity,
            1.0,
            1.0
        ], dtype=np.float32)[:obs_size]
        
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)
        self.render_mode = render_mode
        
        self.screen = None
        self.clock = None
        self.isopen = True
        self.state = None
        
        # ✅ ИСПРАВЛЕНИЕ 3: Усилили мышцы (N=100 вместо 10)
        self.muscle_left = SimpleAdaptedMuscle(parameter_set=muscle_parameter_set, N=100)
        self.muscle_right = SimpleAdaptedMuscle(parameter_set=muscle_parameter_set, N=100)
        
        self.episode_forces = []
        self.episode_angles = []
        self.steps_without_falling = 0

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        action = int(action)  # ✅ Гарантируем int
        assert self.action_space.contains(action), f"Invalid action {action}"
        
        theta, theta_dot = self.state[0], self.state[1]
        
        # Применение действия к мышцам
        if action == 0:
            force = -self.muscle_left.step(dt=self.tau, u=1)
            self.muscle_right.step(dt=self.tau, u=0)
        else:
            force = self.muscle_right.step(dt=self.tau, u=1)
            self.muscle_left.step(dt=self.tau, u=0)
        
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
        
        if self.include_muscle_state:
            self.state = np.array([
                float(np.real(theta)), 
                float(np.real(theta_dot)),
                float(np.real(self.muscle_left.activation)),
                float(np.real(self.muscle_right.activation))
            ], dtype=np.float32)
        else:
            self.state = np.array([
                float(np.real(theta)), 
                float(np.real(theta_dot))
            ], dtype=np.float32)
        
        terminated = abs(theta) > self.theta_threshold_radians
        
        # ✅ ИСПРАВЛЕНИЕ 4: Улучшенная функция награды
        angle_reward = np.exp(-2 * (2*theta / self.theta_threshold_radians)**2)
        velocity_penalty = 0.001 * (theta_dot / self.max_angular_velocity)**2
        effort_penalty = 0.001 * abs(force)
        
        # Бонус за выживание
        survival_bonus = 0.1 if abs(theta) < math.radians(5) else 0.0
        
        reward = angle_reward - velocity_penalty - effort_penalty + survival_bonus
        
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
        
        if self.include_muscle_state:
            self.state = np.array([theta, theta_dot, 0.0, 0.0], dtype=np.float32)
        else:
            self.state = np.array([theta, theta_dot], dtype=np.float32)
        
        self.episode_forces = []
        self.episode_angles = []
        self.steps_without_falling = 0
        
        if self.render_mode == "human":
            self.render()
        
        return self.state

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
        super().__init__(**kwargs)
        self.episode_data = []
        from neurons import LIFNeuron
        self.lif1 = LIFNeuron(tau_m=10.0, V_th=-55.0, V_reset=-75.0, 
                              g_L=10.0, E_L=-75.0, tref=2.0)
        self.lif2 = LIFNeuron(tau_m=10.0, V_th=-55.0, V_reset=-75.0, 
                              g_L=10.0, E_L=-75.0, tref=2.0)

    def reset(self, **kwargs):
        self.episode_data = []
        self.lif1.reset()
        self.lif2.reset()
        return super().reset(**kwargs)

    def step(self, action):
        state, reward, terminated, truncated, info = super().step(action)
        
        spike1 = self.lif1.step(dt=self.tau*100, I=100.0 if action==0 else 0.0)
        spike2 = self.lif2.step(dt=self.tau*100, I=100.0 if action==1 else 0.0)
        
        data = {
            'theta': self.state[0],
            'theta_dot': self.state[1],
            'left_activation': self.muscle_left.activation,
            'right_activation': self.muscle_right.activation,
            'force': self.episode_forces[-1] if self.episode_forces else 0,
            'V1': self.lif1.V,
            'V2': self.lif2.V,
            'spike1': self.lif1.spike,
            'spike2': self.lif2.spike,
            'reward': reward,
            'steps_without_falling': self.steps_without_falling
        }
        self.episode_data.append(data)
        return state, reward, terminated, truncated, info