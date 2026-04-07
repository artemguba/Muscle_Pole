import math
from typing import Optional, Union, Tuple
import numpy as np
import gym
from gym import logger, spaces
from gym.envs.classic_control import utils
from gym.error import DependencyNotInstalled

class SimpleAdaptedMuscle:
    """
    Усовершенствованная модель мышцы с физически корректными параметрами
    """
    PARAMETER_SETS = {
        'set1': {'tau_c': 0.014, 'tau_1': 0.0077, 'm': 2.5, 'k': 0.75, 'A': 0.0074},
        'set2': {'tau_c': 0.008, 'tau_1': 0.01, 'm': 2.5, 'k': 0.75, 'A': 0.0074},
        'set3': {'tau_c': 0.0057, 'tau_1': 0.008, 'm': 2.5, 'k': 0.75, 'A': 0.0074},
    }

    def __init__(self, parameter_set='set1', **kwargs):
        params = self.PARAMETER_SETS[parameter_set]
        self.tau_c = params['tau_c']
        self.tau_1 = params['tau_1']
        self.m = params['m']
        self.k = params['k']
        self.A = params['A'] * kwargs.get('N', 10)  # Коэффициент усиления
        self.w = kwargs.get('w', 0.5)  # Вес синапса
        
        # Состояние системы
        self.Cn = 0.0
        self.F = 0.0
        self.x = 0.0
        self.activation = 0.0  # Текущая активация

    def reset(self):
        """Полный сброс состояния мышцы"""
        self.Cn = 0.0
        self.F = 0.0
        self.x = 0.0
        self.activation = 0.0

    def step(self, dt: float, u: float) -> float:
        """Обновление состояния мышцы за временной шаг dt"""
        # Динамика концентрации нейромедиатора
        dCn_dt = self.w * u - self.Cn / self.tau_c
        self.Cn += dt * dCn_dt
        
        # Гарантируем неотрицательность и вещественность
        self.Cn = max(float(np.real(self.Cn)), 0.0)
        
       # Функция активации (сигмоида)
        if self.Cn > 1e-10:  # Избегаем численной нестабильности
            base = self.Cn ** self.m
            # Предотвращаем комплексные числа через вещественную часть
            base = float(np.real(base))
            denom = base + (self.k ** self.m)
            self.x = base / denom
        else:
            self.x = 0.0
            
        # Гарантируем вещественность
        self.x = float(np.real(self.x))
        self.x = max(0.0, min(self.x, 1.0))  # Ограничиваем [0, 1]0
        
        # Динамика мышечной силы
        dF_dt = self.A * self.x - self.F / self.tau_1
        self.F += dt * dF_dt
        self.F = float(np.real(self.F))
        
        # Текущая активация (для наблюдения)
        self.activation = self.x
        return self.F

class MusclePoleEnv(gym.Env):
    """
    Улучшенная среда для балансировки перевернутого маятника с мышечным управлением
    
    Основные изменения:
    1. Физически корректная модель динамики
    2. Расширенное пространство наблюдений (включая состояние мышц)
    3. Градуированная система наград
    4. Нормализация наблюдений
    5. Адаптивные пороги завершения
    """
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 50,
    }

    def __init__(self, 
                 render_mode: Optional[str] = None, 
                 muscle_parameter_set: str = 'set1',
                 include_muscle_state: bool = True):
        # Физические параметры
        self.gravity = 9.8  # м/с²
        self.masspole = 0.1  # кг
        self.length = 0.5    # половина длины маятника (м)
        self.total_length = 2 * self.length  # полная длина
        self.tau = 0.02      # шаг времени (с)
        
        # Угловые ограничения (12° в радианах)
        self.theta_threshold_radians = 12 * math.pi / 180
        self.max_angular_velocity = 10.0  # рад/с
        
        # Пространство действий
        self.action_space = spaces.Discrete(2)
        
        # Пространство наблюдений
        self.include_muscle_state = include_muscle_state
        obs_size = 4 if include_muscle_state else 2
        high = np.array([
            self.theta_threshold_radians * 2,
            self.max_angular_velocity,
            1.0,  # Макс. активация мышц
            1.0   # Макс. активация мышц
        ], dtype=np.float32)[:obs_size]
        
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)
        self.render_mode = render_mode
        
        # Графические атрибуты
        self.screen = None
        self.clock = None
        self.isopen = True
        self.state = None
        
        # Мышечные модели
        self.muscle_left = SimpleAdaptedMuscle(parameter_set=muscle_parameter_set)
        self.muscle_right = SimpleAdaptedMuscle(parameter_set=muscle_parameter_set)
        
        # Траектория для визуализации
        self.episode_forces = []
        self.episode_angles = []

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """Выполнить один шаг в среде"""
        assert self.action_space.contains(action), f"Invalid action {action}"
        theta, theta_dot = self.state[0], self.state[1]
        
        # Применить действие к мышцам
        if action == 0:
            force = -self.muscle_left.step(dt=self.tau, u=1)
            self.muscle_right.step(dt=self.tau, u=0)  # Пассивное расслабление
        else:
            force = self.muscle_right.step(dt=self.tau, u=1)
            self.muscle_left.step(dt=self.tau, u=0)  # Пассивное расслабление
        
        # Сохранить для визуализации
        self.episode_forces.append(force)
        self.episode_angles.append(theta)
        
        # Физически корректный расчет динамики
        sintheta = math.sin(theta)
        costheta = math.cos(theta)
        
        # Момент инерции маятника (стержень относительно конца)
        I = (1/3) * self.masspole * (self.total_length)**2
        
        # Моменты сил:
        # 1. Гравитация: m*g*(L/2)*sin(theta)
        torque_gravity = self.masspole * self.gravity * self.length * sintheta
        
        # 2. Управляющая сила: F*L*cos(theta)
        torque_force = force * self.total_length * costheta
        
        # Суммарный момент
        total_torque = torque_gravity + torque_force
        
        # Угловое ускорение
        thetaacc = total_torque / I
        
        # Интегрирование (полунеявный метод Эйлера)
        theta_dot += thetaacc * self.tau
        theta += theta_dot * self.tau
        
        # Ограничение угловой скорости
        theta_dot = np.clip(theta_dot, -self.max_angular_velocity, self.max_angular_velocity)
        
        # Формирование состояния с гарантией вещественных чисел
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
        
        # Проверка завершения эпизода
        terminated = abs(theta) > self.theta_threshold_radians
        
        # Градуированная система наград
        angle_penalty = (theta / self.theta_threshold_radians)**2
        velocity_penalty = 0.1 * (theta_dot / self.max_angular_velocity)**2
        effort_penalty = 0.01 * abs(force)
        
        reward = 1.0 - angle_penalty - velocity_penalty - effort_penalty
        
        # Рендеринг
        if self.render_mode == "human":
            self.render()
        
        return self.state, reward, terminated, False, {}
        
    def reset(self, **kwargs) -> np.ndarray:
        """Сброс среды в начальное состояние"""
        super().reset(**kwargs)
        
        # Случайное начальное состояние вблизи нуля
        low, high = -0.05, 0.05
        theta = self.np_random.uniform(low=low, high=high)
        theta_dot = self.np_random.uniform(low=low/2, high=high/2)
        
        # Сброс мышечных моделей
        self.muscle_left.reset()
        self.muscle_right.reset()
        
        # Формирование начального состояния
        if self.include_muscle_state:
            self.state = np.array([
                theta, 
                theta_dot,
                0.0,  # Начальная активация мышц
                0.0
            ], dtype=np.float32)
        else:
            self.state = np.array([theta, theta_dot], dtype=np.float32)
        
        # Сброс траектории
        self.episode_forces = []
        self.episode_angles = []
        
        if self.render_mode == "human":
            self.render()
        
        return self.state

    def render(self):
        """Визуализация текущего состояния"""
        if self.render_mode is None:
            return
        
        try:
            import pygame
            from pygame import gfxdraw
        except ImportError:
            raise DependencyNotInstalled("Install pygame for rendering")
        
        if self.screen is None:
            pygame.init()
            self.screen_width = 600
            self.screen_height = 400
            if self.render_mode == "human":
                self.screen = pygame.display.set_mode(
                    (self.screen_width, self.screen_height)
                )
            else:
                self.screen = pygame.Surface((self.screen_width, self.screen_height))
            pygame.display.set_caption("Muscle Pole Environment")
            self.clock = pygame.time.Clock()
        
        # Очистка экрана
        self.screen.fill((255, 255, 255))
        
        # Параметры отрисовки
        scale = self.screen_width / 2.5
        pole_width = 10.0
        pivot_x = self.screen_width // 2
        pivot_y = self.screen_height - 50
        
        # Отрисовка основания
        pygame.draw.rect(self.screen, (50, 50, 50), 
                         (pivot_x - 30, pivot_y - 10, 60, 20))
        
        # Отрисовка маятника
        theta = self.state[0]
        end_x = pivot_x + scale * math.sin(theta) * self.total_length
        end_y = pivot_y - scale * math.cos(theta) * self.total_length
        
        pygame.draw.line(
            self.screen, 
            (0, 0, 0), 
            (pivot_x, pivot_y), 
            (end_x, end_y), 
            int(pole_width)
        )
        
        # Отрисовка шарнира
        pygame.draw.circle(
            self.screen, 
            (200, 0, 0), 
            (pivot_x, pivot_y), 
            12
        )
        
        # Отрисовка силы
        if self.episode_forces:
            force = self.episode_forces[-1]
            force_scale = 1000
            force_length = force * force_scale
            
            # Определение направления силы
            if force_length > 0:
                pygame.draw.line(
                    self.screen,
                    (0, 0, 255),
                    (end_x, end_y),
                    (end_x + force_length, end_y),
                    3
                )
            else:
                pygame.draw.line(
                    self.screen,
                    (255, 0, 0),
                    (end_x, end_y),
                    (end_x + force_length, end_y),
                    3
                )
        
        # Информация о состоянии
        font = pygame.font.SysFont(None, 24)
        angle_text = font.render(f"Angle: {theta:.3f} rad", True, (0, 0, 0))
        velocity_text = font.render(f"Angular Velocity: {self.state[1]:.3f} rad/s", True, (0, 0, 0))
        
        self.screen.blit(angle_text, (10, 10))
        self.screen.blit(velocity_text, (10, 40))
        
        if self.include_muscle_state:
            left_muscle = font.render(f"Left Muscle: {self.state[2]:.3f}", True, (255, 0, 0))
            right_muscle = font.render(f"Right Muscle: {self.state[3]:.3f}", True, (0, 0, 255))
            self.screen.blit(left_muscle, (10, 70))
            self.screen.blit(right_muscle, (10, 100))
        
        # Обновление экрана
        if self.render_mode == "human":
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.screen)), 
                axes=(1, 0, 2)
            )

    def close(self):
        """Завершение работы среды"""
        if self.screen is not None:
            import pygame
            pygame.display.quit()
            pygame.quit()
            self.isopen = False
