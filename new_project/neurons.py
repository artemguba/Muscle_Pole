import numpy as np

class LIFNeuron:
    """
    Leaky Integrate-and-Fire Neuron
    С полным набором наблюдаемых параметров для вектора состояния
    """
    def __init__(self, tau_m=10.0, V_th=-55.0, V_reset=-75.0,
                 g_L=10.0, E_L=-75.0, tref=2.0, V_init=-75.0):
        # Параметры (константы)
        self.tau_m = tau_m          # Временная константа мембраны [мс]
        self.V_th = V_th            # Порог спайка [мВ]
        self.V_reset = V_reset      # Потенциал сброса [мВ]
        self.g_L = g_L              # Проводимость утечки [нС]
        self.E_L = E_L              # Потенциал покоя [мВ]
        self.tref = tref            # Рефрактерный период [мс]
        
        # Состояния (наблюдаемые переменные) ✅
        self.V = V_init                     # Текущий мембранный потенциал [мВ]
        self.spike = 0                      # Флаг спайка [0/1]
        self.t_ref_remaining = 0.0          # Оставшееся время рефрактерного периода [мс]
        self.activation = 0.0               # Активация для мышц [0/1]
        self.I_incoming = 0.0               # Входящий ток [пА]
        self.spike_count = 0                # Счётчик спайков за эпизод
        self.last_spike_time = 0.0          # Время последнего спайка [мс]
        self.V_prev = V_init                # Предыдущий потенциал [мВ]

    def reset(self):
        """Сброс всех состояний"""
        self.V = self.E_L
        self.spike = 0
        self.t_ref_remaining = 0.0
        self.activation = 0.0
        self.I_incoming = 0.0
        self.spike_count = 0
        self.last_spike_time = 0.0
        self.V_prev = self.E_L

    def step(self, dt, I, current_time=0.0):
        """
        Обновление состояния нейрона
        dt: шаг времени [мс]
        I: входной ток [пА]
        current_time: текущее время симуляции [мс]
        Возвращает: активацию для мышц [0/1]
        """
        self.I_incoming = I
        self.V_prev = self.V
        
        # Обработка рефрактерного периода
        if self.t_ref_remaining > 0:
            self.V = self.V_reset
            self.t_ref_remaining -= dt
            self.spike = 0
            self.activation = 0.0
            return self.activation

        # Обновление мембранного потенциала
        dv = (-(self.V - self.E_L) + I / self.g_L) * (dt / self.tau_m)
        self.V += dv

        # Проверка на спайк
        if self.V >= self.V_th:
            self.spike = 1
            self.V = self.V_reset
            self.t_ref_remaining = self.tref
            self.activation = 1.0
            self.spike_count += 1
            self.last_spike_time = current_time
        else:
            self.spike = 0
            self.activation = 0.0

        return self.activation
    
    def get_observable_state(self):
        """
        Возвращает все наблюдаемые параметры нейрона для вектора состояния
        """
        return np.array([
            float(self.V),                    # Мембранный потенциал
            float(self.spike),                # Флаг спайка
            float(self.t_ref_remaining),      # Оставшееся рефрактерное время
            float(self.activation),           # Активация для мышц
            float(self.I_incoming),           # Входящий ток
            float(self.V_prev),               # Предыдущий потенциал
            float(self.spike_count),          # Счётчик спайков
            float(self.last_spike_time)       # Время последнего спайка
        ], dtype=np.float32)


class SimpleLIFNeuron:
    """
    Упрощённая версия LIF для DQN агента
    С полным набором наблюдаемых параметров
    """
    def __init__(self, tau=20.0, threshold=0.2, reset_potential=0.0):
        # Параметры
        self.tau = tau
        self.threshold = threshold
        self.reset_potential = reset_potential
        
        # Состояния (наблюдаемые переменные) ✅
        self.potential = reset_potential    # Текущий потенциал
        self.spike = 0                       # Флаг спайка
        self.activation = 0.0                # Активация для мышц
        self.I_incoming = 0.0                # Входящий ток
        self.spike_count = 0                 # Счётчик спайков
        self.potential_prev = reset_potential  # Предыдущий потенциал

    def step(self, I, dt):
        I = np.clip(I, -2.0, 2.0)
        self.I_incoming = I
        self.potential_prev = self.potential
        
        self.potential = self.potential * (1 - dt/self.tau) + I * dt
        
        if self.potential >= self.threshold:
            self.spike = 1
            self.potential = self.reset_potential
            self.activation = 1.0
            self.spike_count += 1
        else:
            self.spike = 0
            self.activation = 0.0
        
        return self.activation

    def reset(self):
        self.potential = self.reset_potential
        self.spike = 0
        self.activation = 0.0
        self.I_incoming = 0.0
        self.spike_count = 0
        self.potential_prev = self.reset_potential
    
    def get_observable_state(self):
        """Возвращает все наблюдаемые параметры"""
        return np.array([
            float(self.potential),
            float(self.spike),
            float(self.activation),
            float(self.I_incoming),
            float(self.potential_prev),
            float(self.spike_count)
        ], dtype=np.float32)