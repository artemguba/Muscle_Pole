import numpy as np
import matplotlib.pyplot as plt

# --- Класс LIFNeuron (из вашего запроса) ---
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
        
        # Состояния (наблюдаемые переменные)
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
        # Уравнение: dV/dt = (-(V - E_L) + I/g_L) / tau_m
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
            float(self.V),                    
            float(self.spike),                
            float(self.t_ref_remaining),      
            float(self.activation),           
            float(self.I_incoming),           
            float(self.V_prev),               
            float(self.spike_count),          
            float(self.last_spike_time)       
        ], dtype=np.float32)

# --- Симуляция и Визуализация ---

def run_simulation():
    # 1. Параметры симуляции
    dt = 0.1              # Шаг времени [мс]
    T_total = 2000.0       # Общая длительность [мс]
    steps = int(T_total / dt)
    time_vec = np.linspace(0, T_total, steps)

    # 2. Инициализация нейрона (исправляем LIF_n = LI на LIFNeuron())
    neuron = LIFNeuron()
    
    # 3. Массивы для хранения истории
    # Создаем матрицу: (кол-во шагов, кол-во переменных)
    history = np.zeros((steps, 8)) 

    # 4. Профиль входного тока (I)
    # Чтобы увидеть спайки, ток должен быть достаточным.
    # Порог примерно: I > g_L * (V_th - E_L) = 10 * (-55 - (-75)) = 200 пА
    input_currents = np.zeros(steps)
    input_currents[500:] = 250.0  # Включаем ток после 50 мс
    input_currents[1500:] = 50.0  # Уменьшаем ток после 150 мс (чтобы спайки прекратились)

    # 5. Цикл симуляции
    for i, t in enumerate(time_vec):
        I = input_currents[i]
        neuron.step(dt, I, current_time=t)
        history[i] = neuron.get_observable_state()

    # 6. Визуализация
    fig, axs = plt.subplots(8, 1, figsize=(10, 12), sharex=True)
    fig.suptitle('Динамика состояния LIF Нейрона во Времени', fontsize=16)

    labels = [
        'V (Мембранный потенциал) [мВ]',
        'Spike (Флаг спайка) [0/1]',
        't_ref (Остаток рефрактерности) [мс]',
        'Activation (Активация мышц) [0/1]',
        'I_incoming (Входной ток) [пА]',
        'V_prev (Пред. потенциал) [мВ]',
        'Spike Count (Счётчик спайков)',
        'Last Spike Time (Время посл. спайка) [мс]'
    ]

    colors = ['blue', 'red', 'orange', 'green', 'purple', 'cyan', 'magenta', 'brown']

    for i in range(8):
        axs[i].plot(time_vec, history[:, i], color=colors[i], linewidth=1.5)
        axs[i].set_ylabel(labels[i])
        axs[i].grid(True, alpha=0.3)
        
        # Для бинарных сигналов лучше показать их как ступеньки
        if i in [1, 3]: 
            axs[i].set_ylim(-0.1, 1.1)
            axs[i].step(time_vec, history[:, i], where='post', color=colors[i])

    axs[-1].set_xlabel('Время [мс]')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_simulation()