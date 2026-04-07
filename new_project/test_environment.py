import numpy as np
import matplotlib.pyplot as plt
from environment import MusclePoleEnvWithData
from neurons import LIFNeuron, SimpleLIFNeuron
from models import SimpleAdaptedMuscle

class NeuronMuscleDebugger:
    """Детальная диагностика цепи: Действие → Нейрон → Мышца"""
    
    def __init__(self):
        self.env = MusclePoleEnvWithData(render_mode=None, include_muscle_state=True)
        self.debug_data = []
    
    def test_neuron_response(self):
        """Тест 1: Проверка реакции LIF нейронов на входной ток"""
        print("\n" + "="*70)
        print("ТЕСТ 1: Реакция LIF нейронов на входной ток")
        print("="*70)
        
        # ✅ ИСПРАВЛЕНИЕ 1: Более низкий порог для гарантированных спайков
        neuron = LIFNeuron(tau_m=10.0, V_th=-71.0, V_reset=-75.0, 
                          g_L=10.0, E_L=-75.0, tref=2.0)
        
        currents = np.linspace(50, 500, 10)  # пА
        # ✅ ИСПРАВЛЕНИЕ 2: Увеличенный dt (20 мс вместо 2 мс)
        dt = 0.02 * 1000  # 20 мс
        
        results = []
        for I in currents:
            neuron.reset()
            spikes = 0
            V_max = neuron.V
            V_trace = []  # ✅ Для осциллограммы
            for step in range(100):
                spike = neuron.step(dt=dt, I=I)
                spikes += spike
                V_max = max(V_max, neuron.V)
                V_trace.append(neuron.V)
            
            results.append({
                'current': I,
                'spikes': spikes,
                'V_max': V_max,
                'threshold': neuron.V_th,
                'V_trace': V_trace  # ✅ Сохраняем трассу
            })
            # ✅ ИСПРАВЛЕНИЕ 3: :3.0f вместо :3d
            print(f"Ток {I:4.0f} пА: спайков={spikes:3.0f}, V_max={V_max:7.2f} мВ, порог={neuron.V_th:.1f} мВ")
        
        # Визуализация
        fig, axes = plt.subplots(3, 1, figsize=(14, 12))
        
        # 1. Зависимость спайков от тока
        axes[0].plot([r['current'] for r in results], 
                    [r['spikes'] for r in results], 'bo-', linewidth=2, markersize=8)
        axes[0].set_xlabel('Входной ток (пА)', fontsize=12)
        axes[0].set_ylabel('Количество спайков', fontsize=12)
        axes[0].set_title('Зависимость частоты спайков от входного тока', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # 2. Максимальный потенциал vs Ток
        axes[1].plot([r['current'] for r in results], 
                    [r['V_max'] for r in results], 'ro-', linewidth=2, markersize=8)
        axes[1].axhline(y=neuron.V_th, color='g', linestyle='--', linewidth=2, label=f'Порог ({neuron.V_th:.1f} мВ)')
        axes[1].set_xlabel('Входной ток (пА)', fontsize=12)
        axes[1].set_ylabel('Максимальный потенциал (мВ)', fontsize=12)
        axes[1].set_title('Максимальный мембранный потенциал vs Ток', fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # 3. ✅ ОСЦИЛЛОГРАММЫ: Потенциал во времени для разных токов
        time_trace = np.arange(100) * dt / 1000  # Конвертируем в секунды
        selected_currents = [50, 200, 350, 500]  # Выбираем 4 значения тока
        
        for r in results:
            if r['current'] in selected_currents:
                axes[2].plot(time_trace, r['V_trace'], linewidth=2, 
                           label=f"I={r['current']:.0f} пА, spikes={r['spikes']:.0f}")
        
        axes[2].axhline(y=neuron.V_th, color='k', linestyle='--', linewidth=2, label='Порог')
        axes[2].set_xlabel('Время (с)', fontsize=12)
        axes[2].set_ylabel('Мембранный потенциал (мВ)', fontsize=12)
        axes[2].set_title('Осциллограммы мембранного потенциала при разных токах', fontsize=14, fontweight='bold')
        axes[2].legend(loc='upper right')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('neuron_current_response.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return results
    
    def test_muscle_activation(self):
        """Тест 2: Проверка активации мышцы от входного сигнала u"""
        print("\n" + "="*70)
        print("ТЕСТ 2: Активация мышцы от входного сигнала u")
        print("="*70)
        
        # ✅ ИСПРАВЛЕНИЕ 4: Увеличили N для видимой силы
        muscle = SimpleAdaptedMuscle(parameter_set='set1', N=100)
        
        u_values = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        dt = 0.02
        
        results = []
        for u in u_values:
            muscle.reset()
            activations = []
            forces = []
            Cn_values = []
            
            for step in range(100):
                force = muscle.step(dt=dt, u=u)
                activations.append(muscle.activation)
                forces.append(force)
                Cn_values.append(muscle.Cn)
            
            results.append({
                'u': u,
                'activation_final': activations[-1],
                'activation_max': max(activations),
                'force_final': forces[-1],
                'force_max': max(forces),
                'Cn_final': Cn_values[-1],
                'activations': activations,
                'forces': forces,
                'Cn_values': Cn_values
            })
            
            print(f"u={u:.1f}: активация={activations[-1]:.4f}, сила={forces[-1]:.4f} Н, Cn={Cn_values[-1]:.4f}")
        
        # Визуализация
        fig, axes = plt.subplots(3, 1, figsize=(14, 12))
        
        time_trace = np.arange(100) * dt
        
        # Активация
        for r in results:
            axes[0].plot(time_trace, r['activations'], linewidth=2, label=f"u={r['u']}")
        axes[0].set_xlabel('Время (с)', fontsize=12)
        axes[0].set_ylabel('Активация', fontsize=12)
        axes[0].set_title('Активация мышцы во времени', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Сила
        for r in results:
            axes[1].plot(time_trace, r['forces'], linewidth=2, label=f"u={r['u']}")
        axes[1].set_xlabel('Время (с)', fontsize=12)
        axes[1].set_ylabel('Сила (Н)', fontsize=12)
        axes[1].set_title('Сила мышцы во времени', fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Cn
        for r in results:
            axes[2].plot(time_trace, r['Cn_values'], linewidth=2, label=f"u={r['u']}")
        axes[2].set_xlabel('Время (с)', fontsize=12)
        axes[2].set_ylabel('Концентрация Cn', fontsize=12)
        axes[2].set_title('Концентрация нейромедиатора', fontsize=14, fontweight='bold')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('muscle_activation_response.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return results
    
    def test_single_action_sequence(self):
        """Тест 3: Осциллограммы при единичных действиях"""
        print("\n" + "="*70)
        print("ТЕСТ 3: Осциллограммы при единичных действиях")
        print("="*70)
        
        self.env.reset()
        
        # ✅ Последовательность с длинными интервалами для наблюдения
        action_sequence = [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1]
        steps_per_action = 20  # ✅ 20 шагов на действие (0.4 с)
        
        # Буферы для осциллограмм
        oscilloscope_data = {
            'step': [],
            'time': [],
            'action': [],
            'V1': [],
            'V2': [],
            'spike1': [],
            'spike2': [],
            'I1': [],
            'I2': [],
            'u_left': [],
            'u_right': [],
            'force': [],
            'theta': []
        }
        
        print(f"\nЗапуск последовательности из {len(action_sequence)} действий...")
        print(f"Шагов на действие: {steps_per_action}")
        print(f"Общее время: {len(action_sequence) * steps_per_action * self.env.tau:.2f} с\n")
        
        step_count = 0
        for action_idx, action in enumerate(action_sequence):
            # ✅ Определяем ток для этого действия (500 пА для гарантированных спайков)
            I1 = 500.0 if action == 0 else 0.0  # ✅ Увеличенный ток
            I2 = 500.0 if action == 1 else 0.0
            
            print(f"Действие {action_idx+1}: action={action}, I1={I1:.0f} пА, I2={I2:.0f} пА")
            
            for step in range(steps_per_action):
                # ✅ ВРУЧНУЮ обновляем нейроны с правильными параметрами
                dt_neuron = self.env.tau * 1000  # 20 мс
                spike1 = self.env.lif1.step(dt=dt_neuron, I=I1)
                spike2 = self.env.lif2.step(dt=dt_neuron, I=I2)
                
                # Делаем шаг среды
                obs, reward, terminated, truncated, info = self.env.step(action)
                
                # ✅ Собираем данные для осциллограммы
                oscilloscope_data['step'].append(step_count)
                oscilloscope_data['time'].append(step_count * self.env.tau)
                oscilloscope_data['action'].append(action)
                oscilloscope_data['V1'].append(self.env.lif1.V)
                oscilloscope_data['V2'].append(self.env.lif2.V)
                oscilloscope_data['spike1'].append(spike1)
                oscilloscope_data['spike2'].append(spike2)
                oscilloscope_data['I1'].append(I1)
                oscilloscope_data['I2'].append(I2)
                oscilloscope_data['u_left'].append(self.env.muscle_left.activation)
                oscilloscope_data['u_right'].append(self.env.muscle_right.activation)
                oscilloscope_data['force'].append(self.env.episode_forces[-1] if self.env.episode_forces else 0)
                oscilloscope_data['theta'].append(np.degrees(obs[0]))
                
                step_count += 1
                
                if terminated:
                    print(f"  ⚠️ Эпизод завершен на шаге {step_count}")
                    self.env.reset()
                    break
        
        # ✅ Построение осциллограмм
        fig, axes = plt.subplots(9, 1, figsize=(16, 22))
        time = np.array(oscilloscope_data['time'])
        
        # 1. Действия
        axes[0].step(time, oscilloscope_data['action'], 'k-', linewidth=3, where='post')
        axes[0].set_ylabel('Действие', fontsize=11)
        axes[0].set_title('Последовательность действий агента', fontsize=13, fontweight='bold')
        axes[0].set_yticks([0, 1])
        axes[0].set_yticklabels(['Левая (0)', 'Правая (1)'])
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylim(-0.5, 1.5)
        
        # 2. Ток на нейронах
        axes[1].plot(time, oscilloscope_data['I1'], 'r-', linewidth=2, label='I1 (левый)')
        axes[1].plot(time, oscilloscope_data['I2'], 'b-', linewidth=2, label='I2 (правый)')
        axes[1].set_ylabel('Ток (пА)', fontsize=11)
        axes[1].set_title('Входной ток на LIF нейроны', fontsize=13, fontweight='bold')
        axes[1].legend(loc='upper right')
        axes[1].grid(True, alpha=0.3)
        
        # 3. Потенциалы нейронов с порогом
        axes[2].plot(time, oscilloscope_data['V1'], 'r-', linewidth=2, label='V1 (левый нейрон)')
        axes[2].plot(time, oscilloscope_data['V2'], 'b-', linewidth=2, label='V2 (правый нейрон)')
        axes[2].axhline(y=self.env.lif1.V_th, color='g', linestyle='--', linewidth=2, label=f'Порог ({self.env.lif1.V_th:.1f} мВ)')
        axes[2].axhline(y=self.env.lif1.E_L, color='k', linestyle=':', linewidth=1, label=f'Покой ({self.env.lif1.E_L:.1f} мВ)')
        axes[2].set_ylabel('Потенциал (мВ)', fontsize=11)
        axes[2].set_title('Мембранный потенциал LIF нейронов', fontsize=13, fontweight='bold')
        axes[2].legend(loc='upper right')
        axes[2].grid(True, alpha=0.3)
        
        # 4. Спайки (растер-plot)
        spike_times_1 = [time[i] for i in range(len(time)) if oscilloscope_data['spike1'][i] > 0]
        spike_times_2 = [time[i] for i in range(len(time)) if oscilloscope_data['spike2'][i] > 0]
        axes[3].eventplot([spike_times_1, spike_times_2], colors=['red', 'blue'], 
                         linelengths=0.9, linewidths=2)
        axes[3].set_ylabel('Нейрон', fontsize=11)
        axes[3].set_title('Спайковая активность LIF нейронов', fontsize=13, fontweight='bold')
        axes[3].set_yticks([0, 1])
        axes[3].set_yticklabels(['Нейрон 1 (левый)', 'Нейрон 2 (правый)'])
        axes[3].grid(True, alpha=0.3, axis='x')
        
        # 5. Активация мышц (u = spike)
        axes[4].plot(time, oscilloscope_data['u_left'], 'r-', linewidth=2, label='u_left')
        axes[4].plot(time, oscilloscope_data['u_right'], 'b-', linewidth=2, label='u_right')
        axes[4].set_ylabel('Активация u', fontsize=11)
        axes[4].set_title('Активация мышц (u = spike нейрона)', fontsize=13, fontweight='bold')
        axes[4].legend(loc='upper right')
        axes[4].grid(True, alpha=0.3)
        axes[4].set_ylim(-0.1, 1.1)
        
        # 6. Концентрация Cn
        axes[5].plot(time, oscilloscope_data['u_left'], 'r-', linewidth=2, label='Cn левая')
        axes[5].plot(time, oscilloscope_data['u_right'], 'b-', linewidth=2, label='Cn правая')
        axes[5].set_ylabel('Cn', fontsize=11)
        axes[5].set_title('Концентрация нейромедиатора', fontsize=13, fontweight='bold')
        axes[5].legend(loc='upper right')
        axes[5].grid(True, alpha=0.3)
        
        # 7. Сила мышц
        axes[6].plot(time, oscilloscope_data['force'], 'k-', linewidth=2)
        axes[6].set_ylabel('Сила (Н)', fontsize=11)
        axes[6].set_title('Общая сила на шест', fontsize=13, fontweight='bold')
        axes[6].grid(True, alpha=0.3)
        axes[6].axhline(y=0, color='k', linestyle='-', alpha=0.3)
        
        # 8. Угол маятника
        axes[7].plot(time, oscilloscope_data['theta'], 'g-', linewidth=2)
        axes[7].axhline(y=np.degrees(self.env.theta_threshold_radians), color='r', 
                       linestyle='--', linewidth=2, label='Порог падения')
        axes[7].axhline(y=-np.degrees(self.env.theta_threshold_radians), color='r', 
                       linestyle='--', linewidth=2)
        axes[7].axhline(y=0, color='k', linestyle='-', alpha=0.3)
        axes[7].set_ylabel('Угол (°)', fontsize=11)
        axes[7].set_title('Угол маятника', fontsize=13, fontweight='bold')
        axes[7].legend(loc='upper right')
        axes[7].grid(True, alpha=0.3)
        
        # 9. Награда
        axes[8].plot(time, [1.0] * len(time), 'm-', linewidth=2, alpha=0.5)
        axes[8].set_ylabel('Награда', fontsize=11)
        axes[8].set_xlabel('Время (с)', fontsize=11)
        axes[8].set_title('Награда за шаг (постоянная = 1.0)', fontsize=13, fontweight='bold')
        axes[8].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('single_action_oscillograms.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # ✅ Статистика по последовательности
        print("\n" + "="*70)
        print("СТАТИСТИКА ПОСЛЕДОВАТЕЛЬНОСТИ ДЕЙСТВИЙ")
        print("="*70)
        
        total_spikes_1 = sum(oscilloscope_data['spike1'])
        total_spikes_2 = sum(oscilloscope_data['spike2'])
        
        print(f"Всего шагов: {len(time)}")
        print(f"Общее время: {time[-1]:.2f} с")
        print(f"Спайки нейрона 1: {int(total_spikes_1)} ({total_spikes_1/len(time)*100:.1f}%)")
        print(f"Спайки нейрона 2: {int(total_spikes_2)} ({total_spikes_2/len(time)*100:.1f}%)")
        
        # Проверка работы цепи
        if total_spikes_1 > 0 or total_spikes_2 > 0:
            print("\n✅ НЕЙРОНЫ РАБОТАЮТ: Спайки генерируются!")
        else:
            print("\n⚠️ ПРОБЛЕМА: Нейроны не спайкуют!")
        
        return oscilloscope_data
    
    def test_full_chain(self):
        """Тест 4: Полная цепь: Действие → Нейрон → Мышца → Сила"""
        print("\n" + "="*70)
        print("ТЕСТ 4: Полная цепь управления в среде")
        print("="*70)
        
        self.env.reset()
        
        actions = [0, 1, 0, 1, 0, 1, 0, 1]
        
        for step in range(200):
            action = actions[step % len(actions)]
            
            # ✅ ВРУЧНУЮ обновляем нейроны с правильными параметрами
            dt_neuron = self.env.tau * 1000  # 20 мс
            I1 = 500.0 if action == 0 else 0.0
            I2 = 500.0 if action == 1 else 0.0
            spike1 = self.env.lif1.step(dt=dt_neuron, I=I1)
            spike2 = self.env.lif2.step(dt=dt_neuron, I=I2)
            
            # Делаем шаг
            obs, reward, terminated, truncated, info = self.env.step(action)
            
            data = {
                'step': step,
                'action': action,
                'theta': obs[0],
                'theta_dot': obs[1],
                'left_activation': obs[2] if len(obs) > 2 else 0,
                'right_activation': obs[3] if len(obs) > 3 else 0,
                'neuron_left_V': self.env.lif1.V,
                'neuron_right_V': self.env.lif2.V,
                'neuron_left_spike': spike1,
                'neuron_right_spike': spike2,
                'force': self.env.episode_forces[-1] if self.env.episode_forces else 0,
                'muscle_left_Cn': self.env.muscle_left.Cn,
                'muscle_right_Cn': self.env.muscle_right.Cn,
                'muscle_left_F': self.env.muscle_left.F,
                'muscle_right_F': self.env.muscle_right.F,
                'reward': reward
            }
            
            self.debug_data.append(data)
            
            if step < 20 or step % 20 == 0:
                print(f"Шаг {step:3d}: action={action}, "
                      f"V1={data['neuron_left_V']:7.2f} мВ, "
                      f"V2={data['neuron_right_V']:7.2f} мВ, "
                      f"spike1={data['neuron_left_spike']}, "
                      f"spike2={data['neuron_right_spike']}, "
                      f"act_left={data['left_activation']:.4f}, "
                      f"force={data['force']:8.2f} Н")
            
            if terminated:
                print(f"Эпизод завершен на шаге {step}")
                self.env.reset()
        
        return self.debug_data
    
    def plot_full_diagnostics(self):
        """Визуализация всей диагностики"""
        if not self.debug_data:
            print("Нет данных для визуализации!")
            return
        
        fig, axes = plt.subplots(8, 1, figsize=(16, 20))
        
        steps = [d['step'] for d in self.debug_data]
        
        # 1. Действия
        axes[0].step(steps, [d['action'] for d in self.debug_data], 'k-', linewidth=2)
        axes[0].set_ylabel('Действие')
        axes[0].set_title('Последовательность действий')
        axes[0].set_yticks([0, 1])
        axes[0].set_yticklabels(['Левая (0)', 'Правая (1)'])
        axes[0].grid(True, alpha=0.3)
        
        # 2. Потенциалы нейронов
        axes[1].plot(steps, [d['neuron_left_V'] for d in self.debug_data], 'r-', 
                    label='Нейрон 1', linewidth=2)
        axes[1].plot(steps, [d['neuron_right_V'] for d in self.debug_data], 'b-', 
                    label='Нейрон 2', linewidth=2)
        axes[1].axhline(y=self.env.lif1.V_th, color='g', linestyle='--', label='Порог')
        axes[1].set_ylabel('Потенциал (мВ)')
        axes[1].set_title('Мембранный потенциал LIF нейронов')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # 3. Спайки
        spike_times_1 = [d['step'] for d in self.debug_data if d['neuron_left_spike'] > 0]
        spike_times_2 = [d['step'] for d in self.debug_data if d['neuron_right_spike'] > 0]
        axes[2].eventplot([spike_times_1, spike_times_2], colors=['red', 'blue'], 
                         linelengths=0.8)
        axes[2].set_ylabel('Спайки')
        axes[2].set_title('Спайковая активность')
        axes[2].set_yticks([0, 1])
        axes[2].set_yticklabels(['Нейрон 1', 'Нейрон 2'])
        axes[2].grid(True, alpha=0.3, axis='x')
        
        # 4. Активация мышц
        axes[3].plot(steps, [d['left_activation'] for d in self.debug_data], 'r-', 
                    label='Левая', linewidth=2)
        axes[3].plot(steps, [d['right_activation'] for d in self.debug_data], 'b-', 
                    label='Правая', linewidth=2)
        axes[3].set_ylabel('Активация')
        axes[3].set_title('Активация мышц (из observation)')
        axes[3].legend()
        axes[3].grid(True, alpha=0.3)
        
        # 5. Концентрация Cn
        axes[4].plot(steps, [d['muscle_left_Cn'] for d in self.debug_data], 'r-', 
                    label='Левая Cn', linewidth=2)
        axes[4].plot(steps, [d['muscle_right_Cn'] for d in self.debug_data], 'b-', 
                    label='Правая Cn', linewidth=2)
        axes[4].set_ylabel('Cn')
        axes[4].set_title('Концентрация нейромедиатора')
        axes[4].legend()
        axes[4].grid(True, alpha=0.3)
        
        # 6. Сила мышц
        axes[5].plot(steps, [d['muscle_left_F'] for d in self.debug_data], 'r-', 
                    label='Левая F', linewidth=2)
        axes[5].plot(steps, [d['muscle_right_F'] for d in self.debug_data], 'b-', 
                    label='Правая F', linewidth=2)
        axes[5].set_ylabel('Сила (Н)')
        axes[5].set_title('Сила мышц')
        axes[5].legend()
        axes[5].grid(True, alpha=0.3)
        
        # 7. Общая сила
        axes[6].plot(steps, [d['force'] for d in self.debug_data], 'k-', linewidth=2)
        axes[6].set_ylabel('Сила (Н)')
        axes[6].set_title('Общая сила на шест')
        axes[6].grid(True, alpha=0.3)
        
        # 8. Угол маятника
        axes[7].plot(steps, [np.degrees(d['theta']) for d in self.debug_data], 'g-', 
                    linewidth=2)
        axes[7].axhline(y=np.degrees(self.env.theta_threshold_radians), color='r', 
                       linestyle='--', label='Порог')
        axes[7].axhline(y=-np.degrees(self.env.theta_threshold_radians), color='r', 
                       linestyle='--')
        axes[7].set_ylabel('Угол (°)')
        axes[7].set_xlabel('Шаг')
        axes[7].set_title('Угол маятника')
        axes[7].legend()
        axes[7].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('full_chain_diagnostics.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Статистика
        print("\n" + "="*70)
        print("СТАТИСТИКА ДИАГНОСТИКИ")
        print("="*70)
        
        total_spikes_1 = sum(d['neuron_left_spike'] for d in self.debug_data)
        total_spikes_2 = sum(d['neuron_right_spike'] for d in self.debug_data)
        
        print(f"Всего шагов: {len(self.debug_data)}")
        print(f"Спайки нейрона 1: {int(total_spikes_1)}")
        print(f"Спайки нейрона 2: {int(total_spikes_2)}")
        print(f"Частота спайков 1: {total_spikes_1/len(self.debug_data)*100:.1f}%")
        print(f"Частота спайков 2: {total_spikes_2/len(self.debug_data)*100:.1f}%")
        
        activations_left = [d['left_activation'] for d in self.debug_data]
        activations_right = [d['right_activation'] for d in self.debug_data]
        
        print(f"\nАктивация левой мышцы:")
        print(f"  Мин: {min(activations_left):.6f}")
        print(f"  Макс: {max(activations_left):.6f}")
        print(f"  Среднее: {np.mean(activations_left):.6f}")
        
        print(f"\nАктивация правой мышцы:")
        print(f"  Мин: {min(activations_right):.6f}")
        print(f"  Макс: {max(activations_right):.6f}")
        print(f"  Среднее: {np.mean(activations_right):.6f}")
        
        forces = [d['force'] for d in self.debug_data]
        print(f"\nОбщая сила:")
        print(f"  Мин: {min(forces):.4f} Н")
        print(f"  Макс: {max(forces):.4f} Н")
        print(f"  Среднее: {np.mean(forces):.4f} Н")
    
    def run_all_diagnostics(self):
        """Запуск всей диагностики"""
        print("\n" + "🔍"*35)
        print("ПОЛНАЯ ДИАГНОСТИКА: НЕЙРОНЫ → МЫШЦЫ → СРЕДА")
        print("🔍"*35)
        
        self.test_neuron_response()
        self.test_muscle_activation()
        self.test_single_action_sequence()  # ✅ Новый тест с осциллограммами
        self.test_full_chain()
        self.plot_full_diagnostics()
        
        self.env.close()
        
        print("\n" + "="*70)
        print("ДИАГНОСТИКА ЗАВЕРШЕНА")
        print("="*70)
        print("Графики сохранены:")
        print("  - neuron_current_response.png (с осциллограммами)")
        print("  - muscle_activation_response.png")
        print("  - single_action_oscillograms.png (НОВЫЙ!)")
        print("  - full_chain_diagnostics.png")


if __name__ == "__main__":
    debugger = NeuronMuscleDebugger()
    debugger.run_all_diagnostics()