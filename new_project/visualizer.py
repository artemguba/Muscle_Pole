import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def plot_muscle_characteristics(muscle):
    """Визуализация характеристик мышцы Хилла (из Untitled.txt)"""
    plt.figure(figsize=(12, 8))
    
    lengths = np.linspace(0.1, 0.2, 100)
    fl_values = [muscle.force_length(L) for L in lengths]
    plt.subplot(2, 2, 1)
    plt.plot(lengths, fl_values)
    plt.title('Характеристика Сила-Длина (F_L)')
    plt.xlabel('Длина CE элемента (м)')
    plt.ylabel('Нормализованная сила')
    plt.grid(True)
    
    velocities = np.linspace(-6.0, 0, 100)
    fv_short = [muscle.force_velocity(v) / muscle.F_max for v in velocities]
    plt.subplot(2, 2, 2)
    plt.plot(velocities, fv_short)
    plt.title('Сила-Скорость (Укорочение)')
    plt.xlabel('Скорость (м/с)')
    plt.ylabel('Нормализованная сила')
    plt.grid(True)
    
    velocities = np.linspace(0, 6.0, 100)
    fv_lengthen = [muscle.force_velocity(v) / muscle.F_max for v in velocities]
    plt.subplot(2, 2, 3)
    plt.plot(velocities, fv_lengthen)
    plt.title('Сила-Скорость (Удлинение)')
    plt.xlabel('Скорость (м/с)')
    plt.ylabel('Нормализованная сила')
    plt.grid(True)
    
    pe_values = [muscle.parallel_elastic(L) for L in lengths]
    plt.subplot(2, 2, 4)
    plt.plot(lengths, pe_values)
    plt.title('Параллельный упругий элемент (PE)')
    plt.xlabel('Длина (м)')
    plt.ylabel('Сила (Н)')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('muscle_characteristics.png')
    plt.show()

def plot_learning_curves(episode_rewards, episode_lengths, moving_avg_rewards=None):
    """Визуализация кривых обучения (из test_muscle_pole_env.txt и ANN_RL.txt)"""
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(episode_rewards, marker='o', alpha=0.6)
    if moving_avg_rewards is not None:
        plt.plot(moving_avg_rewards, 'r-', linewidth=2, label='Moving Avg')
        plt.legend()
    plt.title('Episode Rewards')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(episode_lengths, marker='o')
    plt.title('Episode Lengths')
    plt.xlabel('Episode')
    plt.ylabel('Length (steps)')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('learning_curves.png')
    plt.show()

def plot_muscle_pole_dynamics(env, title="Динамика системы"):
    """Визуализация динамики шеста и мышц (из ANN_RL.txt)"""
    if not hasattr(env, 'episode_data') or not env.episode_data:
        print("Нет данных для визуализации")
        return

    data = env.episode_data
    time_steps = np.arange(len(data)) * env.tau
    thetas = np.degrees([d['theta'] for d in data])
    forces = [d['force'] for d in data]
    left_activations = [d['left_activation'] for d in data]
    right_activations = [d['right_activation'] for d in data]
    spikes1 = [d['spike1'] for d in data]
    spikes2 = [d['spike2'] for d in data]
    V1 = [d['V1'] for d in data]
    V2 = [d['V2'] for d in data]

    plt.figure(figsize=(12, 12))
    
    plt.subplot(5, 1, 1)
    plt.plot(time_steps, thetas, 'b-', linewidth=2)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    plt.title(f'{title}: Угол стержня')
    plt.ylabel('Угол (градусы)')
    plt.grid(True)
    
    plt.subplot(5, 1, 2)
    plt.plot(time_steps, forces, 'g-', linewidth=2)
    plt.ylabel('Сила (Н)')
    plt.grid(True)
    
    plt.subplot(5, 1, 3)
    plt.plot(time_steps, left_activations, 'r-', label='Левая мышца')
    plt.plot(time_steps, right_activations, 'b-', label='Правая мышца')
    plt.ylabel('Активация')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(5, 1, 4)
    plt.plot(time_steps, V1, 'r-', label='Нейрон 1 (V)')
    plt.plot(time_steps, V2, 'b-', label='Нейрон 2 (V)')
    plt.ylabel('Мембранный потенциал (мВ)')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(5, 1, 5)
    spike_times1 = time_steps[np.array(spikes1) > 0]
    spike_times2 = time_steps[np.array(spikes2) > 0]
    plt.eventplot([spike_times1, spike_times2], colors=['red', 'blue'], linelengths=0.8)
    plt.xlabel('Время (сек)')
    plt.ylabel('Спайки')
    plt.yticks([0, 1], ['Нейрон 1', 'Нейрон 2'])
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('muscle_pole_dynamics.png')
    plt.show()

    # Фазовый портрет
    plt.figure(figsize=(10, 6))
    theta_dots = [d['theta_dot'] for d in data]
    plt.plot(thetas, theta_dots, 'b-')
    plt.scatter(thetas[0], theta_dots[0], c='g', s=100, label='Начало')
    plt.scatter(thetas[-1], theta_dots[-1], c='r', s=100, label='Конец')
    plt.title('Фазовый портрет системы')
    plt.xlabel('Угол (градусы)')
    plt.ylabel('Угловая скорость (рад/с)')
    plt.grid(True)
    plt.legend()
    plt.savefig('phase_portrait.png')
    plt.show()

def plot_lif_activity(time, input_current, V1, V2, spikes1, spikes2, threshold):
    """Визуализация активности LIF нейронов (из ANN_RL.txt)"""
    plt.figure(figsize=(15, 10))
    
    plt.subplot(4, 1, 1)
    plt.plot(time, input_current, 'b-', linewidth=2)
    plt.title('Входные прямоугольные импульсы')
    plt.ylabel('Ток (мкА)')
    plt.grid(True)
    
    plt.subplot(4, 1, 2)
    plt.plot(time, V1, 'r-', label='Нейрон 1')
    plt.plot(time, V2, 'b-', label='Нейрон 2')
    plt.axhline(y=threshold, color='g', linestyle='--', label='Порог')
    plt.title('Мембранные потенциалы')
    plt.ylabel('Напряжение (мВ)')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(4, 1, 3)
    spike_times1 = time[spikes1 > 0]
    spike_times2 = time[spikes2 > 0]
    plt.eventplot([spike_times1, spike_times2], colors=['red', 'blue'], linelengths=0.8)
    plt.title('Спайковая активность')
    plt.ylabel('Спайки')
    plt.yticks([0, 1], ['Нейрон 1', 'Нейрон 2'])
    
    plt.subplot(4, 1, 4)
    bins = np.linspace(0, time[-1], 50)
    plt.hist(spike_times1, bins=bins, color='red', alpha=0.7, label='Нейрон 1')
    plt.hist(spike_times2, bins=bins, color='blue', alpha=0.7, label='Нейрон 2')
    plt.title('Частота спайков')
    plt.xlabel('Время (сек)')
    plt.ylabel('Количество спайков')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('lif_neuron_activity.png')
    plt.show()

def plot_hyperparameter_results(results, best_reward):
    """Визуализация результатов поиска гиперпараметров (из ANN_RL.txt)"""
    if not results:
        print("No results to plot")
        return
    rewards = [r['reward'] for r in results]
    plt.figure(figsize=(10, 6))
    plt.plot(rewards, 'o-')
    plt.axhline(y=best_reward, color='r', linestyle='--', label=f'Best: {best_reward:.2f}')
    plt.xlabel('Trial')
    plt.ylabel('Reward')
    plt.title('Hyperparameter Tuning Results')
    plt.legend()
    plt.grid(True)
    plt.savefig('hyperparameter_tuning_results.png')
    plt.show()

def plot_reward_vs_step(step_rewards, window_size=100):
    """Анализ зависимости награды от шага (из ANN_RL.txt)"""
    steps = np.arange(len(step_rewards))
    smoothed_rewards = np.convolve(step_rewards, np.ones(window_size)/window_size, mode='valid')
    smoothed_steps = steps[window_size-1:]
    
    plt.figure(figsize=(12, 6))
    plt.plot(steps, step_rewards, 'b-', alpha=0.3, label='Награда за шаг')
    plt.plot(smoothed_steps, smoothed_rewards, 'r-', linewidth=2, label=f'Среднее за {window_size} шагов')
    plt.xlabel('Шаг обучения')
    plt.ylabel('Награда')
    plt.title('Зависимость награды от шага обучения')
    plt.legend()
    plt.grid(True)
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    plt.savefig('reward_vs_step_analysis.png')
    plt.show()