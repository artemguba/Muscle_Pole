import numpy as np
from models import HillTypeMuscle
from environment import MusclePoleEnvWithData
from agents import PPOAgent
from visualizer import plot_muscle_characteristics, plot_muscle_pole_dynamics, plot_lif_activity

def test_muscle_model():
    """Тест модели Хилла"""
    muscle = HillTypeMuscle(F_max=1000, L_opt=0.15, V_max=6.0)
    muscle.reset()
    plot_muscle_characteristics(muscle)

def test_env_dynamics():
    """Тест среды со случайными действиями"""
    env = MusclePoleEnvWithData(render_mode=None, include_muscle_state=True)
    state = env.reset()
    for _ in range(500):
        action = env.action_space.sample()
        state, reward, terminated, _, _ = env.step(action)
        if terminated:
            state = env.reset()
    plot_muscle_pole_dynamics(env, title="Случайная политика")
    env.close()

def test_trained_agent():
    """Тест обученного агента (требуется предварительно обученная модель)"""
    env = MusclePoleEnvWithData(render_mode=None, include_muscle_state=True)
    # Здесь должна быть загрузка весов агента
    # agent = PPOAgent(env)
    # agent.network.load_state_dict(torch.load('best_model.pth'))
    
    state = env.reset()
    for _ in range(500):
        # action, _, _ = agent.select_action(state)
        action = env.action_space.sample() # Заглушка
        state, reward, terminated, _, _ = env.step(action)
        if terminated:
            state = env.reset()
    
    plot_muscle_pole_dynamics(env, title="Обученный агент")
    env.close()

if __name__ == "__main__":
    test_muscle_model()
    test_env_dynamics()
    # test_trained_agent()
    print("Все тесты завершены!")