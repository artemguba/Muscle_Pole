import torch
import numpy as np
from environment import MusclePoleEnvWithData
from agents import PPOAgent, MuscleControlAgent
from visualizer import plot_learning_curves, plot_reward_vs_step

def train_ppo(total_steps=100000):  # ✅ Увеличили шаги
    print("Обучение PPO агента...")
    env = MusclePoleEnvWithData(render_mode=None, include_muscle_state=True)
    agent = PPOAgent(env, lr=1e-4, update_epochs=4, batch_size=256, entropy_coef=0.01)
    
    state = env.reset()
    episode_reward = 0
    step_count = 0
    episode_count = 0
    episode_rewards = []
    step_rewards = []
    moving_avg_rewards = []
    window_size = 20  # ✅ Увеличили окно

    best_reward = -float('inf')
    patience = 0
    max_patience = 50  # ✅ Ранняя остановка

    while step_count < total_steps:
        action, log_prob, value = agent.select_action(state)
        next_state, reward, terminated, truncated, info = env.step(int(action))
        
        agent.store_transition(state, action, log_prob, value, reward, terminated)
        state = next_state
        episode_reward += reward
        step_count += 1
        step_rewards.append(reward)

        if terminated or truncated:
            last_value = 0
            agent.update(last_value=last_value)
            episode_count += 1
            episode_rewards.append(episode_reward)
            moving_avg = np.mean(episode_rewards[-window_size:]) if episode_count >= window_size else np.mean(episode_rewards)
            moving_avg_rewards.append(moving_avg)
            
            # ✅ Проверка на улучшение
            if moving_avg > best_reward:
                best_reward = moving_avg
                patience = 0
                # Сохранение лучшей модели
                torch.save(agent.network.state_dict(), 'best_ppo_model.pth')
            else:
                patience += 1
            
            if episode_count % 10 == 0:
                print(f"Эпизод: {episode_count}, Награда: {episode_reward:.2f}, "
                      f"Средняя: {moving_avg:.2f}, Лучшая: {best_reward:.2f}, "
                      f"Шаги без падения: {env.steps_without_falling}")
            
            # ✅ Ранняя остановка
            if patience >= max_patience:
                print(f"Ранняя остановка на эпизодe {episode_count}")
                break
            
            state = env.reset()
            episode_reward = 0
            agent.reset_buffer()

    env.close()
    plot_learning_curves(episode_rewards, [len(episode_rewards)]*len(episode_rewards), moving_avg_rewards)
    plot_reward_vs_step(step_rewards)
    return agent


def train_dqn(episodes=2000):  # ✅ Увеличили эпизоды
    print("Обучение DQN агента...")
    env = MusclePoleEnvWithData(render_mode=None, include_muscle_state=True)
    state_dim = env.observation_space.shape[0]
    agent = MuscleControlAgent(input_size=state_dim, hidden_size1=128, hidden_size2=64)
    
    rewards = []
    best_reward = -float('inf')
    
    for episode in range(episodes):
        state = env.reset()
        agent.reset_neurons()
        total_reward = 0
        done = False
        while not done:
            action, _ = agent.get_action(state)
            next_state, reward, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
            
            agent.remember(state, action, reward, next_state, done)
            loss = agent.replay(batch_size=64)
            state = next_state
            total_reward += reward
            agent.step_count += 1
            
            if agent.step_count % agent.target_update_freq == 0:
                agent.update_target_network()
        
        agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)
        rewards.append(total_reward)
        
        if total_reward > best_reward:
            best_reward = total_reward
            torch.save(agent.ann.state_dict(), 'best_dqn_model.pth')
        
        if episode % 10 == 0:
            avg_reward = np.mean(rewards[-10:]) if len(rewards) >= 10 else np.mean(rewards)
            print(f"Episode: {episode+1}, Reward: {total_reward:.2f}, "
                  f"Avg(10): {avg_reward:.2f}, Epsilon: {agent.epsilon:.4f}, "
                  f"Best: {best_reward:.2f}")
    
    env.close()
    plot_learning_curves(rewards, [episodes]*len(rewards))
    return agent


if __name__ == "__main__":
    # ✅ ВЫБЕРИТЕ ТОЛЬКО ОДИН МЕТОД!
    
    # Для DQN:
    # train_dqn(episodes=2000)
    
    # Для PPO (рекомендуется):
    train_ppo(total_steps=100000)