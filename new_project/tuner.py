import numpy as np
import torch
from sklearn.model_selection import ParameterGrid
import random
from agents import PPOAgent
from environment import MusclePoleEnvWithData
from visualizer import plot_hyperparameter_results

class PPOHyperparameterTuner:
    def __init__(self, env_creator, default_params=None):
        self.env_creator = env_creator
        self.default_params = default_params or {
            'lr': 3e-4, 'clip_epsilon': 0.2, 'entropy_coef': 0.01,
            'gamma': 0.99, 'gae_lambda': 0.95, 'update_epochs': 4,
            'batch_size': 512, 'hidden_size': 256
        }
        self.param_grid = {
            'lr': [1e-5, 3e-5, 1e-4, 3e-4, 1e-3],
            'clip_epsilon': [0.1, 0.2, 0.3],
            'entropy_coef': [0.001, 0.01, 0.1],
            'gamma': [0.95, 0.98, 0.99, 0.995, 0.999],
            'hidden_size': [128, 256, 512]
        }
        self.results = []
        self.best_params = None
        self.best_reward = -np.inf

    def evaluate_parameters(self, params, total_steps=5000, eval_episodes=5):
        env = self.env_creator()
        agent = PPOAgent(env, **params)
        # Упрощенный цикл обучения для оценки
        state = env.reset()
        episode_reward = 0
        for _ in range(total_steps):
            action, log_prob, value = agent.select_action(state)
            state, reward, terminated, _, _ = env.step(action)
            agent.store_transition(state, action, log_prob, value, reward, terminated)
            episode_reward += reward
            if terminated:
                agent.update(last_value=0)
                state = env.reset()
                agent.reset_buffer()
        
        eval_rewards = []
        for _ in range(eval_episodes):
            state = env.reset()
            ep_reward = 0
            terminated = False
            while not terminated:
                action, _, _ = agent.select_action(state)
                state, reward, terminated, _, _ = env.step(action)
                ep_reward += reward
            eval_rewards.append(ep_reward)
        
        env.close()
        return np.mean(eval_rewards)

    def random_search(self, n_trials=15, total_steps=3000, eval_episodes=3):
        print("Starting random search...")
        for i in range(n_trials):
            params = {}
            for key, values in self.param_grid.items():
                params[key] = random.choice(values)
            print(f"Trial {i+1}/{n_trials}: {params}")
            full_params = self.default_params.copy()
            full_params.update(params)
            reward = self.evaluate_parameters(full_params, total_steps, eval_episodes)
            self.results.append({'params': full_params, 'reward': reward})
            print(f"Reward: {reward:.2f}")
            if reward > self.best_reward:
                self.best_reward = reward
                self.best_params = full_params
                print(f"New best reward: {reward:.2f}")
        
        plot_hyperparameter_results(self.results, self.best_reward)
        return self.best_params