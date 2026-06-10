import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
from collections import deque
import random
import torch.nn.functional as F
from neurons import SimpleLIFNeuron

class ActorCritic(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_size=256):
        super(ActorCritic, self).__init__()
        self.common = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.Tanh(),  # ✅ Tanh вместо ReLU для стабильности
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh()
        )
        self.actor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, output_dim),
            nn.Softmax(dim=-1)
        )
        self.critic = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )
        self.apply(self.init_weights)

    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('tanh'))
            nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = self.common(x)
        return self.actor(x), self.critic(x)


class PPOAgent:
    def __init__(self, env, gamma=0.99, lr=1e-4, clip_epsilon=0.2,  # ✅ LR уменьшен
                 entropy_coef=0.01, update_epochs=4, batch_size=256,  # ✅ Batch уменьшен
                 gae_lambda=0.95, hidden_size=256):
        self.env = env
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.update_epochs = update_epochs
        self.batch_size = batch_size
        self.gae_lambda = gae_lambda
        self.input_dim = self.env.observation_space.shape[0]
        self.output_dim = self.env.action_space.n
        self.network = ActorCritic(self.input_dim, self.output_dim, hidden_size)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr, eps=1e-5)
        
        self.state_mean = np.zeros(self.input_dim, dtype=np.float32)
        self.state_std = np.ones(self.input_dim, dtype=np.float32)
        self.state_sum = np.zeros(self.input_dim, dtype=np.float32)
        self.state_sq_sum = np.zeros(self.input_dim, dtype=np.float32)
        self.state_count = 1e-4
        self.reset_buffer()

    def reset_buffer(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        self.values = []
        self.terminated = []

    def normalize_state(self, state):
        self.state_count += 1
        self.state_sum += state
        self.state_sq_sum += state ** 2
        self.state_mean = self.state_sum / self.state_count
        variance = self.state_sq_sum / self.state_count - self.state_mean**2
        self.state_std = np.sqrt(np.maximum(variance, 1e-8))
        return (state - self.state_mean) / (self.state_std + 1e-8)

    def select_action(self, state):
        state = self.normalize_state(state)
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            action_probs, value = self.network(state_tensor)
        dist = Categorical(action_probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.item(), log_prob.item(), value.item()

    def store_transition(self, state, action, log_prob, value, reward, terminated):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.terminated.append(terminated)

    def compute_advantages(self, last_value=0):
        rewards = np.array(self.rewards)
        terminated = np.array(self.terminated)
        values = np.array(self.values + [last_value])
        deltas = rewards + self.gamma * values[1:] * (1 - terminated) - values[:-1]
        advantages = np.zeros_like(rewards)
        advantage = 0
        for t in reversed(range(len(rewards))):
            advantage = deltas[t] + self.gamma * self.gae_lambda * (1 - terminated[t]) * advantage
            advantages[t] = advantage
        # ✅ Мягкая нормализация
        if advantages.std() > 1e-8:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        returns = advantages + values[:-1]
        return advantages, returns

    def update(self, last_value=0):
        if len(self.states) == 0:
            return
        
        normalized_states = [self.normalize_state(s) for s in self.states]
        states = torch.FloatTensor(np.array(normalized_states))
        actions = torch.LongTensor(self.actions)
        old_log_probs = torch.FloatTensor(self.log_probs)
        old_values = torch.FloatTensor(self.values)
        advantages, returns = self.compute_advantages(last_value)
        advantages = torch.FloatTensor(advantages)
        returns = torch.FloatTensor(returns)

        for epoch in range(self.update_epochs):
            indices = torch.randperm(len(states))
            for start in range(0, len(states), self.batch_size):
                end = start + self.batch_size
                idx = indices[start:end]
                batch_states = states[idx]
                batch_actions = actions[idx]
                batch_old_log_probs = old_log_probs[idx]
                batch_returns = returns[idx]
                batch_advantages = advantages[idx]

                new_policy, new_values = self.network(batch_states)
                dist = Categorical(new_policy)
                new_log_probs = dist.log_prob(batch_actions)
                ratios = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratios * batch_advantages
                surr2 = torch.clamp(ratios, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                v_pred = new_values.view(-1)
                v_tgt = batch_returns.view(-1)
                critic_loss = nn.SmoothL1Loss()(v_pred, v_tgt)
                entropy = dist.entropy().mean()
                total_loss = actor_loss + 0.5 * critic_loss - self.entropy_coef * entropy  # ✅ Баланс потерь

                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                self.optimizer.step()


class ANN(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size):
        super(ANN, self).__init__()
        self.layer1 = nn.Linear(input_size, hidden_size1)
        self.layer2 = nn.Linear(hidden_size1, hidden_size2)
        self.output_layer = nn.Linear(hidden_size2, output_size)
        self.activation = nn.Tanh()  # ✅ Tanh для стабильности

    def forward(self, x):
        x = self.activation(self.layer1(x))
        x = self.activation(self.layer2(x))
        return self.output_layer(x)


class MuscleControlAgent:
    def __init__(self, input_size, hidden_size1=128, hidden_size2=64):
        self.ann = ANN(input_size, hidden_size1, hidden_size2, 2)
        self.ann_target = ANN(input_size, hidden_size1, hidden_size2, 2)
        self.ann_target.load_state_dict(self.ann.state_dict())
        
        self.lif_flexor = SimpleLIFNeuron(tau=10.0, threshold=0.2)
        self.lif_extensor = SimpleLIFNeuron(tau=10.0, threshold=0.2)
        
        self.optimizer = optim.Adam(self.ann.parameters(), lr=5e-5, eps=1e-5)  # ✅ LR уменьшен
        self.memory = deque(maxlen=10000)
        self.epsilon = 1.0
        self.epsilon_min = 0.05  # ✅ Выше минимальный epsilon
        self.epsilon_decay = 0.995
        self.target_update_freq = 100
        self.step_count = 0

    def get_action(self, state):
        if np.random.rand() < self.epsilon:
            return int(np.random.choice([0, 1])), None  # ✅ Гарантируем int
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        ann_output = self.ann(state_tensor).squeeze(0).detach()
        
        flexor_spike = self.lif_flexor.step(ann_output[0].item(), dt=0.02)
        extensor_spike = self.lif_extensor.step(ann_output[1].item(), dt=0.02)
        
        if flexor_spike and not extensor_spike:
            action = 0
        elif extensor_spike and not flexor_spike:
            action = 1
        else:
            action = np.random.choice([0, 1])
        return int(action), ann_output

    def reset_neurons(self):
        self.lif_flexor.reset()
        self.lif_extensor.reset()

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def replay(self, batch_size, gamma=0.99):
        if len(self.memory) < batch_size:
            return 0.0
        
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.BoolTensor(dones)

        q_values = self.ann(states)
        current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        with torch.no_grad():
            next_q_values = self.ann_target(next_states)
            max_next_q = next_q_values.max(1)[0]
            target_q = rewards + gamma * max_next_q * (~dones)
        
        loss = F.smooth_l1_loss(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.ann.parameters(), 1.0)
        self.optimizer.step()
        return loss.item()

    def update_target_network(self):
        self.ann_target.load_state_dict(self.ann.state_dict())