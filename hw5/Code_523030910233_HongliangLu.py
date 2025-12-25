"""
Actor-Critic Methods Implementation
A3C and PPO for Continuous Control in Pendulum Environment
Author: 523030910233 Hongliang Lu
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import seaborn as sns
from collections import deque
import threading
import multiprocessing as mp
from tqdm import tqdm
import os
import time
import random
from PIL import Image

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def get_device():
    """获取可用设备：优先MPS（Apple Silicon），其次CUDA，最后CPU"""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)
device = get_device()
print(f"使用设备: {device}")


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mean = nn.Linear(hidden_dim, action_dim)
        self.fc_std = nn.Linear(hidden_dim, action_dim)
        
        nn.init.orthogonal_(self.fc1.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc2.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc_mean.weight, gain=0.01)
        nn.init.orthogonal_(self.fc_std.weight, gain=1.0)
    
    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        mean = self.fc_mean(x)
        std = F.softplus(self.fc_std(x)) + 0.1
        return mean, std
    
    def get_action(self, state, deterministic=False):
        mean, std = self.forward(state)
        if deterministic:
            action_raw = mean
        else:
            dist = torch.distributions.Normal(mean, std)
            action_raw = dist.sample()
        
        action = torch.tanh(action_raw) * 2.0
        return action
    
    def get_action_and_log_prob(self, state):
        mean, std = self.forward(state)
        dist = torch.distributions.Normal(mean, std)
        action_raw = dist.sample()
        action = torch.tanh(action_raw) * 2.0
        
        log_prob = dist.log_prob(action_raw)
        log_prob -= torch.log(2.0 * (1 - torch.tanh(action_raw).pow(2)) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        
        return action, log_prob
    
    def evaluate_action(self, state, action):
        mean, std = self.forward(state)
        dist = torch.distributions.Normal(mean, std)
        action_normalized = torch.clamp(action / 2.0, -0.999, 0.999)
        action_raw = torch.atanh(action_normalized)
        log_prob = dist.log_prob(action_raw)
        log_prob -= torch.log(2.0 * (1 - action_normalized.pow(2)) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return log_prob

class Critic(nn.Module):
    def __init__(self, state_dim, hidden_dim=256):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        
        nn.init.orthogonal_(self.fc1.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc2.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc3.weight, gain=1.0)
    
    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        value = self.fc3(x)
        return value


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(ActorCritic, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mean = nn.Linear(hidden_dim, action_dim)
        self.fc_std = nn.Linear(hidden_dim, action_dim)
        self.fc_value = nn.Linear(hidden_dim, 1)
        
        nn.init.orthogonal_(self.fc1.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc2.weight, gain=np.sqrt(2))
        nn.init.orthogonal_(self.fc_mean.weight, gain=0.01)
        nn.init.orthogonal_(self.fc_std.weight, gain=1.0)
        nn.init.orthogonal_(self.fc_value.weight, gain=1.0)
    
    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        mean = self.fc_mean(x)
        std = F.softplus(self.fc_std(x)) + 0.1
        value = self.fc_value(x)
        return mean, std, value
    
    def get_action(self, state, deterministic=False):
        mean, std, value = self.forward(state)
        if deterministic:
            action_raw = mean
        else:
            dist = torch.distributions.Normal(mean, std)
            action_raw = dist.sample()
        
        action = torch.tanh(action_raw) * 2.0
        return action, value
    
    def evaluate_action(self, state, action):
        mean, std, value = self.forward(state)
        dist = torch.distributions.Normal(mean, std)
        action_normalized = torch.clamp(action / 2.0, -0.999, 0.999)
        action_raw = torch.atanh(action_normalized)
        log_prob = dist.log_prob(action_raw)
        log_prob -= torch.log(2.0 * (1 - action_normalized.pow(2)) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        return log_prob, value, entropy


class A3CWorker(mp.Process):
    def __init__(self, worker_id, global_model, optimizer, global_ep_count, 
                 global_ep_reward, result_queue, max_episodes, gamma=0.99, 
                 gae_lambda=0.95, update_interval=20, entropy_coef=0.05, 
                 value_loss_coef=0.5, max_grad_norm=0.5):
        super(A3CWorker, self).__init__()
        self.worker_id = worker_id
        self.global_model = global_model
        self.optimizer = optimizer
        self.global_ep_count = global_ep_count
        self.global_ep_reward = global_ep_reward
        self.result_queue = result_queue
        self.max_episodes = max_episodes
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.update_interval = update_interval
        self.entropy_coef = entropy_coef
        self.value_loss_coef = value_loss_coef
        self.max_grad_norm = max_grad_norm
    
    def run(self):
        env = gym.make('Pendulum-v1')
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        local_model = ActorCritic(state_dim, action_dim)
        
        while self.global_ep_count.value < self.max_episodes:
            local_model.load_state_dict(self.global_model.state_dict())
            states, actions, rewards, log_probs, values, dones = [], [], [], [], [], []
            state, _ = env.reset()
            episode_reward = 0
            done = False
            step_count = 0
            
            while not done:
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                
                with torch.no_grad():
                    mean, std, value = local_model(state_tensor)
                    dist = torch.distributions.Normal(mean, std)
                    action_raw = dist.sample()
                    action = torch.tanh(action_raw) * 2.0
                    log_prob = dist.log_prob(action_raw)
                    action_normalized = action / 2.0
                    log_prob -= torch.log(2.0 * (1 - action_normalized.pow(2)) + 1e-6)
                    log_prob = log_prob.sum(dim=-1, keepdim=True)
                
                next_state, reward, terminated, truncated, _ = env.step(action.detach().numpy()[0])
                done = terminated or truncated
                
                states.append(state)
                actions.append(action.detach())
                rewards.append(reward)
                log_probs.append(log_prob.detach())
                values.append(value.detach())
                dones.append(done)
                
                state = next_state
                episode_reward += reward
                step_count += 1
                
                if step_count % self.update_interval == 0 or done:
                    self._update_global_model(local_model, states, actions, rewards,
                                            log_probs, values, dones, next_state, done)
                    states, actions, rewards, log_probs, values, dones = [], [], [], [], [], []
            
            with self.global_ep_count.get_lock():
                self.global_ep_count.value += 1
                current_episode = self.global_ep_count.value
            
            with self.global_ep_reward.get_lock():
                self.global_ep_reward.value = episode_reward
            
            self.result_queue.put((current_episode, episode_reward))
        
        env.close()
    
    def _update_global_model(self, local_model, states, actions, rewards,
                            log_probs, values, dones, next_state, done):
        if len(states) == 0:
            return
        
        states_tensor = torch.FloatTensor(np.array(states))
        actions_tensor = torch.stack(actions)
        rewards_tensor = torch.FloatTensor(rewards)
        values_tensor = torch.stack(values).squeeze()
        returns = []
        if done:
            next_value = 0
        else:
            next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0)
            with torch.no_grad():
                _, _, next_value = local_model(next_state_tensor)
                next_value = next_value.item()
        
        advantages = []
        gae = 0
        for i in reversed(range(len(rewards))):
            if i == len(rewards) - 1:
                next_v = next_value
            else:
                next_v = values_tensor[i + 1].item()
            
            delta = rewards[i] + self.gamma * next_v - values_tensor[i].item()
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + values_tensor[i].item())
        
        returns_tensor = torch.FloatTensor(returns)
        advantages_tensor = torch.FloatTensor(advantages)
        advantages_tensor = (advantages_tensor - advantages_tensor.mean()) / (advantages_tensor.std() + 1e-8)
        
        log_probs_new, values_new, entropy = local_model.evaluate_action(states_tensor, actions_tensor)
        
        actor_loss = -(log_probs_new.squeeze() * advantages_tensor).mean()
        critic_loss = F.mse_loss(values_new.squeeze(), returns_tensor)
        entropy_loss = -entropy.mean()
        
        total_loss = (actor_loss + 
                     self.value_loss_coef * critic_loss + 
                     self.entropy_coef * entropy_loss)
        
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(local_model.parameters(), self.max_grad_norm)
        
        for local_param, global_param in zip(local_model.parameters(),
                                             self.global_model.parameters()):
            if global_param.grad is not None:
                return
            global_param._grad = local_param.grad
        
        self.optimizer.step()


class A3CAgent:
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, 
                 gae_lambda=0.95, n_workers=4, device=None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.n_workers = n_workers
        self.device = device if device is not None else get_device()
        
        self.global_actor = ActorCritic(state_dim, action_dim)
        self.global_critic = None
        self.global_actor.share_memory()
        
        self.global_actor_optimizer = optim.Adam(self.global_actor.parameters(), lr=lr)
        self.global_critic_optimizer = None
        
        self.global_ep_count = mp.Value('i', 0)
        self.global_ep_reward = mp.Value('d', 0.0)
        self.result_queue = mp.Queue()
        
        self.episode_rewards = []
        self.episode_lengths = []
    
    def train(self, env=None, n_episodes=1000, max_steps=200):
        print(f"开始训练A3C (使用{self.n_workers}个Worker进程)...")
        workers = []
        for worker_id in range(self.n_workers):
            worker = A3CWorker(
                worker_id=worker_id,
                global_model=self.global_actor,
                optimizer=self.global_actor_optimizer,
                global_ep_count=self.global_ep_count,
                global_ep_reward=self.global_ep_reward,
                result_queue=self.result_queue,
                max_episodes=n_episodes,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda
            )
            worker.start()
            workers.append(worker)
        
        episode_rewards = []
        pbar = tqdm(total=n_episodes, desc="A3C Training")
        
        while self.global_ep_count.value < n_episodes:
            if not self.result_queue.empty():
                episode, reward = self.result_queue.get()
                episode_rewards.append(reward)
                pbar.update(1)
                
                if episode % 100 == 0:
                    avg_reward = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards)
                    pbar.set_postfix({'Avg Reward': f'{avg_reward:.2f}'})
        
        pbar.close()
        
        for worker in workers:
            worker.join()
        
        self.episode_rewards = episode_rewards
        self.episode_lengths = [0] * len(episode_rewards)
        
        print(f"训练完成！最后100轮平均奖励: {np.mean(episode_rewards[-100:]):.2f}")
        
        self.global_actor = self.global_actor.to(self.device)
        
        return episode_rewards, self.episode_lengths


class PPOAgent:
    def __init__(self, state_dim, action_dim, lr_actor=3e-4, lr_critic=3e-4,
                 gamma=0.99, gae_lambda=0.95, clip_epsilon=0.2, 
                 n_epochs=4, batch_size=64, device=None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.device = device if device is not None else get_device()
        
        self.actor = Actor(state_dim, action_dim).to(self.device)
        self.critic = Critic(state_dim).to(self.device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
        
        self.episode_rewards = []
        self.episode_lengths = []
    
    def compute_gae(self, rewards, values, next_values, dones):
        advantages = []
        gae = 0
        
        for t in reversed(range(len(rewards))):
            if dones[t]:
                delta = rewards[t] - values[t]
                gae = delta
            else:
                delta = rewards[t] + self.gamma * next_values[t] - values[t]
                gae = delta + self.gamma * self.gae_lambda * gae
            advantages.insert(0, gae)
        
        returns = np.array(advantages) + np.array(values)
        return advantages, returns
    
    def update(self, states, actions, old_log_probs, rewards, dones, next_states):
        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.float32, device=self.device)
        old_log_probs = torch.tensor(old_log_probs, dtype=torch.float32, device=self.device)
        
        values = self.critic(states).squeeze()
        next_values = self.critic(torch.tensor(next_states, dtype=torch.float32, device=self.device)).squeeze()
        next_values = next_values.detach().cpu().numpy()
        values_np = values.detach().cpu().numpy()
        
        advantages, returns = self.compute_gae(rewards, values_np, next_values, dones)
        advantages = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        returns = torch.tensor(returns, dtype=torch.float32, device=self.device).unsqueeze(1)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        n_samples = len(states)
        indices = np.arange(n_samples)
        
        for epoch in range(self.n_epochs):
            np.random.shuffle(indices)
            
            for start in range(0, n_samples, self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices].unsqueeze(1)
                batch_returns = returns[batch_indices]
                
                new_log_probs = self.actor.evaluate_action(batch_states, batch_actions)
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                
                batch_values = self.critic(batch_states)
                critic_loss = F.mse_loss(batch_values, batch_returns)
                
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()
                
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()
    
    def train(self, env, n_episodes=1000, max_steps=200, update_freq=512):
        print("开始训练PPO...")
        
        episode_rewards = []
        episode_lengths = []
        
        states, actions, old_log_probs, rewards, dones, next_states = [], [], [], [], [], []
        
        episode = 0
        total_steps = 0
        
        while episode < n_episodes:
            state, _ = env.reset()
            episode_reward = 0
            episode_length = 0
            
            for step in range(max_steps):
                state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                action, log_prob = self.actor.get_action_and_log_prob(state_tensor)
                action = action.detach().cpu().numpy()[0]
                log_prob = log_prob.detach().cpu().item()
                
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                
                states.append(state)
                actions.append(action)
                old_log_probs.append(log_prob)
                rewards.append(reward)
                dones.append(done)
                next_states.append(next_state)
                
                state = next_state
                episode_reward += reward
                episode_length += 1
                total_steps += 1
                
                if len(states) >= update_freq or done:
                    if len(states) > 0:
                        self.update(states, actions, old_log_probs, rewards, dones, next_states)
                        states, actions, old_log_probs, rewards, dones, next_states = [], [], [], [], [], []
                
                if done:
                    break
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            episode += 1
            
            if episode % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                print(f"Episode {episode}, Average Reward: {avg_reward:.2f}, Total Steps: {total_steps}")
        
        self.episode_rewards = episode_rewards
        self.episode_lengths = episode_lengths
        return episode_rewards, episode_lengths

def plot_training_curves(a3c_rewards, ppo_rewards, save_path="training_curves.png"):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    ax1 = axes[0, 0]
    ax1.plot(a3c_rewards, alpha=0.6, label='A3C', linewidth=1)
    ax1.plot(ppo_rewards, alpha=0.6, label='PPO', linewidth=1)
    
    window = 50
    if len(a3c_rewards) >= window:
        a3c_smooth = np.convolve(a3c_rewards, np.ones(window)/window, mode='valid')
        ax1.plot(range(window-1, len(a3c_rewards)), a3c_smooth, 
                label='A3C (Moving Avg)', linewidth=2)
    if len(ppo_rewards) >= window:
        ppo_smooth = np.convolve(ppo_rewards, np.ones(window)/window, mode='valid')
        ax1.plot(range(window-1, len(ppo_rewards)), ppo_smooth, 
                label='PPO (Moving Avg)', linewidth=2)
    
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Episode Reward')
    ax1.set_title('Training Curves: Episode Rewards')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[0, 1]
    a3c_cumavg = np.cumsum(a3c_rewards) / np.arange(1, len(a3c_rewards) + 1)
    ppo_cumavg = np.cumsum(ppo_rewards) / np.arange(1, len(ppo_rewards) + 1)
    ax2.plot(a3c_cumavg, label='A3C', linewidth=2)
    ax2.plot(ppo_cumavg, label='PPO', linewidth=2)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Cumulative Average Reward')
    ax2.set_title('Cumulative Average Rewards')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[1, 0]
    window = 100
    if len(a3c_rewards) >= window:
        a3c_window = [np.mean(a3c_rewards[max(0, i-window):i+1]) 
                     for i in range(len(a3c_rewards))]
        ax3.plot(a3c_window, label='A3C', linewidth=2)
    if len(ppo_rewards) >= window:
        ppo_window = [np.mean(ppo_rewards[max(0, i-window):i+1]) 
                     for i in range(len(ppo_rewards))]
        ax3.plot(ppo_window, label='PPO', linewidth=2)
    ax3.set_xlabel('Episode')
    ax3.set_ylabel(f'Average Reward (Window={window})')
    ax3.set_title(f'Moving Average Rewards (Window={window})')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    ax4 = axes[1, 1]
    ax4.hist(a3c_rewards[-500:] if len(a3c_rewards) >= 500 else a3c_rewards, 
            bins=30, alpha=0.6, label='A3C', density=True)
    ax4.hist(ppo_rewards[-500:] if len(ppo_rewards) >= 500 else ppo_rewards, 
            bins=30, alpha=0.6, label='PPO', density=True)
    ax4.set_xlabel('Episode Reward')
    ax4.set_ylabel('Density')
    ax4.set_title('Reward Distribution (Last 500 Episodes)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"训练曲线已保存至: {save_path}")
    plt.close()

def plot_performance_comparison(a3c_rewards, ppo_rewards, save_path="performance_comparison.png"):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    ax1 = axes[0, 0]
    final_a3c = np.mean(a3c_rewards[-100:]) if len(a3c_rewards) >= 100 else np.mean(a3c_rewards)
    final_ppo = np.mean(ppo_rewards[-100:]) if len(ppo_rewards) >= 100 else np.mean(ppo_rewards)
    max_a3c = np.max(a3c_rewards[-100:]) if len(a3c_rewards) >= 100 else np.max(a3c_rewards)
    max_ppo = np.max(ppo_rewards[-100:]) if len(ppo_rewards) >= 100 else np.max(ppo_rewards)
    min_a3c = np.min(a3c_rewards[-100:]) if len(a3c_rewards) >= 100 else np.min(a3c_rewards)
    min_ppo = np.min(ppo_rewards[-100:]) if len(ppo_rewards) >= 100 else np.min(ppo_rewards)
    
    methods = ['A3C', 'PPO']
    means = [final_a3c, final_ppo]
    maxs = [max_a3c, max_ppo]
    mins = [min_a3c, min_ppo]
    
    x = np.arange(len(methods))
    width = 0.35
    ax1.bar(x - width/2, means, width, label='Mean', alpha=0.8)
    ax1.bar(x + width/2, maxs, width, label='Max', alpha=0.8)
    ax1.errorbar(x, means, yerr=[[means[i] - mins[i] for i in range(len(means))],
                                  [maxs[i] - means[i] for i in range(len(means))]],
                fmt='none', color='black', capsize=5, linewidth=2)
    ax1.set_ylabel('Reward')
    ax1.set_title('Final Performance Comparison (Last 100 Episodes)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    ax2 = axes[0, 1]
    target_reward = -200
    a3c_convergence = []
    ppo_convergence = []
    
    window = 50
    for i in range(window, len(a3c_rewards)):
        avg = np.mean(a3c_rewards[i-window:i])
        if avg >= target_reward:
            a3c_convergence.append(i)
            break
    
    for i in range(window, len(ppo_rewards)):
        avg = np.mean(ppo_rewards[i-window:i])
        if avg >= target_reward:
            ppo_convergence.append(i)
            break
    
    if a3c_convergence:
        ax2.axvline(a3c_convergence[0], color='blue', linestyle='--', 
                   label=f'A3C Convergence (Ep {a3c_convergence[0]})', linewidth=2)
    if ppo_convergence:
        ax2.axvline(ppo_convergence[0], color='orange', linestyle='--', 
                   label=f'PPO Convergence (Ep {ppo_convergence[0]})', linewidth=2)
    
    window_avg_a3c = [np.mean(a3c_rewards[max(0, i-window):i+1]) 
                      for i in range(len(a3c_rewards))]
    window_avg_ppo = [np.mean(ppo_rewards[max(0, i-window):i+1]) 
                      for i in range(len(ppo_rewards))]
    ax2.plot(window_avg_a3c, label='A3C', linewidth=2)
    ax2.plot(window_avg_ppo, label='PPO', linewidth=2)
    ax2.axhline(target_reward, color='red', linestyle=':', label=f'Target ({target_reward})', linewidth=2)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel(f'Average Reward (Window={window})')
    ax2.set_title('Convergence Speed Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[1, 0]
    window = 100
    a3c_std = []
    ppo_std = []
    
    for i in range(window, len(a3c_rewards)):
        std = np.std(a3c_rewards[i-window:i])
        a3c_std.append(std)
    
    for i in range(window, len(ppo_rewards)):
        std = np.std(ppo_rewards[i-window:i])
        ppo_std.append(std)
    
    if a3c_std:
        ax3.plot(range(window, len(a3c_rewards)), a3c_std, label='A3C', linewidth=2)
    if ppo_std:
        ax3.plot(range(window, len(ppo_rewards)), ppo_std, label='PPO', linewidth=2)
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Standard Deviation')
    ax3.set_title('Training Stability (Reward Std Dev)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    ax4 = axes[1, 1]
    window = 200
    a3c_improvement = []
    ppo_improvement = []
    
    for i in range(window, len(a3c_rewards)):
        recent = np.mean(a3c_rewards[i-window:i])
        earlier = np.mean(a3c_rewards[i-2*window:i-window]) if i >= 2*window else recent
        improvement = recent - earlier
        a3c_improvement.append(improvement)
    
    for i in range(window, len(ppo_rewards)):
        recent = np.mean(ppo_rewards[i-window:i])
        earlier = np.mean(ppo_rewards[i-2*window:i-window]) if i >= 2*window else recent
        improvement = recent - earlier
        ppo_improvement.append(improvement)
    
    if a3c_improvement:
        ax4.plot(range(window, len(a3c_rewards)), a3c_improvement, label='A3C', linewidth=2)
    if ppo_improvement:
        ax4.plot(range(window, len(ppo_rewards)), ppo_improvement, label='PPO', linewidth=2)
    ax4.axhline(0, color='black', linestyle='--', linewidth=1)
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Improvement')
    ax4.set_title('Performance Improvement Trend')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"性能对比图已保存至: {save_path}")
    plt.close()

def test_agent(agent, env, n_episodes=10, render=False):
    episode_rewards = []
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            if render:
                env.render()
            
            state_tensor = torch.tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0)
            if isinstance(agent, A3CAgent):
                with torch.no_grad():
                    action, _ = agent.global_actor.get_action(state_tensor, deterministic=True)
                action = action.detach().cpu().numpy()[0]
            else:
                action = agent.actor.get_action(state_tensor, deterministic=True).detach().cpu().numpy()[0]
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            state = next_state
            episode_reward += reward
        
        episode_rewards.append(episode_reward)
        print(f"Test Episode {episode+1}: Reward = {episode_reward:.2f}")
    
    return episode_rewards

def save_agent_animation(agent, env_name='Pendulum-v1', num_episodes=3, max_steps=200, 
                         save_path='results', agent_name='Agent', success_threshold=-500):
    print(f"\n正在保存{agent_name}的动画（只保存成功的episode）...")
    
    saved_count = 0
    attempt = 0
    max_attempts = num_episodes * 10
    
    while saved_count < num_episodes and attempt < max_attempts:
        attempt += 1
        env = gym.make(env_name, render_mode='rgb_array')
        state, _ = env.reset()
        
        frames = []
        episode_reward = 0
        step_count = 0
        
        for step in range(max_steps):
            frame = env.render()
            if frame is not None:
                frames.append(frame.copy())
            
            state_tensor = torch.tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0)
            with torch.no_grad():
                if isinstance(agent, A3CAgent):
                    action, _ = agent.global_actor.get_action(state_tensor, deterministic=True)
                    action = action.detach().cpu().numpy()[0]
                else:
                    action = agent.actor.get_action(state_tensor, deterministic=True).detach().cpu().numpy()[0]
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            state = next_state
            step_count += 1
            
            if done:
                for _ in range(5):
                    frame = env.render()
                    if frame is not None:
                        frames.append(frame.copy())
                break
        
        env.close()
        
        if episode_reward > success_threshold and len(frames) > 0:
            saved_count += 1
            filename = f'{save_path}/{agent_name}_animation_{saved_count}_SUCCESS.gif'
            images = [Image.fromarray(frame) for frame in frames]
            if len(images) > 0:
                images[0].save(
                    filename,
                    save_all=True,
                    append_images=images[1:],
                    duration=50,
                    loop=0,
                    optimize=False
                )
                print(f"✓ Episode {saved_count}/{num_episodes} 已保存: {filename} ({step_count}步, 奖励: {episode_reward:.2f})")
            else:
                print(f"✗ Episode {attempt} 无有效帧，跳过")
        else:
            if episode_reward <= success_threshold:
                print(f"  尝试 {attempt}: 奖励 {episode_reward:.2f} <= {success_threshold}，跳过（继续寻找成功的episode）")
            else:
                print(f"  尝试 {attempt}: 无有效帧，跳过")
    
    if saved_count < num_episodes:
        print(f"⚠ 警告: 只找到 {saved_count}/{num_episodes} 个成功的episode")
    
    print(f"{agent_name}动画保存完成（保存了 {saved_count} 个成功的episode）\n")

def visualize_policy(agent, env, save_path="policy_visualization.png"):
    print(f"正在生成策略可视化...")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    theta_range = np.linspace(-np.pi, np.pi, 50)
    theta_dot_range = np.linspace(-8, 8, 50)
    Theta, ThetaDot = np.meshgrid(theta_range, theta_dot_range)
    
    actions = np.zeros_like(Theta)
    values = np.zeros_like(Theta)
    
    if isinstance(agent, A3CAgent):
        model = agent.global_actor
    else:
        actor = agent.actor
        critic = agent.critic
    
    print("计算策略和值函数...")
    for i in tqdm(range(len(theta_range)), desc="Processing states", leave=False):
        for j in range(len(theta_dot_range)):
            state = np.array([np.cos(Theta[j, i]), np.sin(Theta[j, i]), ThetaDot[j, i]])
            
            if isinstance(agent, A3CAgent):
                model_device = next(model.parameters()).device
                state_tensor = torch.tensor(state, dtype=torch.float32, device=model_device).unsqueeze(0)
                with torch.no_grad():
                    action, value = model.get_action(state_tensor, deterministic=True)
                    action = action.detach().cpu().numpy()[0]
                    value = value.detach().cpu().numpy()[0, 0]
            else:
                actor_device = next(actor.parameters()).device
                state_tensor = torch.tensor(state, dtype=torch.float32, device=actor_device).unsqueeze(0)
                with torch.no_grad():
                    action = actor.get_action(state_tensor, deterministic=True).detach().cpu().numpy()[0]
                    value = critic(state_tensor).detach().cpu().numpy()[0, 0]
            
            actions[j, i] = action[0]
            values[j, i] = value
    
    ax1 = axes[0, 0]
    im1 = ax1.contourf(Theta, ThetaDot, actions, levels=20, cmap='coolwarm')
    ax1.set_xlabel('Theta (rad)')
    ax1.set_ylabel('Theta Dot (rad/s)')
    ax1.set_title('Policy: Action Values')
    plt.colorbar(im1, ax=ax1)
    
    ax2 = axes[0, 1]
    im2 = ax2.contourf(Theta, ThetaDot, values, levels=20, cmap='viridis')
    ax2.set_xlabel('Theta (rad)')
    ax2.set_ylabel('Theta Dot (rad/s)')
    ax2.set_title('Value Function: V(s)')
    plt.colorbar(im2, ax=ax2)
    
    ax3 = axes[1, 0]
    action_samples = []
    print("采样动作分布...")
    
    if isinstance(agent, A3CAgent):
        model_device = next(model.parameters()).device
        for _ in tqdm(range(1000), desc="Sampling actions", leave=False):
            state = env.observation_space.sample()
            state_tensor = torch.tensor(state, dtype=torch.float32, device=model_device).unsqueeze(0)
            with torch.no_grad():
                action, _ = model.get_action(state_tensor)
                action = action.detach().cpu().numpy()[0]
            action_samples.append(action[0])
    else:  # PPO
        actor_device = next(actor.parameters()).device
        for _ in tqdm(range(1000), desc="Sampling actions", leave=False):
            state = env.observation_space.sample()
            state_tensor = torch.tensor(state, dtype=torch.float32, device=actor_device).unsqueeze(0)
            with torch.no_grad():
                action = actor.get_action(state_tensor).detach().cpu().numpy()[0]
            action_samples.append(action[0])
    
    ax3.hist(action_samples, bins=50, alpha=0.7, edgecolor='black')
    ax3.set_xlabel('Action Value')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Action Distribution')
    ax3.grid(True, alpha=0.3)
    
    ax4 = axes[1, 1]
    value_samples = []
    print("采样值函数分布...")
    
    if isinstance(agent, A3CAgent):
        model_device = next(model.parameters()).device
        for _ in tqdm(range(1000), desc="Sampling values", leave=False):
            state = env.observation_space.sample()
            state_tensor = torch.tensor(state, dtype=torch.float32, device=model_device).unsqueeze(0)
            with torch.no_grad():
                _, value = model.get_action(state_tensor)
                value = value.detach().cpu().numpy()[0, 0]
            value_samples.append(value)
    else:
        critic_device = next(critic.parameters()).device
        for _ in tqdm(range(1000), desc="Sampling values", leave=False):
            state = env.observation_space.sample()
            state_tensor = torch.tensor(state, dtype=torch.float32, device=critic_device).unsqueeze(0)
            with torch.no_grad():
                value = critic(state_tensor).detach().cpu().numpy()[0, 0]
            value_samples.append(value)
    
    ax4.hist(value_samples, bins=50, alpha=0.7, edgecolor='black')
    ax4.set_xlabel('Value')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Value Function Distribution')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"策略可视化已保存至: {save_path}")
    plt.close()


def main():
    mp.set_start_method('spawn', force=True)
    
    env = gym.make('Pendulum-v1')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    print(f"环境: Pendulum-v1")
    print(f"状态维度: {state_dim}")
    print(f"动作维度: {action_dim}")
    print(f"动作范围: {env.action_space.low} 到 {env.action_space.high}")
    print("-" * 50)
    
    n_episodes = 1000
    
    print("\n" + "="*50)
    print("训练A3C算法")
    print("="*50)
    a3c_agent = A3CAgent(state_dim, action_dim, lr=3e-4, n_workers=4, device=device)
    a3c_rewards, a3c_lengths = a3c_agent.train(env, n_episodes=n_episodes)
    
    print("\n" + "="*50)
    print("训练PPO算法")
    print("="*50)
    ppo_agent = PPOAgent(state_dim, action_dim, lr_actor=3e-4, lr_critic=3e-4, device=device)
    ppo_rewards, ppo_lengths = ppo_agent.train(env, n_episodes=n_episodes)
    
    print("\n" + "="*50)
    print("测试A3C智能体")
    print("="*50)
    a3c_test_rewards = test_agent(a3c_agent, env, n_episodes=10)
    
    print("\n" + "="*50)
    print("测试PPO智能体")
    print("="*50)
    ppo_test_rewards = test_agent(ppo_agent, env, n_episodes=10)
    
    print("\n" + "="*50)
    print("生成可视化图表")
    print("="*50)
    
    os.makedirs("results", exist_ok=True)
    
    print("\n生成训练曲线...")
    plot_training_curves(a3c_rewards, ppo_rewards, 
                        save_path="results/training_curves.png")
    
    print("\n生成性能对比图...")
    plot_performance_comparison(a3c_rewards, ppo_rewards, 
                               save_path="results/performance_comparison.png")
    
    print("\n生成A3C策略可视化...")
    visualize_policy(a3c_agent, env, save_path="results/a3c_policy_visualization.png")
    print("\n生成PPO策略可视化...")
    visualize_policy(ppo_agent, env, save_path="results/ppo_policy_visualization.png")
    
    print("\n保存环境可视化动图...")
    save_agent_animation(a3c_agent, env_name='Pendulum-v1', num_episodes=3, 
                        save_path='results', agent_name='A3CAgent')
    save_agent_animation(ppo_agent, env_name='Pendulum-v1', num_episodes=3, 
                        save_path='results', agent_name='PPOAgent')
    
    print("\n生成综合对比图...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    ax1 = axes[0]
    data_to_plot = [a3c_rewards[-500:] if len(a3c_rewards) >= 500 else a3c_rewards,
                   ppo_rewards[-500:] if len(ppo_rewards) >= 500 else ppo_rewards]
    bp = ax1.boxplot(data_to_plot, labels=['A3C', 'PPO'], patch_artist=True)
    bp['boxes'][0].set_facecolor('lightblue')
    bp['boxes'][1].set_facecolor('lightcoral')
    ax1.set_ylabel('Episode Reward')
    ax1.set_title('Reward Distribution Comparison\n(Last 500 Episodes)')
    ax1.grid(True, alpha=0.3, axis='y')
    
    ax2 = axes[1]
    window = 100
    a3c_efficiency = [np.mean(a3c_rewards[max(0, i-window):i+1]) 
                      for i in range(window, len(a3c_rewards))]
    ppo_efficiency = [np.mean(ppo_rewards[max(0, i-window):i+1]) 
                     for i in range(window, len(ppo_rewards))]
    ax2.plot(range(window, len(a3c_rewards)), a3c_efficiency, 
            label='A3C', linewidth=2, alpha=0.8)
    ax2.plot(range(window, len(ppo_rewards)), ppo_efficiency, 
            label='PPO', linewidth=2, alpha=0.8)
    ax2.fill_between(range(window, len(a3c_rewards)), 
                     [np.mean(a3c_rewards[max(0, i-window):i+1]) - np.std(a3c_rewards[max(0, i-window):i+1]) 
                      for i in range(window, len(a3c_rewards))],
                     [np.mean(a3c_rewards[max(0, i-window):i+1]) + np.std(a3c_rewards[max(0, i-window):i+1]) 
                      for i in range(window, len(a3c_rewards))],
                     alpha=0.2)
    ax2.fill_between(range(window, len(ppo_rewards)), 
                     [np.mean(ppo_rewards[max(0, i-window):i+1]) - np.std(ppo_rewards[max(0, i-window):i+1]) 
                      for i in range(window, len(ppo_rewards))],
                     [np.mean(ppo_rewards[max(0, i-window):i+1]) + np.std(ppo_rewards[max(0, i-window):i+1]) 
                      for i in range(window, len(ppo_rewards))],
                     alpha=0.2)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel(f'Average Reward (Window={window})')
    ax2.set_title('Learning Efficiency with Std Dev')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[2]
    methods = ['A3C', 'PPO']
    test_means = [np.mean(a3c_test_rewards), np.mean(ppo_test_rewards)]
    test_stds = [np.std(a3c_test_rewards), np.std(ppo_test_rewards)]
    x = np.arange(len(methods))
    ax3.bar(x, test_means, yerr=test_stds, capsize=10, alpha=0.7, 
           color=['lightblue', 'lightcoral'], edgecolor='black', linewidth=2)
    ax3.set_ylabel('Average Test Reward')
    ax3.set_title('Test Performance Comparison')
    ax3.set_xticks(x)
    ax3.set_xticklabels(methods)
    ax3.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig("results/comprehensive_comparison.png", dpi=300, bbox_inches='tight')
    print("综合对比图已保存至: results/comprehensive_comparison.png")
    plt.close()
    
    print("\n" + "="*50)
    print("最终统计结果")
    print("="*50)
    print(f"A3C - 平均奖励 (最后100轮): {np.mean(a3c_rewards[-100:]):.2f} ± {np.std(a3c_rewards[-100:]):.2f}")
    print(f"A3C - 最大奖励: {np.max(a3c_rewards):.2f}")
    print(f"A3C - 最小奖励: {np.min(a3c_rewards):.2f}")
    print(f"A3C - 测试平均奖励: {np.mean(a3c_test_rewards):.2f} ± {np.std(a3c_test_rewards):.2f}")
    print(f"\nPPO - 平均奖励 (最后100轮): {np.mean(ppo_rewards[-100:]):.2f} ± {np.std(ppo_rewards[-100:]):.2f}")
    print(f"PPO - 最大奖励: {np.max(ppo_rewards):.2f}")
    print(f"PPO - 最小奖励: {np.min(ppo_rewards):.2f}")
    print(f"PPO - 测试平均奖励: {np.mean(ppo_test_rewards):.2f} ± {np.std(ppo_test_rewards):.2f}")
    
    print("\n" + "="*50)
    print("所有可视化图表已保存至 results/ 目录")
    print("="*50)
    
    env.close()

if __name__ == "__main__":
    main()

