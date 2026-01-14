"""
PPO Agent for MuJoCo Continuous Control
基于Proximal Policy Optimization的策略方法强化学习智能体
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
import os


class ActorNetwork(nn.Module):
    """Actor网络 - 输出连续动作的均值和标准差"""
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(ActorNetwork, self).__init__()
        
        self.fc = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh()
        )
        
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)
        
        # 关键：正交初始化提高训练稳定性
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for layer in self.fc:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0.0)
        
        # mean输出层用较小的权重初始化
        nn.init.orthogonal_(self.mean.weight, gain=0.01)
        nn.init.constant_(self.mean.bias, 0.0)
        
        # log_std输出层初始化为-0.5，对应std约为0.6（合适的初始探索）
        nn.init.constant_(self.log_std.weight, 0.0)
        nn.init.constant_(self.log_std.bias, -0.5)
        
    def forward(self, state):
        """前向传播，返回动作分布的均值和标准差"""
        x = self.fc(state)
        mean = self.mean(x)
        log_std = self.log_std(x)
        # 限制std范围：避免过大（不稳定）或过小（探索不足）
        log_std = torch.clamp(log_std, -20, 2)
        std = log_std.exp()
        return mean, std


class CriticNetwork(nn.Module):
    """Critic网络 - 估计状态价值"""
    def __init__(self, state_dim, hidden_dim=256):
        super(CriticNetwork, self).__init__()
        
        self.fc = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # 正交初始化
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for layer in self.fc:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0.0)
    
    def forward(self, state):
        """前向传播，返回状态价值"""
        return self.fc(state)


class PPOMemory:
    """PPO经验存储"""
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
    
    def store(self, state, action, reward, value, log_prob, done):
        """存储一步经验"""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)
    
    def clear(self):
        """清空存储"""
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
    
    def get_batches(self):
        """获取所有经验"""
        return (np.array(self.states), np.array(self.actions), 
                np.array(self.rewards), np.array(self.values),
                np.array(self.log_probs), np.array(self.dones))


class PPOAgent:
    """PPO智能体"""
    def __init__(self, state_dim, action_dim, config):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        
        # 创建Actor和Critic网络
        hidden_dim = config.get('hidden_dim', 256)
        self.actor = ActorNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic = CriticNetwork(state_dim, hidden_dim).to(self.device)
        
        # 优化器
        lr = config.get('learning_rate', 3e-4)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)
        
        # PPO参数
        self.gamma = config.get('gamma', 0.99)
        self.gae_lambda = config.get('gae_lambda', 0.95)
        self.clip_epsilon = config.get('clip_epsilon', 0.2)
        self.epochs = config.get('ppo_epochs', 10)
        self.batch_size = config.get('batch_size', 64)
        self.entropy_coef = config.get('entropy_coef', 0.01)
        self.value_coef = config.get('value_coef', 0.5)
        self.max_grad_norm = config.get('max_grad_norm', 0.5)
        
        # 经验存储
        self.memory = PPOMemory()
        
        # 记录
        self.episode_rewards = []
        self.actor_losses = []
        self.critic_losses = []
    
    def select_action(self, state, evaluation=False):
        """选择动作"""
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            mean, std = self.actor(state)
            value = self.critic(state)
        
        if evaluation:
            # 评估时使用均值
            action = mean
        else:
            # 训练时从分布采样
            dist = Normal(mean, std)
            action = dist.sample()
        
        # 计算log概率
        dist = Normal(mean, std)
        log_prob = dist.log_prob(action).sum(dim=-1)
        
        action = action.cpu().numpy()[0]
        value = value.cpu().numpy()[0, 0]  # 确保value是标量
        log_prob = log_prob.cpu().numpy()[0]
        
        return action, value, log_prob
    
    def store_transition(self, state, action, reward, value, log_prob, done):
        """存储转换"""
        self.memory.store(state, action, reward, value, log_prob, done)
    
    def compute_gae(self, rewards, values, dones, next_value):
        """计算广义优势估计(GAE)"""
        advantages = np.zeros_like(rewards)
        last_gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_val * (1 - dones[t]) - values[t]
            advantages[t] = last_gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_gae
        
        returns = advantages + values
        return advantages, returns
    
    def update(self, next_state):
        """更新策略"""
        # 获取所有经验
        states, actions, rewards, values, old_log_probs, dones = self.memory.get_batches()
        
        # 计算next_value
        next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            next_value = self.critic(next_state_tensor).cpu().numpy()[0, 0]
        
        # 计算优势和回报
        advantages, returns = self.compute_gae(rewards, values, dones, next_value)
        
        # 标准化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 转换为tensor
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        old_values = torch.FloatTensor(values).to(self.device)  # 用于value loss裁剪
        
        # PPO更新
        for _ in range(self.epochs):
            # 打乱索引
            indices = np.arange(len(states))
            np.random.shuffle(indices)
            
            # 分批更新
            for start in range(0, len(states), self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                batch_old_values = old_values[batch_indices]  # 旧的value估计
                
                # 计算当前策略的log概率和价值
                mean, std = self.actor(batch_states)
                dist = Normal(mean, std)
                log_probs = dist.log_prob(batch_actions).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()
                
                values = self.critic(batch_states).squeeze(-1)
                
                # 计算ratio
                ratio = torch.exp(log_probs - batch_old_log_probs)
                
                # PPO clip目标
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 
                                  1 + self.clip_epsilon) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # Critic损失 - 添加裁剪（CleanRL标准做法）
                # 防止value更新过大
                values_clipped = batch_old_values + torch.clamp(
                    values - batch_old_values, -self.clip_epsilon, self.clip_epsilon
                )
                value_loss_unclipped = (values - batch_returns).pow(2)
                value_loss_clipped = (values_clipped - batch_returns).pow(2)
                critic_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()
                
                # 总损失
                loss = actor_loss + self.value_coef * critic_loss - self.entropy_coef * entropy
                
                # 更新Actor
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()
                
                # 更新Critic
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()
                
                self.actor_losses.append(actor_loss.item())
                self.critic_losses.append(critic_loss.item())
        
        # 清空经验
        self.memory.clear()
        
        return np.mean(self.actor_losses[-10:]) if self.actor_losses else 0
    
    def save(self, path, episode=None, total_steps=None, best_reward=None, task_id=None):
        """
        保存模型和训练状态
        
        Args:
            path: 保存路径
            episode: 当前episode数（用于续训）
            total_steps: 总步数（用于续训）
            best_reward: 最佳奖励（用于续训）
            task_id: 任务ID（用于续训）
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        checkpoint = {
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'episode': episode,
            'total_steps': total_steps,
            'best_reward': best_reward,
            'task_id': task_id,
        }
        torch.save(checkpoint, path)
        print(f"模型已保存到: {path}")
    
    def load(self, path, load_optimizer=True):
        """
        加载模型和训练状态
        
        Args:
            path: 模型路径
            load_optimizer: 是否加载优化器状态（续训时True，评估时False）
            
        Returns:
            checkpoint_info: 包含episode, total_steps, best_reward, task_id的字典
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        
        checkpoint_info = {
            'episode': checkpoint.get('episode', 0),
            'total_steps': checkpoint.get('total_steps', 0),
            'best_reward': checkpoint.get('best_reward', float('-inf')),
            'task_id': checkpoint.get('task_id', None),
        }
        
        if load_optimizer and 'actor_optimizer' in checkpoint:
            self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
            self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
            print(f"✓ 已加载模型和优化器状态: {path}")
            print(f"  续训信息: Episode {checkpoint_info['episode']}, "
                  f"Steps {checkpoint_info['total_steps']}, "
                  f"Best Reward {checkpoint_info['best_reward']:.2f}")
        else:
            print(f"✓ 已加载模型: {path}")
        
        return checkpoint_info

