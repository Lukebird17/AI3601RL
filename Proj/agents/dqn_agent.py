"""
DQN Agent for Atari Games
基于Deep Q-Network的价值方法强化学习智能体
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
from collections import deque
import os


class DQNNetwork(nn.Module):
    """DQN网络结构 - 使用卷积神经网络处理图像输入"""
    def __init__(self, input_shape, n_actions):
        super(DQNNetwork, self).__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )
        
        # 计算卷积输出大小
        conv_out_size = self._get_conv_out(input_shape)
        
        self.fc = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions)
        )
    
    def _get_conv_out(self, shape):
        """计算卷积层输出维度"""
        o = self.conv(torch.zeros(1, *shape))
        return int(np.prod(o.size()))
    
    def forward(self, x):
        """前向传播"""
        conv_out = self.conv(x).view(x.size()[0], -1)
        return self.fc(conv_out)


class ReplayBuffer:
    """经验回放缓冲区"""
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """存储经验"""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """采样batch"""
        state, action, reward, next_state, done = zip(*random.sample(self.buffer, batch_size))
        return (np.array(state), np.array(action), np.array(reward, dtype=np.float32),
                np.array(next_state), np.array(done, dtype=np.uint8))
    
    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """DQN智能体"""
    def __init__(self, input_shape, n_actions, config):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.n_actions = n_actions
        self.config = config
        
        # 创建Q网络和目标网络
        self.q_network = DQNNetwork(input_shape, n_actions).to(self.device)
        self.target_network = DQNNetwork(input_shape, n_actions).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # 优化器
        self.optimizer = optim.Adam(self.q_network.parameters(), 
                                    lr=config.get('learning_rate', 1e-4))
        
        # 经验回放
        self.memory = ReplayBuffer(config.get('buffer_size', 100000))
        
        # 训练参数
        self.batch_size = config.get('batch_size', 32)
        self.gamma = config.get('gamma', 0.99)
        self.epsilon_start = config.get('epsilon_start', 1.0)
        self.epsilon = self.epsilon_start  # 当前epsilon值
        self.epsilon_min = config.get('epsilon_min', 0.01)
        self.epsilon_decay = config.get('epsilon_decay', 0.995)
        self.target_update_freq = config.get('target_update_freq', 1000)
        self.learning_starts = config.get('learning_starts', 10000)
        
        self.steps = 0
        self.episode_rewards = []
        self.losses = []
    
    def select_action(self, state, evaluation=False):
        """选择动作 - epsilon-greedy策略"""
        if evaluation or random.random() > self.epsilon:
            with torch.no_grad():
                state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_network(state)
                return q_values.argmax().item()
        else:
            return random.randrange(self.n_actions)
    
    def store_transition(self, state, action, reward, next_state, done):
        """存储经验到回放缓冲区"""
        self.memory.push(state, action, reward, next_state, done)
    
    def update(self):
        """更新Q网络"""
        if len(self.memory) < self.learning_starts:
            return None
        
        self.steps += 1
        
        # 采样batch
        state, action, reward, next_state, done = self.memory.sample(self.batch_size)
        
        # 转换为tensor
        state = torch.FloatTensor(state).to(self.device)
        action = torch.LongTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        done = torch.FloatTensor(done).to(self.device)
        
        # 计算当前Q值
        q_values = self.q_network(state).gather(1, action.unsqueeze(1)).squeeze(1)
        
        # 计算目标Q值
        with torch.no_grad():
            next_q_values = self.target_network(next_state).max(1)[0]
            target_q_values = reward + (1 - done) * self.gamma * next_q_values
        
        # 计算loss
        loss = F.mse_loss(q_values, target_q_values)
        
        # 优化
        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 10)
        self.optimizer.step()
        
        # 更新epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        # 更新目标网络
        if self.steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        self.losses.append(loss.item())
        return loss.item()
    
    def save(self, path, episode=None, best_reward=None, task_id=None):
        """
        保存模型和训练状态
        
        Args:
            path: 保存路径
            episode: 当前episode数（用于续训）
            best_reward: 最佳奖励（用于续训）
            task_id: 任务ID（用于续训）
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps,
            'episode': episode,
            'best_reward': best_reward,
            'task_id': task_id,
        }, path)
        print(f"模型已保存到: {path}")
    
    def load(self, path, load_optimizer=True):
        """
        加载模型和训练状态
        
        Args:
            path: 模型路径
            load_optimizer: 是否加载优化器状态（续训时True，评估时False）
            
        Returns:
            checkpoint_info: 包含episode, steps, epsilon, best_reward, task_id的字典
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        
        checkpoint_info = {
            'episode': checkpoint.get('episode', 0),
            'steps': checkpoint.get('steps', 0),
            'epsilon': checkpoint.get('epsilon', self.epsilon_start),
            'best_reward': checkpoint.get('best_reward', float('-inf')),
            'task_id': checkpoint.get('task_id', None),
        }
        
        if load_optimizer and 'optimizer' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            self.epsilon = checkpoint_info['epsilon']
            self.steps = checkpoint_info['steps']
            print(f"✓ 已加载模型和优化器状态: {path}")
            print(f"  续训信息: Episode {checkpoint_info['episode']}, "
                  f"Steps {checkpoint_info['steps']}, "
                  f"Epsilon {checkpoint_info['epsilon']:.4f}, "
                  f"Best Reward {checkpoint_info['best_reward']:.2f}")
        else:
            print(f"✓ 已加载模型: {path}")
        
        return checkpoint_info

