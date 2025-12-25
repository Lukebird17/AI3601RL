"""
日志记录工具
"""
import os
import json
import time
from datetime import datetime


class Logger:
    """训练日志记录器"""
    def __init__(self, log_dir, exp_name):
        self.log_dir = log_dir
        self.exp_name = exp_name
        self.log_file = os.path.join(log_dir, f'{exp_name}.log')
        
        os.makedirs(log_dir, exist_ok=True)
        
        self.start_time = time.time()
        self.episode_rewards = []
        self.episode_lengths = []
        self.losses = []
        
        self.log(f"实验开始: {exp_name}")
        self.log(f"日志目录: {log_dir}")
    
    def log(self, message):
        """记录日志"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] {message}"
        print(log_message)
        
        with open(self.log_file, 'a') as f:
            f.write(log_message + '\n')
    
    def log_episode(self, episode, reward, length, loss=None, epsilon=None):
        """记录episode信息"""
        self.episode_rewards.append(reward)
        self.episode_lengths.append(length)
        if loss is not None:
            self.losses.append(loss)
        
        msg = f"Episode {episode}: Reward={reward:.2f}, Length={length}"
        if loss is not None:
            msg += f", Loss={loss:.4f}"
        if epsilon is not None:
            msg += f", Epsilon={epsilon:.4f}"
        
        # 计算移动平均
        if len(self.episode_rewards) >= 100:
            avg_reward = sum(self.episode_rewards[-100:]) / 100
            msg += f", Avg100={avg_reward:.2f}"
        
        self.log(msg)
    
    def save_metrics(self):
        """保存训练指标"""
        metrics = {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'losses': self.losses,
            'total_episodes': len(self.episode_rewards),
            'training_time': time.time() - self.start_time
        }
        
        metrics_file = os.path.join(self.log_dir, f'{self.exp_name}_metrics.json')
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        self.log(f"训练指标已保存到: {metrics_file}")
        return metrics
    
    def get_metrics(self):
        """获取训练指标"""
        return {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'losses': self.losses
        }

