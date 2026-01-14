"""
日志记录工具
"""
import os
import json
import csv
import time
from datetime import datetime
import numpy as np


class Logger:
    """训练日志记录器 - 支持详细的训练记录保存"""
    def __init__(self, log_dir, exp_name, task_id=None):
        """
        初始化日志记录器
        
        Args:
            log_dir: 基础日志目录
            exp_name: 实验名称 (格式：算法_环境名，如 DQN_BreakoutNoFrameskip-v4)
            task_id: 任务ID，如果是续训则使用之前的ID，否则使用exp_name
        """
        self.exp_name = exp_name
        
        # task_id就是exp_name，不带时间戳，这样所有训练都在同一个文件夹
        if task_id is None:
            self.task_id = exp_name  # 直接使用环境名作为文件夹名
        else:
            self.task_id = task_id
        
        # 为每个任务创建独立的文件夹（按环境名）
        self.task_dir = os.path.join(log_dir, self.task_id)
        os.makedirs(self.task_dir, exist_ok=True)
        
        # 为每次训练会话创建带时间戳的文件
        session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_name = f"session_{session_timestamp}"
        
        self.log_file = os.path.join(self.task_dir, f'{self.session_name}.log')
        self.csv_file = os.path.join(self.task_dir, f'{self.session_name}_training.csv')
        
        self.start_time = time.time()
        
        # 基础指标
        self.episode_rewards = []
        self.episode_lengths = []
        self.losses = []
        self.epsilons = []
        
        # 详细记录（每个episode）
        self.detailed_records = []
        
        # 评估记录
        self.eval_records = []
        
        # 初始化CSV文件
        self._init_csv()
        
        self.log(f"实验开始: {exp_name}")
        self.log(f"任务ID: {self.task_id}")
        self.log(f"任务目录: {self.task_dir}")
        self.log(f"会话时间戳: {session_timestamp}")
    
    def _init_csv(self):
        """初始化CSV文件表头"""
        headers = [
            'episode', 'reward', 'length', 'loss', 'epsilon',
            'avg_reward_10', 'avg_reward_100', 
            'min_reward_100', 'max_reward_100',
            'elapsed_time', 'timestamp'
        ]
        with open(self.csv_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
    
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
        if epsilon is not None:
            self.epsilons.append(epsilon)
        
        # 计算统计指标
        elapsed_time = time.time() - self.start_time
        avg_reward_10 = np.mean(self.episode_rewards[-10:]) if len(self.episode_rewards) >= 10 else reward
        avg_reward_100 = np.mean(self.episode_rewards[-100:]) if len(self.episode_rewards) >= 100 else reward
        min_reward_100 = np.min(self.episode_rewards[-100:]) if len(self.episode_rewards) >= 100 else reward
        max_reward_100 = np.max(self.episode_rewards[-100:]) if len(self.episode_rewards) >= 100 else reward
        
        # 保存详细记录
        record = {
            'episode': episode,
            'reward': reward,
            'length': length,
            'loss': loss if loss is not None else 0,
            'epsilon': epsilon if epsilon is not None else 0,
            'avg_reward_10': avg_reward_10,
            'avg_reward_100': avg_reward_100,
            'min_reward_100': min_reward_100,
            'max_reward_100': max_reward_100,
            'elapsed_time': elapsed_time,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        self.detailed_records.append(record)
        
        # 写入CSV
        with open(self.csv_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=record.keys())
            writer.writerow(record)
        
        # 打印日志
        msg = f"Episode {episode}: Reward={reward:.2f}, Length={length}"
        if loss is not None:
            msg += f", Loss={loss:.4f}"
        if epsilon is not None:
            msg += f", Epsilon={epsilon:.4f}"
        
        # 计算移动平均
        if len(self.episode_rewards) >= 10:
            msg += f", Avg10={avg_reward_10:.2f}"
        if len(self.episode_rewards) >= 100:
            msg += f", Avg100={avg_reward_100:.2f}"
        
        self.log(msg)
    
    def log_eval(self, step_or_episode, eval_reward, eval_std=None):
        """记录评估结果"""
        eval_record = {
            'step_or_episode': step_or_episode,
            'eval_reward': eval_reward,
            'eval_std': eval_std if eval_std is not None else 0,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        self.eval_records.append(eval_record)
        
        msg = f"评估 (Step/Ep {step_or_episode}): Reward={eval_reward:.2f}"
        if eval_std is not None:
            msg += f" ± {eval_std:.2f}"
        self.log(msg)
    
    def save_metrics(self):
        """保存训练指标到JSON和CSV"""
        elapsed_time = time.time() - self.start_time
        
        # 计算汇总统计
        metrics = {
            'experiment_name': self.exp_name,
            'task_id': self.task_id,
            'session_name': self.session_name,
            'start_time': datetime.fromtimestamp(self.start_time).strftime("%Y-%m-%d %H:%M:%S"),
            'end_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'total_episodes': len(self.episode_rewards),
            'training_time_seconds': elapsed_time,
            'training_time_hours': elapsed_time / 3600,
            
            # 奖励统计
            'total_reward': sum(self.episode_rewards),
            'mean_reward': np.mean(self.episode_rewards) if self.episode_rewards else 0,
            'std_reward': np.std(self.episode_rewards) if self.episode_rewards else 0,
            'min_reward': np.min(self.episode_rewards) if self.episode_rewards else 0,
            'max_reward': np.max(self.episode_rewards) if self.episode_rewards else 0,
            'final_avg_100': np.mean(self.episode_rewards[-100:]) if len(self.episode_rewards) >= 100 else 0,
            
            # Episode长度统计
            'mean_episode_length': np.mean(self.episode_lengths) if self.episode_lengths else 0,
            'total_steps': sum(self.episode_lengths) if self.episode_lengths else 0,
            
            # 损失统计
            'mean_loss': np.mean(self.losses) if self.losses else 0,
            'final_loss': self.losses[-1] if self.losses else 0,
            
            # 详细数据
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'losses': self.losses,
            'epsilons': self.epsilons,
            
            # 评估记录
            'eval_records': self.eval_records
        }
        
        # 保存JSON
        metrics_file = os.path.join(self.task_dir, f'{self.session_name}_metrics.json')
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # 保存汇总统计到单独的文件
        summary_file = os.path.join(self.task_dir, f'{self.session_name}_summary.txt')
        with open(summary_file, 'w') as f:
            f.write(f"{'='*60}\n")
            f.write(f"训练总结 - {self.exp_name}\n")
            f.write(f"{'='*60}\n\n")
            f.write(f"训练时间: {elapsed_time/3600:.2f} 小时\n")
            f.write(f"总Episodes: {metrics['total_episodes']}\n")
            f.write(f"总步数: {metrics['total_steps']}\n\n")
            f.write(f"奖励统计:\n")
            f.write(f"  平均奖励: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}\n")
            f.write(f"  最小奖励: {metrics['min_reward']:.2f}\n")
            f.write(f"  最大奖励: {metrics['max_reward']:.2f}\n")
            if metrics['final_avg_100'] > 0:
                f.write(f"  最后100ep平均: {metrics['final_avg_100']:.2f}\n")
            f.write(f"\nEpisode长度:\n")
            f.write(f"  平均长度: {metrics['mean_episode_length']:.1f}\n")
            if metrics['mean_loss'] > 0:
                f.write(f"\n损失:\n")
                f.write(f"  平均损失: {metrics['mean_loss']:.4f}\n")
                f.write(f"  最终损失: {metrics['final_loss']:.4f}\n")
            f.write(f"\n{'='*60}\n")
        
        self.log(f"训练指标已保存:")
        self.log(f"  JSON: {metrics_file}")
        self.log(f"  CSV: {self.csv_file}")
        self.log(f"  摘要: {summary_file}")
        
        return metrics
    
    def get_metrics(self):
        """获取训练指标"""
        return {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'losses': self.losses,
            'epsilons': self.epsilons,
            'detailed_records': self.detailed_records,
            'eval_records': self.eval_records
        }
    
    def save_checkpoint_info(self, episode, model_path, metric_value):
        """记录检查点保存信息"""
        checkpoint_info = {
            'episode': episode,
            'model_path': model_path,
            'metric_value': metric_value,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        checkpoint_file = os.path.join(self.task_dir, 'checkpoints.json')
        
        # 读取现有检查点
        checkpoints = []
        if os.path.exists(checkpoint_file):
            with open(checkpoint_file, 'r') as f:
                checkpoints = json.load(f)
        
        checkpoints.append(checkpoint_info)
        
        # 保存更新的检查点列表
        with open(checkpoint_file, 'w') as f:
            json.dump(checkpoints, f, indent=2)
    
    def get_task_id(self):
        """获取当前任务ID"""
        return self.task_id


