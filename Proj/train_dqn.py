"""
DQN训练脚本 - 用于Atari游戏
"""
import numpy as np
import torch
from agents import DQNAgent
from envs import make_atari_env
from utils import Logger, plot_training_curve
import argparse
import os


def train_dqn(env_name, config):
    """训练DQN智能体"""
    # 创建环境
    env = make_atari_env(env_name)
    
    # 获取环境信息
    obs_shape = env.observation_space.shape
    n_actions = env.action_space.n
    
    # 调整输入形状 (H, W, C) -> (C, H, W)
    input_shape = (obs_shape[2], obs_shape[0], obs_shape[1])
    
    # 创建智能体
    agent = DQNAgent(input_shape, n_actions, config)
    
    # 创建日志记录器
    logger = Logger(config['log_dir'], f"DQN_{env_name}")
    logger.log(f"环境: {env_name}")
    logger.log(f"观察空间: {obs_shape}")
    logger.log(f"动作空间: {n_actions}")
    logger.log(f"使用设备: {agent.device}")
    logger.log(f"配置: {config}")
    
    # 训练循环
    total_steps = 0
    best_reward = -float('inf')
    
    for episode in range(config['num_episodes']):
        obs, _ = env.reset()
        obs = np.transpose(obs, (2, 0, 1))  # (H, W, C) -> (C, H, W)
        episode_reward = 0
        episode_length = 0
        episode_loss = []
        
        done = False
        while not done:
            # 选择动作
            action = agent.select_action(obs)
            
            # 执行动作
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_obs = np.transpose(next_obs, (2, 0, 1))
            done = terminated or truncated
            
            # 存储经验
            agent.store_transition(obs, action, reward, next_obs, done)
            
            # 更新智能体
            loss = agent.update()
            if loss is not None:
                episode_loss.append(loss)
            
            obs = next_obs
            episode_reward += reward
            episode_length += 1
            total_steps += 1
            
            # 定期评估
            if total_steps % config['eval_freq'] == 0:
                eval_reward = evaluate(env_name, agent, config['eval_episodes'])
                logger.log(f"步数 {total_steps}: 评估奖励 = {eval_reward:.2f}")
                
                # 保存最佳模型
                if eval_reward > best_reward:
                    best_reward = eval_reward
                    save_path = os.path.join(config['model_dir'], 
                                            f"DQN_{env_name}_best.pth")
                    agent.save(save_path)
                    logger.log(f"保存最佳模型，奖励: {best_reward:.2f}")
        
        # 记录episode信息
        avg_loss = np.mean(episode_loss) if episode_loss else 0
        logger.log_episode(episode + 1, episode_reward, episode_length, 
                          avg_loss, agent.epsilon)
        
        agent.episode_rewards.append(episode_reward)
        
        # 定期保存模型
        if (episode + 1) % config['save_freq'] == 0:
            save_path = os.path.join(config['model_dir'], 
                                    f"DQN_{env_name}_ep{episode+1}.pth")
            agent.save(save_path)
    
    # 保存最终模型
    final_path = os.path.join(config['model_dir'], f"DQN_{env_name}_final.pth")
    agent.save(final_path)
    
    # 保存训练曲线
    plot_path = os.path.join(config['result_dir'], f"DQN_{env_name}_training.png")
    plot_training_curve(agent.episode_rewards, agent.losses, plot_path,
                       title=f"DQN Training - {env_name}")
    
    # 保存指标
    metrics = logger.save_metrics()
    
    env.close()
    return agent, metrics


def evaluate(env_name, agent, num_episodes=10):
    """评估智能体"""
    env = make_atari_env(env_name)
    total_rewards = []
    
    for _ in range(num_episodes):
        obs, _ = env.reset()
        obs = np.transpose(obs, (2, 0, 1))
        episode_reward = 0
        done = False
        
        while not done:
            action = agent.select_action(obs, evaluation=True)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_obs = np.transpose(next_obs, (2, 0, 1))
            done = terminated or truncated
            obs = next_obs
            episode_reward += reward
        
        total_rewards.append(episode_reward)
    
    env.close()
    return np.mean(total_rewards)


def main():
    parser = argparse.ArgumentParser(description='训练DQN智能体')
    parser.add_argument('--env_name', type=str, default='BreakoutNoFrameskip-v4',
                       help='Atari环境名称')
    parser.add_argument('--num_episodes', type=int, default=10000,
                       help='训练episode数量')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='学习率')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='批次大小')
    parser.add_argument('--gamma', type=float, default=0.99,
                       help='折扣因子')
    parser.add_argument('--buffer_size', type=int, default=100000,
                       help='经验回放缓冲区大小')
    parser.add_argument('--target_update_freq', type=int, default=1000,
                       help='目标网络更新频率')
    parser.add_argument('--eval_freq', type=int, default=50000,
                       help='评估频率')
    parser.add_argument('--eval_episodes', type=int, default=5,
                       help='评估episode数量')
    parser.add_argument('--save_freq', type=int, default=1000,
                       help='模型保存频率')
    
    args = parser.parse_args()
    
    config = {
        'num_episodes': args.num_episodes,
        'learning_rate': args.learning_rate,
        'batch_size': args.batch_size,
        'gamma': args.gamma,
        'buffer_size': args.buffer_size,
        'epsilon_start': 1.0,
        'epsilon_min': 0.01,
        'epsilon_decay': 0.9999,
        'target_update_freq': args.target_update_freq,
        'learning_starts': 10000,
        'eval_freq': args.eval_freq,
        'eval_episodes': args.eval_episodes,
        'save_freq': args.save_freq,
        'log_dir': 'Proj/results/logs',
        'model_dir': 'Proj/models',
        'result_dir': 'Proj/results'
    }
    
    train_dqn(args.env_name, config)


if __name__ == '__main__':
    main()

