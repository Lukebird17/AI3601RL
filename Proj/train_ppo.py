"""
PPO训练脚本 - 用于MuJoCo连续控制
"""
import numpy as np
import torch
from agents import PPOAgent
from envs import make_mujoco_env
from utils import Logger, plot_training_curve
import argparse
import os


def train_ppo(env_name, config):
    """训练PPO智能体"""
    # 创建环境
    env = make_mujoco_env(env_name, 
                         normalize_obs=config.get('normalize_obs', True),
                         normalize_reward=config.get('normalize_reward', True))
    
    # 获取环境信息
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    # 创建智能体
    agent = PPOAgent(state_dim, action_dim, config)
    
    # 创建日志记录器
    logger = Logger(config['log_dir'], f"PPO_{env_name}")
    logger.log(f"环境: {env_name}")
    logger.log(f"状态维度: {state_dim}")
    logger.log(f"动作维度: {action_dim}")
    logger.log(f"使用设备: {agent.device}")
    logger.log(f"配置: {config}")
    
    # 训练循环
    total_steps = 0
    best_reward = -float('inf')
    
    for episode in range(config['num_episodes']):
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        
        done = False
        while not done:
            # 选择动作
            action, value, log_prob = agent.select_action(state)
            
            # 执行动作
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # 存储经验
            agent.store_transition(state, action, reward, value, log_prob, done)
            
            state = next_state
            episode_reward += reward
            episode_length += 1
            total_steps += 1
            
            # 更新智能体（每收集一定步数后更新）
            if total_steps % config['update_freq'] == 0:
                loss = agent.update(next_state)
                logger.log(f"步数 {total_steps}: 更新损失 = {loss:.4f}")
        
        # 如果episode结束时还有剩余经验，进行更新
        if len(agent.memory.states) > 0:
            loss = agent.update(state)
        
        # 记录episode信息
        logger.log_episode(episode + 1, episode_reward, episode_length)
        agent.episode_rewards.append(episode_reward)
        
        # 定期评估
        if (episode + 1) % config['eval_freq'] == 0:
            eval_reward = evaluate(env_name, agent, config['eval_episodes'])
            logger.log(f"Episode {episode + 1}: 评估奖励 = {eval_reward:.2f}")
            
            # 保存最佳模型
            if eval_reward > best_reward:
                best_reward = eval_reward
                save_path = os.path.join(config['model_dir'], 
                                        f"PPO_{env_name}_best.pth")
                agent.save(save_path)
                logger.log(f"保存最佳模型，奖励: {best_reward:.2f}")
        
        # 定期保存模型
        if (episode + 1) % config['save_freq'] == 0:
            save_path = os.path.join(config['model_dir'], 
                                    f"PPO_{env_name}_ep{episode+1}.pth")
            agent.save(save_path)
    
    # 保存最终模型
    final_path = os.path.join(config['model_dir'], f"PPO_{env_name}_final.pth")
    agent.save(final_path)
    
    # 保存训练曲线
    plot_path = os.path.join(config['result_dir'], f"PPO_{env_name}_training.png")
    plot_training_curve(agent.episode_rewards, agent.actor_losses, plot_path,
                       title=f"PPO Training - {env_name}")
    
    # 保存指标
    metrics = logger.save_metrics()
    
    env.close()
    return agent, metrics


def evaluate(env_name, agent, num_episodes=10):
    """评估智能体"""
    env = make_mujoco_env(env_name, normalize_obs=True, normalize_reward=False)
    total_rewards = []
    
    for _ in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action, _, _ = agent.select_action(state, evaluation=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = next_state
            episode_reward += reward
        
        total_rewards.append(episode_reward)
    
    env.close()
    return np.mean(total_rewards)


def main():
    parser = argparse.ArgumentParser(description='训练PPO智能体')
    parser.add_argument('--env_name', type=str, default='Hopper-v4',
                       help='MuJoCo环境名称')
    parser.add_argument('--num_episodes', type=int, default=2000,
                       help='训练episode数量')
    parser.add_argument('--learning_rate', type=float, default=3e-4,
                       help='学习率')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='批次大小')
    parser.add_argument('--gamma', type=float, default=0.99,
                       help='折扣因子')
    parser.add_argument('--gae_lambda', type=float, default=0.95,
                       help='GAE lambda参数')
    parser.add_argument('--clip_epsilon', type=float, default=0.2,
                       help='PPO裁剪参数')
    parser.add_argument('--ppo_epochs', type=int, default=10,
                       help='PPO更新轮数')
    parser.add_argument('--update_freq', type=int, default=2048,
                       help='更新频率（步数）')
    parser.add_argument('--eval_freq', type=int, default=50,
                       help='评估频率（episode）')
    parser.add_argument('--eval_episodes', type=int, default=5,
                       help='评估episode数量')
    parser.add_argument('--save_freq', type=int, default=100,
                       help='模型保存频率')
    
    args = parser.parse_args()
    
    config = {
        'num_episodes': args.num_episodes,
        'learning_rate': args.learning_rate,
        'batch_size': args.batch_size,
        'gamma': args.gamma,
        'gae_lambda': args.gae_lambda,
        'clip_epsilon': args.clip_epsilon,
        'ppo_epochs': args.ppo_epochs,
        'hidden_dim': 256,
        'entropy_coef': 0.01,
        'value_coef': 0.5,
        'max_grad_norm': 0.5,
        'update_freq': args.update_freq,
        'normalize_obs': True,
        'normalize_reward': True,
        'eval_freq': args.eval_freq,
        'eval_episodes': args.eval_episodes,
        'save_freq': args.save_freq,
        'log_dir': 'Proj/results/logs',
        'model_dir': 'Proj/models',
        'result_dir': 'Proj/results'
    }
    
    train_ppo(args.env_name, config)


if __name__ == '__main__':
    main()

