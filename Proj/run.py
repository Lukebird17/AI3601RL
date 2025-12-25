"""
统一的入口文件
用于训练和评估DQN（Atari）和PPO（MuJoCo）智能体

使用方法:
  训练DQN: python run.py --env_name BreakoutNoFrameskip-v4 --mode train
  评估DQN: python run.py --env_name BreakoutNoFrameskip-v4 --mode eval --model_path models/DQN_best.pth
  训练PPO: python run.py --env_name Hopper-v4 --mode train
  评估PPO: python run.py --env_name Hopper-v4 --mode eval --model_path models/PPO_best.pth
"""
import argparse
import os
import sys
import numpy as np
import torch
from train_dqn import train_dqn, evaluate as evaluate_dqn
from train_ppo import train_ppo, evaluate as evaluate_ppo
from agents import DQNAgent, PPOAgent
from envs import make_atari_env, make_mujoco_env
from utils import plot_evaluation_results
import imageio


# Atari游戏列表
ATARI_ENVS = [
    'BreakoutNoFrameskip-v4',
    'PongNoFrameskip-v4',
    'BoxingNoFrameskip-v4',
    'VideoPinballNoFrameskip-v4'
]

# MuJoCo环境列表
MUJOCO_ENVS = [
    'Hopper-v4',
    'HalfCheetah-v4',
    'Ant-v4',
    'Humanoid-v4'
]


def get_env_type(env_name):
    """判断环境类型"""
    if any(env in env_name for env in ['Breakout', 'Pong', 'Boxing', 'VideoPinball']):
        return 'atari'
    elif any(env in env_name for env in ['Hopper', 'HalfCheetah', 'Ant', 'Humanoid']):
        return 'mujoco'
    else:
        raise ValueError(f"未知环境: {env_name}")


def train(env_name, args):
    """训练智能体"""
    env_type = get_env_type(env_name)
    
    if env_type == 'atari':
        print(f"训练DQN智能体在 {env_name} 环境")
        config = {
            'num_episodes': args.num_episodes,
            'learning_rate': args.learning_rate,
            'batch_size': args.batch_size,
            'gamma': args.gamma,
            'buffer_size': 100000,
            'epsilon_start': 1.0,
            'epsilon_min': 0.01,
            'epsilon_decay': 0.9999,
            'target_update_freq': 1000,
            'learning_starts': 10000,
            'eval_freq': 50000,
            'eval_episodes': 5,
            'save_freq': 1000,
            'log_dir': 'Proj/results/logs',
            'model_dir': 'Proj/models',
            'result_dir': 'Proj/results'
        }
        agent, metrics = train_dqn(env_name, config)
        
    elif env_type == 'mujoco':
        print(f"训练PPO智能体在 {env_name} 环境")
        config = {
            'num_episodes': args.num_episodes,
            'learning_rate': args.learning_rate,
            'batch_size': args.batch_size,
            'gamma': args.gamma,
            'gae_lambda': 0.95,
            'clip_epsilon': 0.2,
            'ppo_epochs': 10,
            'hidden_dim': 256,
            'entropy_coef': 0.01,
            'value_coef': 0.5,
            'max_grad_norm': 0.5,
            'update_freq': 2048,
            'normalize_obs': True,
            'normalize_reward': True,
            'eval_freq': 50,
            'eval_episodes': 5,
            'save_freq': 100,
            'log_dir': 'Proj/results/logs',
            'model_dir': 'Proj/models',
            'result_dir': 'Proj/results'
        }
        agent, metrics = train_ppo(env_name, config)
    
    print("\n" + "="*60)
    print("训练完成!")
    print(f"总Episodes: {metrics['total_episodes']}")
    print(f"训练时间: {metrics['training_time']:.2f} 秒")
    print(f"平均奖励: {np.mean(metrics['episode_rewards']):.2f}")
    print(f"最佳奖励: {np.max(metrics['episode_rewards']):.2f}")
    print("="*60)


def evaluate_agent(env_name, model_path, args):
    """评估智能体"""
    env_type = get_env_type(env_name)
    
    print(f"评估智能体在 {env_name} 环境")
    print(f"加载模型: {model_path}")
    
    if env_type == 'atari':
        # 创建环境和智能体
        env = make_atari_env(env_name)
        obs_shape = env.observation_space.shape
        n_actions = env.action_space.n
        input_shape = (obs_shape[2], obs_shape[0], obs_shape[1])
        
        config = {'learning_rate': 1e-4, 'batch_size': 32, 'gamma': 0.99,
                 'buffer_size': 100000, 'epsilon_start': 0.0, 'epsilon_min': 0.0,
                 'epsilon_decay': 1.0, 'target_update_freq': 1000, 'learning_starts': 0}
        
        agent = DQNAgent(input_shape, n_actions, config)
        agent.load(model_path)
        agent.epsilon = 0.0  # 评估时不探索
        
        # 评估
        eval_rewards = []
        render = args.render
        save_video = args.save_video
        
        for ep in range(args.num_eval_episodes):
            obs, _ = env.reset()
            obs = np.transpose(obs, (2, 0, 1))
            episode_reward = 0
            frames = []
            done = False
            
            while not done:
                if save_video:
                    # 保存帧用于生成视频
                    frame = env.render()
                    if frame is not None:
                        frames.append(frame)
                
                action = agent.select_action(obs, evaluation=True)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                next_obs = np.transpose(next_obs, (2, 0, 1))
                done = terminated or truncated
                obs = next_obs
                episode_reward += reward
            
            eval_rewards.append(episode_reward)
            print(f"Episode {ep+1}: Reward = {episode_reward:.2f}")
            
            # 保存视频
            if save_video and len(frames) > 0:
                video_path = f"Proj/results/videos/DQN_{env_name}_ep{ep+1}.gif"
                os.makedirs(os.path.dirname(video_path), exist_ok=True)
                imageio.mimsave(video_path, frames, fps=30)
                print(f"视频已保存到: {video_path}")
        
        env.close()
        
    elif env_type == 'mujoco':
        # 创建环境和智能体
        env = make_mujoco_env(env_name, normalize_obs=True, normalize_reward=False)
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        
        config = {'learning_rate': 3e-4, 'batch_size': 64, 'gamma': 0.99,
                 'gae_lambda': 0.95, 'clip_epsilon': 0.2, 'ppo_epochs': 10,
                 'hidden_dim': 256, 'entropy_coef': 0.01, 'value_coef': 0.5,
                 'max_grad_norm': 0.5}
        
        agent = PPOAgent(state_dim, action_dim, config)
        agent.load(model_path)
        
        # 评估
        eval_rewards = []
        
        for ep in range(args.num_eval_episodes):
            state, _ = env.reset()
            episode_reward = 0
            frames = []
            done = False
            
            while not done:
                if args.save_video:
                    frame = env.render()
                    if frame is not None:
                        frames.append(frame)
                
                action, _, _ = agent.select_action(state, evaluation=True)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                state = next_state
                episode_reward += reward
            
            eval_rewards.append(episode_reward)
            print(f"Episode {ep+1}: Reward = {episode_reward:.2f}")
            
            # 保存视频
            if args.save_video and len(frames) > 0:
                video_path = f"Proj/results/videos/PPO_{env_name}_ep{ep+1}.gif"
                os.makedirs(os.path.dirname(video_path), exist_ok=True)
                imageio.mimsave(video_path, frames, fps=30)
                print(f"视频已保存到: {video_path}")
        
        env.close()
    
    # 打印统计信息
    print("\n" + "="*60)
    print("评估结果:")
    print(f"平均奖励: {np.mean(eval_rewards):.2f} ± {np.std(eval_rewards):.2f}")
    print(f"最大奖励: {np.max(eval_rewards):.2f}")
    print(f"最小奖励: {np.min(eval_rewards):.2f}")
    print("="*60)
    
    # 保存评估结果图
    if len(eval_rewards) > 0:
        plot_path = f"Proj/results/{env_type}_{env_name}_evaluation.png"
        plot_evaluation_results(eval_rewards, plot_path, 
                               title=f"Evaluation Results - {env_name}")


def main():
    parser = argparse.ArgumentParser(description='强化学习项目 - DQN和PPO')
    parser.add_argument('--env_name', type=str, required=True,
                       help='环境名称 (例如: BreakoutNoFrameskip-v4 或 Hopper-v4)')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'eval'],
                       help='运行模式: train或eval')
    parser.add_argument('--model_path', type=str, default=None,
                       help='评估模式下的模型路径')
    parser.add_argument('--num_episodes', type=int, default=None,
                       help='训练episode数量')
    parser.add_argument('--num_eval_episodes', type=int, default=10,
                       help='评估episode数量')
    parser.add_argument('--learning_rate', type=float, default=None,
                       help='学习率')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='批次大小')
    parser.add_argument('--gamma', type=float, default=0.99,
                       help='折扣因子')
    parser.add_argument('--render', action='store_true',
                       help='评估时渲染环境')
    parser.add_argument('--save_video', action='store_true',
                       help='保存评估视频')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    
    args = parser.parse_args()
    
    # 设置随机种子
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # 根据环境类型设置默认参数
    env_type = get_env_type(args.env_name)
    if args.num_episodes is None:
        args.num_episodes = 10000 if env_type == 'atari' else 2000
    if args.learning_rate is None:
        args.learning_rate = 1e-4 if env_type == 'atari' else 3e-4
    if args.batch_size is None:
        args.batch_size = 32 if env_type == 'atari' else 64
    
    # 执行相应操作
    if args.mode == 'train':
        train(args.env_name, args)
    elif args.mode == 'eval':
        if args.model_path is None:
            print("错误: 评估模式需要指定 --model_path")
            sys.exit(1)
        evaluate_agent(args.env_name, args.model_path, args)


if __name__ == '__main__':
    main()

