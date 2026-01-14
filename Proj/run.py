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

# 设置MuJoCo无头渲染环境变量（在导入gymnasium之前）
# 尝试使用EGL（如果可用），否则使用OSMesa
if 'DISPLAY' not in os.environ:
    # 无头服务器环境
    os.environ['MUJOCO_GL'] = 'egl'  # 优先使用EGL
    # 如果EGL不可用，可以尝试 'osmesa'
    # os.environ['MUJOCO_GL'] = 'osmesa'

from train_dqn import train_dqn, evaluate as evaluate_dqn
from train_ppo import train_ppo, evaluate as evaluate_ppo
from agents import DQNAgent, PPOAgent
from envs import make_atari_env, make_mujoco_env
from utils import plot_evaluation_results, save_gif
import glob


def find_latest_model(model_dir, env_name, algorithm):
    """
    查找最新的模型检查点（用于续训）
    
    Args:
        model_dir: 模型基础目录
        env_name: 环境名称
        algorithm: 算法名称 (DQN 或 PPO)
    
    Returns:
        最新模型的路径，如果没找到则返回None
    """
    # 任务文件夹名称（不带时间戳）
    task_folder = os.path.join(model_dir, f"{algorithm}_{env_name}")
    
    if not os.path.exists(task_folder):
        return None
    
    # 在任务文件夹中查找最新的episode检查点
    episode_models = glob.glob(os.path.join(task_folder, f"{algorithm}_{env_name}_ep*.pth"))
    
    if episode_models:
        # 提取episode数字并排序
        def get_episode_num(path):
            import re
            match = re.search(r'_ep(\d+)\.pth', path)
            return int(match.group(1)) if match else 0
        
        latest_model = max(episode_models, key=get_episode_num)
        print(f"✓ 找到最新的模型检查点: {latest_model}")
        return latest_model
    
    # 如果没有episode检查点，尝试final模型
    final_model = os.path.join(task_folder, f"{algorithm}_{env_name}_final.pth")
    if os.path.exists(final_model):
        print(f"✓ 找到最终模型: {final_model}")
        return final_model
    
    return None


# Atari游戏列表
ATARI_ENVS_V4 = [
    'BreakoutNoFrameskip-v4',
    'PongNoFrameskip-v4',
    'BoxingNoFrameskip-v4',
    'VideoPinballNoFrameskip-v4'
]

# Atari v5环境（新版本，推荐使用）
ATARI_ENVS_V5 = [
    'ALE/Breakout-v5',
    'ALE/Pong-v5',
    'ALE/Boxing-v5',
    'ALE/VideoPinball-v5'
]

ATARI_ENVS = ATARI_ENVS_V4 + ATARI_ENVS_V5  # 支持两个版本

# MuJoCo环境列表
MUJOCO_ENVS = [
    'Hopper-v4',
    'HalfCheetah-v4',
    'Ant-v4',
    'Humanoid-v4'
]


def normalize_env_name(env_name):
    """
    标准化环境名称，移除ALE/前缀
    用于文件路径和目录名称，让v4和v5环境平等对待
    
    例如: 'ALE/Pong-v5' -> 'Pong-v5'
          'PongNoFrameskip-v4' -> 'PongNoFrameskip-v4'
    """
    if env_name.startswith('ALE/'):
        return env_name[4:]  # 移除 'ALE/' 前缀
    return env_name


def get_env_specific_config(env_name, args):
    """
    获取环境特定的训练配置
    为不同难度的环境设置合理的训练参数和早停标准
    """
    env_type = get_env_type(env_name)
    
    # 基础配置
    config = {}
    
    if env_type == 'atari':
        # DQN配置 - 针对不同游戏优化（基于DQN论文和最佳实践）
        
        # 根据游戏难度和特性设置不同的训练参数
        if 'Pong' in env_name:
            # Pong: 最简单，收敛快
            default_episodes = 50000  # 约4-6小时
            default_lr = 2.5e-4  # 稍高学习率
            target_update = 1000
            print(f"🎮 Pong配置: 简单游戏，快速训练")
            
        elif 'Breakout' in env_name:
            # Breakout: 中等难度
            default_episodes = 5000  # 约10-15小时
            default_lr = 1e-4
            target_update = 1000
            print(f"🎮 Breakout配置: 中等难度")
            
        elif 'Boxing' in env_name:
            # Boxing: 需要学习对抗策略
            default_episodes = 3000  # 约6-10小时
            default_lr = 1e-4
            target_update = 1000
            print(f"🎮 Boxing配置: 对抗游戏")
            
        elif 'VideoPinball' in env_name or 'Pinball' in env_name:
            # VideoPinball: 较复杂，需要更长训练
            default_episodes = 8000  # 约15-20小时
            default_lr = 1e-4
            target_update = 1000
            print(f"🎮 VideoPinball配置: 复杂游戏，需要更多训练")
            
        else:
            # 其他Atari游戏默认配置
            default_episodes = 5000
            default_lr = 1e-4
            target_update = 1000
            print(f"🎮 Atari默认配置")
        
        config.update({
            'num_episodes': args.num_episodes if args.num_episodes else default_episodes,
            'learning_rate': args.learning_rate if args.learning_rate else default_lr,
            'batch_size': args.batch_size if args.batch_size else 32,
            'target_update_freq': target_update,
        })
        print(f"   Episodes: {config['num_episodes']}, LR: {default_lr}")
        
        # 默认禁用早停
        early_stop_patience = None
        early_stop_min_delta = 0.0
            
    elif env_type == 'mujoco':
        # MuJoCo环境配置 - 优化版超参数（基于最佳实践）
        if 'Hopper' in env_name:
            # Hopper: 相对简单，期望奖励 ~3000+
            default_episodes = 50000
            default_lr = 3e-4
            default_batch_size = 64  # 业界标准：64！关键修改
            default_update_freq = 2048
            default_entropy = 0.0  # 业界标准：0！随机策略本身已有探索
            default_hidden_dim = 64
            normalize_reward = False
            print(f"🚀 Hopper配置(业界标准): lr={default_lr}, batch={default_batch_size}, hidden={default_hidden_dim}, entropy={default_entropy}")
            
        elif 'HalfCheetah' in env_name:
            # HalfCheetah: 中等难度，期望奖励 ~4000+
            default_episodes = 3000
            default_lr = 3e-4
            default_batch_size = 64  # 业界标准
            default_update_freq = 2048
            default_entropy = 0.0  # 业界标准
            default_hidden_dim = 64
            normalize_reward = False
            print(f"🚀 HalfCheetah配置(业界标准): lr={default_lr}, batch={default_batch_size}, hidden={default_hidden_dim}")
            
        elif 'Ant' in env_name:
            # Ant: 较复杂，期望奖励 ~3000+
            default_episodes = 50000
            default_lr = 3e-4
            default_batch_size = 64  # 业界标准
            default_update_freq = 2048
            default_entropy = 0.0  # 业界标准
            default_hidden_dim = 256
            normalize_reward = False
            print(f"🚀 Ant配置(业界标准): lr={default_lr}, batch={default_batch_size}, hidden={default_hidden_dim}")
            
        elif 'Humanoid' in env_name:
            # Humanoid: 非常复杂，期望奖励 ~5000+
            default_episodes = 200000
            default_lr = 3e-4
            default_batch_size = 64  # 业界标准：即使Humanoid也用64
            default_update_freq = 2048
            default_entropy = 0.01  # Humanoid保持0.01增加探索
            default_hidden_dim = 256
            normalize_reward = False
            print(f"🚀 Humanoid配置(业界标准): lr={default_lr}, batch={default_batch_size}, hidden={default_hidden_dim}, entropy={default_entropy}")
            
        else:
            # 其他环境
            default_episodes = 10000
            default_lr = 3e-4
            default_batch_size = 64
            default_update_freq = 2048
            default_entropy = 0.01
            default_hidden_dim = 256
            normalize_reward = True
        
        # 默认禁用早停
        early_stop_patience = None
        early_stop_min_delta = 0.0
        
        # PPO优化配置
        config.update({
            'num_episodes': args.num_episodes if args.num_episodes else default_episodes,
            'learning_rate': args.learning_rate if args.learning_rate else default_lr,
            'batch_size': args.batch_size if args.batch_size else default_batch_size,
            'update_freq': default_update_freq,
            'entropy_coef': default_entropy,
            'hidden_dim': default_hidden_dim,  # 添加hidden_dim配置
            'normalize_reward': normalize_reward,
        })
    
    # 允许命令行参数覆盖早停配置
    if args.early_stop_patience is not None:
        if args.early_stop_patience == 0:
            config['early_stop_patience'] = None  # 显式禁用早停
            config['early_stop_min_delta'] = 0.0
        else:
            config['early_stop_patience'] = args.early_stop_patience
            config['early_stop_min_delta'] = args.early_stop_min_delta if args.early_stop_min_delta is not None else 0.0
    else:
        # 使用默认配置（已禁用早停）
        config['early_stop_patience'] = early_stop_patience
        config['early_stop_min_delta'] = early_stop_min_delta
    
    return config


def fix_env_name(env_name):
    """
    修复环境名称：v5版本必须有ALE/前缀
    例如: Breakout-v5 -> ALE/Breakout-v5
          ALE/Breakout-v5 -> ALE/Breakout-v5 (不变)
          BreakoutNoFrameskip-v4 -> BreakoutNoFrameskip-v4 (不变)
    """
    # 如果是v5版本但没有ALE/前缀，自动添加
    if env_name.endswith('-v5') and not env_name.startswith('ALE/'):
        return f'ALE/{env_name}'
    return env_name


def get_env_type(env_name):
    """判断环境类型"""
    # 检查是否是Atari环境（支持v4和v5）
    if any(env in env_name for env in ['Breakout', 'Pong', 'Boxing', 'VideoPinball']):
        return 'atari'
    # 检查ALE前缀（v5格式）
    elif env_name.startswith('ALE/'):
        return 'atari'
    # 检查MuJoCo环境
    elif any(env in env_name for env in ['Hopper', 'HalfCheetah', 'Ant', 'Humanoid']):
        return 'mujoco'
    else:
        raise ValueError(f"未知环境: {env_name}")


def train(env_name, args):
    """训练智能体"""
    env_type = get_env_type(env_name)
    
    # 标准化环境名称（移除ALE/前缀用于保存路径）
    normalized_env_name = normalize_env_name(env_name)
    
    # 获取环境特定配置
    env_config = get_env_specific_config(env_name, args)
    
    # 确定算法类型
    algo_name = "DQN" if env_type == 'atari' else "PPO"
    
    # 处理续训
    resume_from = args.resume
    if resume_from == "auto":
        # 自动查找最新模型（使用标准化名称）
        resume_from = find_latest_model('outputs/models', normalized_env_name, algo_name)
        if resume_from is None:
            print("⚠️  没有找到可续训的模型，将从头开始训练")
        else:
            print(f"🔄 自动续训模式，将从最新模型继续: {resume_from}")
    elif resume_from:
        # 用户指定了续训路径
        if not os.path.exists(resume_from):
            print(f"❌ 错误: 指定的续训模型不存在: {resume_from}")
            return
        print(f"🔄 续训模式，从指定模型继续: {resume_from}")
    
    if env_type == 'atari':
        print(f"训练DQN智能体在 {env_name} 环境")
        config = {
            'num_episodes': env_config['num_episodes'],
            'learning_rate': env_config['learning_rate'],
            'batch_size': env_config['batch_size'],
            'gamma': args.gamma,
            'buffer_size': 100000,  # DQN论文标准：1M frames / ~100K transitions
            'epsilon_start': 1.0,
            'epsilon_min': 0.01,  # v5推荐：0.01（更多探索）
            'epsilon_decay': 0.9999,  # 线性衰减到epsilon_min
            'target_update_freq': env_config.get('target_update_freq', 1000),
            'learning_starts': 10000,  # 预填充经验池
            'eval_freq': 50000,  # 定期评估
            'eval_episodes': 5,
            'save_freq': 500,  # 定期保存
            'early_stop_patience': env_config['early_stop_patience'],
            'early_stop_min_delta': env_config['early_stop_min_delta'],
            'log_dir': 'outputs/results/logs',
            'model_dir': 'outputs/models',
            'result_dir': 'outputs/results'
        }
        
        # 打印训练配置
        if config['early_stop_patience'] is not None:
            print(f"📊 早停配置: patience={config['early_stop_patience']} (评估次数), min_delta={config['early_stop_min_delta']:.1f}")
        else:
            print(f"⏱️  早停已禁用，将完整训练 {config['num_episodes']} 个episodes")
        
        # 使用原始env_name创建环境，使用normalized_env_name保存
        agent, metrics = train_dqn(env_name, config, resume_from=resume_from)
        
    elif env_type == 'mujoco':
        print(f"训练PPO智能体在 {env_name} 环境")
        
        # 根据环境配置选择是否归一化奖励
        normalize_reward = env_config.get('normalize_reward', True)
        if not normalize_reward:
            print(f"⚠️  该环境禁用了奖励归一化，将使用原始奖励信号")
        
        config = {
            'num_episodes': env_config['num_episodes'],
            'learning_rate': env_config['learning_rate'],
            'batch_size': env_config['batch_size'],
            'gamma': args.gamma,
            'gae_lambda': 0.95,
            'clip_epsilon': 0.2,
            'ppo_epochs': 10,
            'hidden_dim': 256,
            'entropy_coef': env_config.get('entropy_coef', 0.01),
            'value_coef': 0.5,
            'max_grad_norm': 0.5,
            'update_freq': env_config.get('update_freq', 2048),
            'normalize_obs': True,
            'normalize_reward': normalize_reward,
            'eval_freq': 50,
            'eval_episodes': 5,
            'save_freq': 50,
            'early_stop_patience': env_config['early_stop_patience'],
            'early_stop_min_delta': env_config['early_stop_min_delta'],
            'log_dir': 'outputs/results/logs',
            'model_dir': 'outputs/models',
            'result_dir': 'outputs/results'
        }
        
        # 打印训练配置
        if config['early_stop_patience'] is not None:
            total_eval_episodes = config['early_stop_patience'] * config['eval_freq']
            print(f"📊 早停配置: patience={config['early_stop_patience']} (评估次数), min_delta={config['early_stop_min_delta']:.1f}")
            print(f"   最多在 {total_eval_episodes} 个episodes后触发早停")
        else:
            print(f"⏱️  早停已禁用，将完整训练 {config['num_episodes']} 个episodes")
        
        agent, metrics = train_ppo(env_name, config, resume_from=resume_from)
    
    # 确定算法类型
    algo_name = "DQN" if env_type == 'atari' else "PPO"
    
    print("\n" + "="*60)
    print("🎉 训练完成!")
    print(f"总Episodes: {metrics['total_episodes']}")
    training_time = metrics.get('training_time_seconds', metrics.get('training_time', 0))
    print(f"训练时间: {training_time:.2f} 秒 ({training_time/3600:.2f} 小时)")
    print(f"平均奖励: {np.mean(metrics['episode_rewards']):.2f}")
    print(f"最佳奖励: {np.max(metrics['episode_rewards']):.2f}")
    print("="*60)
    print("📁 已保存的文件:")
    print(f"  模型目录: outputs/models/{algo_name}_{normalized_env_name}/")
    print(f"  日志目录: outputs/results/logs/{algo_name}_{normalized_env_name}/")
    print("\n💡 使用评估命令:")
    print(f"  python run.py --env_name {env_name} --mode eval --model_path outputs/models/{algo_name}_{normalized_env_name}/{algo_name}_{normalized_env_name}_best.pth")
    print("\n或使用自动续训:")
    print(f"  python run.py --env_name {env_name} --mode train --resume auto")
    print("="*60)


def evaluate_agent(env_name, model_path, args):
    """评估智能体"""
    # 修复环境名称（v5需要ALE/前缀）
    env_name = fix_env_name(env_name)
    
    env_type = get_env_type(env_name)
    
    # 标准化环境名称（移除ALE/前缀用于保存路径）
    normalized_env_name = normalize_env_name(env_name)
    
    print(f"评估智能体在 {env_name} 环境")
    print(f"加载模型: {model_path}")
    
    if env_type == 'atari':
        # 创建环境和智能体（保存视频时需要rgb_array模式）
        render_mode = 'rgb_array' if args.save_video else None
        env = make_atari_env(env_name, render_mode=render_mode)
        obs_shape = env.observation_space.shape
        n_actions = env.action_space.n
        input_shape = (obs_shape[2], obs_shape[0], obs_shape[1])
        
        config = {'learning_rate': 1e-4, 'batch_size': 32, 'gamma': 0.99,
                 'buffer_size': 100000, 'epsilon_start': 0.0, 'epsilon_min': 0.0,
                 'epsilon_decay': 1.0, 'target_update_freq': 1000, 'learning_starts': 0}
        
        agent = DQNAgent(input_shape, n_actions, config)
        agent.load(model_path, load_optimizer=False)  # 评估时不加载优化器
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
            
            # 保存视频（优化：限制帧数、缩小尺寸）
            if save_video and len(frames) > 0:
                video_dir = f"outputs/videos/DQN_{normalized_env_name}"
                os.makedirs(video_dir, exist_ok=True)
                video_path = os.path.join(video_dir, f"episode_{ep+1}.gif")
                save_gif(frames, video_path, fps=30, max_frames=300, resize=(320, 320))
        
        env.close()
        
    elif env_type == 'mujoco':
        # 创建环境和智能体（保存视频时需要rgb_array模式）
        render_mode = 'rgb_array' if args.save_video else None
        env = make_mujoco_env(env_name, normalize_obs=True, normalize_reward=False, render_mode=render_mode)
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        
        config = {'learning_rate': 3e-4, 'batch_size': 64, 'gamma': 0.99,
                 'gae_lambda': 0.95, 'clip_epsilon': 0.2, 'ppo_epochs': 10,
                 'hidden_dim': 256, 'entropy_coef': 0.01, 'value_coef': 0.5,
                 'max_grad_norm': 0.5}
        
        agent = PPOAgent(state_dim, action_dim, config)
        agent.load(model_path, load_optimizer=False)  # 评估时不加载优化器
        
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
            
            # 保存视频（优化：限制帧数、缩小尺寸）
            if args.save_video and len(frames) > 0:
                video_dir = f"outputs/videos/PPO_{normalized_env_name}"
                os.makedirs(video_dir, exist_ok=True)
                video_path = os.path.join(video_dir, f"episode_{ep+1}.gif")
                save_gif(frames, video_path, fps=30, max_frames=500, resize=(320, 320))
        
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
        algo_name = "DQN" if env_type == 'atari' else "PPO"
        eval_dir = f"outputs/evaluation/{algo_name}_{normalized_env_name}"
        os.makedirs(eval_dir, exist_ok=True)
        plot_path = os.path.join(eval_dir, "evaluation_results.png")
        plot_evaluation_results(eval_rewards, plot_path, 
                               title=f"Evaluation Results - {env_name}")


def main():
    parser = argparse.ArgumentParser(description='强化学习项目 - DQN和PPO')
    parser.add_argument('--env_name', type=str, required=True,
                       help='环境名称 (例如: BreakoutNoFrameskip-v4 或 Hopper-v4)')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'eval'],
                       help='运行模式: train或eval')
    parser.add_argument('--resume', type=str, default=None,
                       help='续训模式：指定要继续训练的模型路径，或使用 "auto" 自动查找最新模型')
    parser.add_argument('--model_path', type=str, default=None,
                       help='评估模式下的模型路径')
    parser.add_argument('--num_episodes', type=int, default=None,
                       help='训练episode数量')
    parser.add_argument('--num_eval_episodes', type=int, default=2,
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
    parser.add_argument('--early_stop_patience', type=int, default=None,
                       help='早停耐心值：连续多少次评估没有提升就停止（默认根据环境自动设置，设为0禁用）')
    parser.add_argument('--early_stop_min_delta', type=float, default=None,
                       help='早停最小提升阈值：评估奖励提升小于此值视为无提升（默认根据环境自动设置）')
    
    args = parser.parse_args()
    
    # 设置随机种子
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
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

