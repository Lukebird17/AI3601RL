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


def normalize_env_name(env_name):
    """标准化环境名称，移除ALE/前缀"""
    if env_name.startswith('ALE/'):
        return env_name[4:]
    return env_name


def train_dqn(env_name, config, resume_from=None):
    """
    训练DQN智能体
    
    Args:
        env_name: 环境名称（可能包含ALE/前缀）
        config: 配置字典
        resume_from: 续训的模型路径（None表示从头开始）
    """
    # 标准化环境名称（移除ALE/前缀用于保存路径）
    normalized_env_name = normalize_env_name(env_name)
    
    # 创建环境（使用原始名称）
    env = make_atari_env(env_name)
    
    # 获取环境信息
    obs_shape = env.observation_space.shape
    n_actions = env.action_space.n
    
    # 调整输入形状 (H, W, C) -> (C, H, W)
    input_shape = (obs_shape[2], obs_shape[0], obs_shape[1])
    
    # 创建智能体
    agent = DQNAgent(input_shape, n_actions, config)
    
    # 断点续训
    start_episode = 0
    best_reward = -float('inf')
    task_id = config.get('task_id', None)  # 获取task_id用于续训
    
    if resume_from and os.path.exists(resume_from):
        print(f"\n🔄 从检查点恢复训练: {resume_from}")
        checkpoint_info = agent.load(resume_from, load_optimizer=True)
        start_episode = checkpoint_info['episode']
        best_reward = checkpoint_info['best_reward']
        task_id = checkpoint_info.get('task_id', task_id)  # 从checkpoint恢复task_id
        # agent.steps 和 agent.epsilon 已在load中恢复
        print(f"✓ 将从 Episode {start_episode + 1} 继续训练")
        print(f"  检查点episode: {start_episode}, 训练循环将从episode {start_episode}开始")
        print(f"  记录到CSV的episode将从 {start_episode + 1} 开始\n")
    
    # 更新config中的task_id（用于后续保存）
    if task_id:
        config['task_id'] = task_id
    
    # 创建日志记录器（使用标准化名称）
    logger = Logger(config['log_dir'], f"DQN_{normalized_env_name}", task_id=task_id)
    
    # 更新task_id（如果是新任务）
    if not task_id:
        task_id = logger.get_task_id()
        config['task_id'] = task_id
    
    # 为每个任务创建独立的模型保存目录
    task_model_dir = os.path.join(config['model_dir'], task_id)
    os.makedirs(task_model_dir, exist_ok=True)
    config['task_model_dir'] = task_model_dir
    
    if start_episode == 0:
        logger.log(f"环境: {env_name}")
        logger.log(f"观察空间: {obs_shape}")
        logger.log(f"动作空间: {n_actions}")
        logger.log(f"使用设备: {agent.device}")
        logger.log(f"配置: {config}")
        logger.log("="*60)
        logger.log("📁 模型保存设置:")
        logger.log(f"  任务ID: {task_id}")
        logger.log(f"  保存目录: {task_model_dir}")
        logger.log(f"  最佳模型: 每{config['eval_freq']}步评估并保存最佳")
        logger.log(f"  检查点: 每{config['save_freq']}个episodes保存")
        logger.log(f"  最终模型: 训练结束时保存")
        logger.log("="*60)
    else:
        logger.log(f"\n🔄 续训开始 - Episode {start_episode + 1}")
        logger.log(f"  已完成steps: {agent.steps}")
        logger.log(f"  当前epsilon: {agent.epsilon:.4f}")
        logger.log(f"  历史最佳奖励: {best_reward:.2f}")
        logger.log("="*60)
    
    # 训练循环
    total_steps = agent.steps  # 使用加载的steps
    
    # 早停机制
    early_stop_patience = config.get('early_stop_patience', None)  # 连续多少次评估没有提升
    early_stop_min_delta = config.get('early_stop_min_delta', 0.0)  # 最小提升阈值
    no_improvement_count = 0
    last_best_step = agent.steps  # 从当前steps开始计数
    should_stop = False
    
    if early_stop_patience is not None:
        logger.log(f"⏸️  早停机制已启用: patience={early_stop_patience}, min_delta={early_stop_min_delta}")
    
    for episode in range(start_episode, config['num_episodes']):
        if should_stop:
            break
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
                eval_rewards = evaluate(env_name, agent, config['eval_episodes'])
                eval_mean = np.mean(eval_rewards)
                eval_std = np.std(eval_rewards)
                logger.log_eval(total_steps, eval_mean, eval_std)
                
                # 保存最佳模型
                improvement = eval_mean - best_reward
                if improvement > early_stop_min_delta:
                    # 有提升
                    best_reward = eval_mean
                    no_improvement_count = 0
                    last_best_step = total_steps
                    save_path = os.path.join(task_model_dir, 
                                            f"DQN_{normalized_env_name}_best.pth")
                    agent.save(save_path, episode=episode+1, best_reward=best_reward, task_id=config.get('task_id'))
                    logger.log(f"🌟 保存最佳模型，评估奖励: {best_reward:.2f} ± {eval_std:.2f} (提升: +{improvement:.2f})")
                    logger.save_checkpoint_info(total_steps, save_path, best_reward)
                else:
                    # 没有提升
                    if early_stop_patience is not None:
                        no_improvement_count += 1
                        logger.log(f"📊 无提升 ({no_improvement_count}/{early_stop_patience}), 当前: {eval_mean:.2f}, 最佳: {best_reward:.2f}")
                        
                        # 早停判断
                        if no_improvement_count >= early_stop_patience:
                            logger.log("="*60)
                            logger.log("🛑 早停触发！")
                            logger.log(f"   连续 {early_stop_patience} 次评估没有提升")
                            logger.log(f"   最佳评估奖励: {best_reward:.2f} (Step {last_best_step})")
                            logger.log(f"   当前评估奖励: {eval_mean:.2f} (Step {total_steps})")
                            logger.log(f"   总训练Episodes: {episode + 1}")
                            logger.log(f"   总训练Steps: {total_steps}")
                            logger.log("="*60)
                            should_stop = True
                            break
        
        # 记录episode信息
        avg_loss = np.mean(episode_loss) if episode_loss else 0
        logger.log_episode(episode + 1, episode_reward, episode_length, 
                          avg_loss, agent.epsilon)
        
        agent.episode_rewards.append(episode_reward)
        
        # 定期保存模型
        if (episode + 1) % config['save_freq'] == 0:
            save_path = os.path.join(task_model_dir, 
                                    f"DQN_{normalized_env_name}_ep{episode+1}.pth")
            current_avg = np.mean(agent.episode_rewards[-100:]) if len(agent.episode_rewards) >= 100 else np.mean(agent.episode_rewards)
            agent.save(save_path, episode=episode+1, best_reward=best_reward, task_id=config.get('task_id'))
            logger.log(f"💾 保存检查点: Episode {episode+1}, 平均奖励={current_avg:.2f}")
            logger.save_checkpoint_info(episode + 1, save_path, current_avg)
    
    # 保存最终模型
    final_path = os.path.join(task_model_dir, f"DQN_{normalized_env_name}_final.pth")
    agent.save(final_path, episode=config['num_episodes'], best_reward=best_reward, task_id=config.get('task_id'))
    logger.log("="*60)
    
    # 判断是否早停
    if early_stop_patience is not None and should_stop:
        logger.log("✅ 训练完成（早停），已保存所有模型")
    else:
        logger.log("✅ 训练完成（达到最大episodes），已保存所有模型")
    
    logger.log(f"  总Episodes: {episode + 1}")
    logger.log(f"  总Steps: {total_steps}")
    logger.log(f"  最佳评估奖励: {best_reward:.2f} (Step {last_best_step})")
    logger.log(f"  最终模型: {final_path}")
    logger.log(f"  最佳模型: {os.path.join(task_model_dir, f'DQN_{normalized_env_name}_best.pth')}")
    
    # 保存训练曲线到任务文件夹
    plot_path = os.path.join(logger.task_dir, f"DQN_{normalized_env_name}_training.png")
    plot_training_curve(agent.episode_rewards, agent.losses, plot_path,
                       title=f"DQN Training - {env_name}")
    logger.log(f"  训练曲线: {plot_path}")
    logger.log("="*60)
    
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
    return total_rewards  # 返回所有奖励，以便计算标准差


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
        'log_dir': 'outputs/results/logs',
        'model_dir': 'outputs/models',
        'result_dir': 'outputs/results'
    }
    
    train_dqn(args.env_name, config)


if __name__ == '__main__':
    main()

