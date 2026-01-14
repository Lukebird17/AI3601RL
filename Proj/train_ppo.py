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


def normalize_env_name(env_name):
    """标准化环境名称，移除ALE/前缀"""
    if env_name.startswith('ALE/'):
        return env_name[4:]
    return env_name


def train_ppo(env_name, config, resume_from=None):
    """
    训练PPO智能体
    
    Args:
        env_name: 环境名称（可能包含ALE/前缀）
        config: 配置字典
        resume_from: 续训的模型路径（None表示从头开始）
    """
    # 标准化环境名称（移除ALE/前缀用于保存路径）
    normalized_env_name = normalize_env_name(env_name)
    
    # 创建环境（使用原始名称）
    env = make_mujoco_env(env_name, 
                         normalize_obs=config.get('normalize_obs', True),
                         normalize_reward=config.get('normalize_reward', True))
    
    # 获取环境信息
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    # 创建智能体
    agent = PPOAgent(state_dim, action_dim, config)
    
    # 断点续训
    start_episode = 0
    total_steps = 0
    best_reward = -float('inf')
    task_id = config.get('task_id', None)  # 获取task_id用于续训
    
    if resume_from and os.path.exists(resume_from):
        print(f"\n🔄 从检查点恢复训练: {resume_from}")
        checkpoint_info = agent.load(resume_from, load_optimizer=True)
        start_episode = checkpoint_info['episode']
        total_steps = checkpoint_info['total_steps']
        best_reward = checkpoint_info['best_reward']
        task_id = checkpoint_info.get('task_id', task_id)  # 从checkpoint恢复task_id
        print(f"✓ 将从 Episode {start_episode + 1} 继续训练")
        print(f"  检查点episode: {start_episode}, 训练循环将从episode {start_episode}开始")
        print(f"  记录到CSV的episode将从 {start_episode + 1} 开始\n")
    
    # 更新config中的task_id（用于后续保存）
    if task_id:
        config['task_id'] = task_id
    
    # 创建日志记录器（使用标准化名称）
    logger = Logger(config['log_dir'], f"PPO_{normalized_env_name}", task_id=task_id)
    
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
        logger.log(f"状态维度: {state_dim}")
        logger.log(f"动作维度: {action_dim}")
        logger.log(f"使用设备: {agent.device}")
        logger.log(f"配置: {config}")
        logger.log("="*60)
        logger.log("📁 模型保存设置:")
        logger.log(f"  任务ID: {task_id}")
        logger.log(f"  保存目录: {task_model_dir}")
        logger.log(f"  最佳模型: 每{config['eval_freq']}个episodes评估并保存最佳")
        logger.log(f"  检查点: 每{config['save_freq']}个episodes保存")
        logger.log(f"  最终模型: 训练结束时保存")
        logger.log("="*60)
    else:
        logger.log(f"\n🔄 续训开始 - Episode {start_episode + 1}")
        logger.log(f"  已完成steps: {total_steps}")
        logger.log(f"  历史最佳奖励: {best_reward:.2f}")
        logger.log("="*60)
    
    # 早停机制
    early_stop_patience = config.get('early_stop_patience', None)  # 连续多少次评估没有提升
    early_stop_min_delta = config.get('early_stop_min_delta', 0.0)  # 最小提升阈值
    no_improvement_count = 0
    last_best_episode = start_episode  # 从当前episode开始计数
    
    if early_stop_patience is not None:
        logger.log(f"⏸️  早停机制已启用: patience={early_stop_patience}, min_delta={early_stop_min_delta}")
    
    for episode in range(start_episode, config['num_episodes']):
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
            eval_rewards = evaluate(env_name, agent, config['eval_episodes'])
            eval_mean = np.mean(eval_rewards)
            eval_std = np.std(eval_rewards)
            logger.log_eval(episode + 1, eval_mean, eval_std)
            
            # 保存最佳模型
            improvement = eval_mean - best_reward
            if improvement > early_stop_min_delta:
                # 有提升
                best_reward = eval_mean
                no_improvement_count = 0
                last_best_episode = episode + 1
                save_path = os.path.join(task_model_dir, 
                                        f"PPO_{normalized_env_name}_best.pth")
                agent.save(save_path, episode=episode+1, total_steps=total_steps, best_reward=best_reward, task_id=config.get('task_id'))
                logger.log(f"🌟 保存最佳模型，评估奖励: {best_reward:.2f} ± {eval_std:.2f} (提升: +{improvement:.2f})")
                logger.save_checkpoint_info(episode + 1, save_path, best_reward)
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
                        logger.log(f"   最佳评估奖励: {best_reward:.2f} (Episode {last_best_episode})")
                        logger.log(f"   当前评估奖励: {eval_mean:.2f} (Episode {episode + 1})")
                        logger.log(f"   总训练Episodes: {episode + 1}")
                        logger.log("="*60)
                        break
        
        # 定期保存模型
        if (episode + 1) % config['save_freq'] == 0:
            save_path = os.path.join(task_model_dir, 
                                    f"PPO_{normalized_env_name}_ep{episode+1}.pth")
            current_avg = np.mean(agent.episode_rewards[-100:]) if len(agent.episode_rewards) >= 100 else np.mean(agent.episode_rewards)
            agent.save(save_path, episode=episode+1, total_steps=total_steps, best_reward=best_reward, task_id=config.get('task_id'))
            logger.log(f"💾 保存检查点: Episode {episode+1}, 平均奖励={current_avg:.2f}")
            logger.save_checkpoint_info(episode + 1, save_path, current_avg)
    
    # 保存最终模型
    final_path = os.path.join(task_model_dir, f"PPO_{normalized_env_name}_final.pth")
    agent.save(final_path, episode=config['num_episodes'], total_steps=total_steps, best_reward=best_reward, task_id=config.get('task_id'))
    logger.log("="*60)
    
    # 判断是否早停
    if early_stop_patience is not None and no_improvement_count >= early_stop_patience:
        logger.log("✅ 训练完成（早停），已保存所有模型")
    else:
        logger.log("✅ 训练完成（达到最大episodes），已保存所有模型")
    
    logger.log(f"  总Episodes: {episode + 1}")
    logger.log(f"  最佳评估奖励: {best_reward:.2f} (Episode {last_best_episode})")
    logger.log(f"  最终模型: {final_path}")
    logger.log(f"  最佳模型: {os.path.join(task_model_dir, f'PPO_{normalized_env_name}_best.pth')}")
    
    # 保存训练曲线到任务文件夹
    plot_path = os.path.join(logger.task_dir, f"PPO_{normalized_env_name}_training.png")
    plot_training_curve(agent.episode_rewards, agent.actor_losses, plot_path,
                       title=f"PPO Training - {env_name}")
    logger.log(f"  训练曲线: {plot_path}")
    logger.log("="*60)
    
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
    return total_rewards  # 返回所有奖励，以便计算标准差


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
        'log_dir': 'outputs/results/logs',
        'model_dir': 'outputs/models',
        'result_dir': 'outputs/results'
    }
    
    train_ppo(args.env_name, config)


if __name__ == '__main__':
    main()

