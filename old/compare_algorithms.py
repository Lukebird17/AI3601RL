"""
算法对比脚本
在多个环境上运行并比较DQN和PPO的性能
"""
import argparse
import os
import json
import numpy as np
from train_dqn import train_dqn
from train_ppo import train_ppo
from utils import plot_comparison


def run_experiments(exp_config):
    """运行实验并收集结果"""
    results = {}
    
    # DQN实验（Atari）
    if exp_config['run_dqn']:
        print("\n" + "="*60)
        print("运行DQN实验")
        print("="*60)
        
        for env_name in exp_config['atari_envs']:
            print(f"\n训练DQN在 {env_name}...")
            
            dqn_config = {
                'num_episodes': exp_config['dqn_episodes'],
                'learning_rate': 1e-4,
                'batch_size': 32,
                'gamma': 0.99,
                'buffer_size': 100000,
                'epsilon_start': 1.0,
                'epsilon_min': 0.01,
                'epsilon_decay': 0.9999,
                'target_update_freq': 1000,
                'learning_starts': 10000,
                'eval_freq': 50000,
                'eval_episodes': 5,
                'save_freq': 1000,
                'log_dir': f'Proj/results/comparison/logs',
                'model_dir': f'Proj/results/comparison/models',
                'result_dir': f'Proj/results/comparison'
            }
            
            try:
                agent, metrics = train_dqn(env_name, dqn_config)
                results[f'DQN_{env_name}'] = {
                    'rewards': metrics['episode_rewards'],
                    'losses': metrics['losses'],
                    'training_time': metrics['training_time']
                }
                print(f"✓ DQN在{env_name}训练完成")
            except Exception as e:
                print(f"✗ DQN在{env_name}训练失败: {e}")
    
    # PPO实验（MuJoCo）
    if exp_config['run_ppo']:
        print("\n" + "="*60)
        print("运行PPO实验")
        print("="*60)
        
        for env_name in exp_config['mujoco_envs']:
            print(f"\n训练PPO在 {env_name}...")
            
            ppo_config = {
                'num_episodes': exp_config['ppo_episodes'],
                'learning_rate': 3e-4,
                'batch_size': 64,
                'gamma': 0.99,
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
                'log_dir': f'Proj/results/comparison/logs',
                'model_dir': f'Proj/results/comparison/models',
                'result_dir': f'Proj/results/comparison'
            }
            
            try:
                agent, metrics = train_ppo(env_name, ppo_config)
                results[f'PPO_{env_name}'] = {
                    'rewards': metrics['episode_rewards'],
                    'losses': metrics['losses'],
                    'training_time': metrics['training_time']
                }
                print(f"✓ PPO在{env_name}训练完成")
            except Exception as e:
                print(f"✗ PPO在{env_name}训练失败: {e}")
    
    return results


def save_results(results, save_dir):
    """保存实验结果"""
    os.makedirs(save_dir, exist_ok=True)
    
    # 保存原始数据
    results_file = os.path.join(save_dir, 'results.json')
    
    # 转换numpy数组为列表以便JSON序列化
    results_json = {}
    for key, value in results.items():
        results_json[key] = {
            'rewards': [float(r) for r in value['rewards']],
            'training_time': float(value['training_time'])
        }
    
    with open(results_file, 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print(f"\n实验结果已保存到: {results_file}")
    
    # 生成统计报告
    report_file = os.path.join(save_dir, 'report.txt')
    with open(report_file, 'w') as f:
        f.write("="*60 + "\n")
        f.write("实验结果统计报告\n")
        f.write("="*60 + "\n\n")
        
        for name, data in results.items():
            f.write(f"\n{name}:\n")
            f.write("-"*40 + "\n")
            rewards = data['rewards']
            f.write(f"  总Episodes: {len(rewards)}\n")
            f.write(f"  平均奖励: {np.mean(rewards):.2f}\n")
            f.write(f"  标准差: {np.std(rewards):.2f}\n")
            f.write(f"  最大奖励: {np.max(rewards):.2f}\n")
            f.write(f"  最小奖励: {np.min(rewards):.2f}\n")
            f.write(f"  最后100 episodes平均: {np.mean(rewards[-100:]):.2f}\n")
            f.write(f"  训练时间: {data['training_time']:.2f} 秒\n")
        
        f.write("\n" + "="*60 + "\n")
    
    print(f"统计报告已保存到: {report_file}")


def generate_plots(results, save_dir):
    """生成对比图表"""
    if len(results) > 1:
        # 生成综合对比图
        plot_path = os.path.join(save_dir, 'algorithm_comparison.png')
        plot_comparison(results, plot_path, title="算法性能对比")
    
    # 为每个算法生成单独的图表
    from utils import plot_training_curve
    
    for name, data in results.items():
        plot_path = os.path.join(save_dir, f'{name}_training.png')
        plot_training_curve(data['rewards'], data['losses'], plot_path, title=name)


def main():
    parser = argparse.ArgumentParser(description='算法对比实验')
    parser.add_argument('--run_dqn', action='store_true', default=True,
                       help='运行DQN实验')
    parser.add_argument('--run_ppo', action='store_true', default=True,
                       help='运行PPO实验')
    parser.add_argument('--dqn_episodes', type=int, default=5000,
                       help='DQN训练episodes')
    parser.add_argument('--ppo_episodes', type=int, default=1000,
                       help='PPO训练episodes')
    parser.add_argument('--atari_envs', nargs='+', 
                       default=['BreakoutNoFrameskip-v4'],
                       help='要测试的Atari环境列表')
    parser.add_argument('--mujoco_envs', nargs='+',
                       default=['Hopper-v4'],
                       help='要测试的MuJoCo环境列表')
    parser.add_argument('--output_dir', type=str, 
                       default='Proj/results/comparison',
                       help='结果保存目录')
    
    args = parser.parse_args()
    
    exp_config = {
        'run_dqn': args.run_dqn,
        'run_ppo': args.run_ppo,
        'dqn_episodes': args.dqn_episodes,
        'ppo_episodes': args.ppo_episodes,
        'atari_envs': args.atari_envs,
        'mujoco_envs': args.mujoco_envs
    }
    
    print("="*60)
    print("算法对比实验")
    print("="*60)
    print(f"DQN: {'启用' if exp_config['run_dqn'] else '禁用'}")
    print(f"  环境: {exp_config['atari_envs']}")
    print(f"  Episodes: {exp_config['dqn_episodes']}")
    print(f"\nPPO: {'启用' if exp_config['run_ppo'] else '禁用'}")
    print(f"  环境: {exp_config['mujoco_envs']}")
    print(f"  Episodes: {exp_config['ppo_episodes']}")
    print("="*60)
    
    # 运行实验
    results = run_experiments(exp_config)
    
    if len(results) == 0:
        print("\n没有成功完成的实验")
        return
    
    # 保存结果
    save_results(results, args.output_dir)
    
    # 生成图表
    generate_plots(results, args.output_dir)
    
    print("\n" + "="*60)
    print("所有实验完成！")
    print(f"结果保存在: {args.output_dir}")
    print("="*60)


if __name__ == '__main__':
    main()

