#!/usr/bin/env python3
"""
自动评估所有环境的best model
生成完整的评估报告
"""
import os
import sys
import subprocess
import glob
import json
from pathlib import Path
from datetime import datetime

# 环境列表
ATARI_ENVS_V4 = [
    'BreakoutNoFrameskip-v4',
    'PongNoFrameskip-v4',
    'BoxingNoFrameskip-v4',
    'VideoPinballNoFrameskip-v4'
]

ATARI_ENVS_V5 = [
    'Breakout-v5',
    'Pong-v5',
    'Boxing-v5',
    'VideoPinball-v5'
]

MUJOCO_ENVS = [
    'Hopper-v4',
    'HalfCheetah-v4',
    'Ant-v4',
    'Humanoid-v4'
]


def normalize_env_name(env_name):
    """移除ALE/前缀"""
    if env_name.startswith('ALE/'):
        return env_name[4:]
    return env_name


def fix_env_name(env_name):
    """
    修复环境名称：v5版本必须有ALE/前缀
    例如: Breakout-v5 -> ALE/Breakout-v5
    """
    if env_name.endswith('-v5') and not env_name.startswith('ALE/'):
        return f'ALE/{env_name}'
    return env_name


def find_best_model(env_name, algo_name):
    """查找环境的best model"""
    normalized_name = normalize_env_name(env_name)
    
    # 尝试多个可能的路径格式
    possible_paths = [
        # 新格式：带算法前缀
        f"outputs/models/{algo_name}_{normalized_name}/{algo_name}_{normalized_name}_best.pth",
        # 旧格式：不带算法前缀（兼容）
        f"outputs/models/{normalized_name}/{normalized_name}_best.pth",
        # 其他可能的路径
        f"models/{algo_name}_{normalized_name}_best.pth",
        f"models/{normalized_name}_best.pth",
        f"Proj/models/{algo_name}_{normalized_name}_best.pth",
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            return path
    
    # 尝试查找带时间戳的目录（如 DQN_Pong-v5_20251228_172326）
    models_dir = "outputs/models"
    if os.path.exists(models_dir):
        # 查找匹配的目录
        pattern = f"{algo_name}_{normalized_name}*"
        import glob
        matching_dirs = glob.glob(os.path.join(models_dir, pattern))
        
        for dir_path in matching_dirs:
            # 在目录中查找best model
            best_model_path = os.path.join(dir_path, f"{algo_name}_{normalized_name}_best.pth")
            if os.path.exists(best_model_path):
                return best_model_path
    
    return None


def evaluate_model(env_name, model_path, num_episodes=10, save_video=False):
    """评估单个模型"""
    # 修复环境名称（v5需要ALE/前缀）
    env_name_fixed = fix_env_name(env_name)
    normalized_name = normalize_env_name(env_name_fixed)
    
    print(f"\n{'='*60}")
    print(f"评估环境: {env_name_fixed}")
    print(f"模型路径: {model_path}")
    print(f"评估次数: {num_episodes} episodes")
    print(f"{'='*60}\n")
    
    cmd = [
        sys.executable, 'run.py',
        '--env_name', env_name_fixed,
        '--mode', 'eval',
        '--model_path', model_path,
        '--num_eval_episodes', str(num_episodes)
    ]
    
    if save_video:
        cmd.append('--save_video')
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        output = result.stdout
        
        # 解析输出获取每个episode的奖励
        episode_rewards = []
        for line in output.split('\n'):
            # 解析类似 "Episode 1: Reward = 18.50" 的行
            if 'Episode' in line and 'Reward' in line:
                try:
                    reward_str = line.split('=')[1].strip()
                    reward = float(reward_str)
                    episode_rewards.append(reward)
                except (IndexError, ValueError):
                    pass
        
        # 解析总体统计信息
        mean_reward = None
        std_reward = None
        min_reward = None
        max_reward = None
        
        for line in output.split('\n'):
            if '平均奖励:' in line:
                try:
                    parts = line.split(':')[1].strip().split('±')
                    mean_reward = float(parts[0].strip())
                    std_reward = float(parts[1].strip()) if len(parts) > 1 else 0.0
                except (IndexError, ValueError):
                    pass
            elif '最大奖励:' in line:
                try:
                    max_reward = float(line.split(':')[1].strip())
                except (IndexError, ValueError):
                    pass
            elif '最小奖励:' in line:
                try:
                    min_reward = float(line.split(':')[1].strip())
                except (IndexError, ValueError):
                    pass
        
        # 如果没有解析到统计信息，从episode_rewards计算
        if episode_rewards and mean_reward is None:
            import numpy as np
            mean_reward = float(np.mean(episode_rewards))
            std_reward = float(np.std(episode_rewards))
            min_reward = float(np.min(episode_rewards))
            max_reward = float(np.max(episode_rewards))
        
        return {
            'success': True,
            'episode_rewards': episode_rewards,  # 每个episode的奖励
            'mean_reward': mean_reward,
            'std_reward': std_reward,
            'min_reward': min_reward,
            'max_reward': max_reward,
            'num_episodes': len(episode_rewards) if episode_rewards else num_episodes,
            'output': output
        }
    
    except subprocess.CalledProcessError as e:
        print(f"❌ 评估失败: {e}")
        return {
            'success': False,
            'episode_rewards': [],
            'error': str(e),
            'output': e.stderr if hasattr(e, 'stderr') else ''
        }


def main():
    import argparse
    parser = argparse.ArgumentParser(description='自动评估所有环境的best model')
    parser.add_argument('--num_episodes', type=int, default=10,
                       help='每个环境评估的episode数量')
    parser.add_argument('--save_video', action='store_true',
                       help='是否保存评估视频')
    parser.add_argument('--atari_only', action='store_true',
                       help='仅评估Atari环境')
    parser.add_argument('--mujoco_only', action='store_true',
                       help='仅评估MuJoCo环境')
    parser.add_argument('--v4_only', action='store_true',
                       help='仅评估v4环境')
    parser.add_argument('--v5_only', action='store_true',
                       help='仅评估v5环境')
    
    args = parser.parse_args()
    
    # 确定要评估的环境列表
    envs_to_eval = []
    
    if args.mujoco_only:
        envs_to_eval.extend([(env, 'PPO') for env in MUJOCO_ENVS])
    elif args.atari_only:
        if args.v5_only:
            envs_to_eval.extend([(env, 'DQN') for env in ATARI_ENVS_V5])
        elif args.v4_only:
            envs_to_eval.extend([(env, 'DQN') for env in ATARI_ENVS_V4])
        else:
            envs_to_eval.extend([(env, 'DQN') for env in ATARI_ENVS_V4 + ATARI_ENVS_V5])
    else:
        # 默认评估所有环境
        if not args.v5_only:
            envs_to_eval.extend([(env, 'DQN') for env in ATARI_ENVS_V4])
        if not args.v4_only:
            envs_to_eval.extend([(env, 'DQN') for env in ATARI_ENVS_V5])
        envs_to_eval.extend([(env, 'PPO') for env in MUJOCO_ENVS])
    
    print("\n" + "="*60)
    print("🎯 自动评估所有环境")
    print("="*60)
    print(f"评估环境数量: {len(envs_to_eval)}")
    print(f"每个环境评估: {args.num_episodes} episodes")
    print(f"保存视频: {'是' if args.save_video else '否'}")
    print("="*60 + "\n")
    
    # 评估结果
    results = []
    success_count = 0
    fail_count = 0
    
    for env_name, algo_name in envs_to_eval:
        normalized_name = normalize_env_name(env_name)
        
        # 查找best model
        model_path = find_best_model(env_name, algo_name)
        
        if model_path is None:
            print(f"⚠️  跳过 {env_name}: 未找到best model")
            results.append({
                'env_name': env_name,
                'normalized_name': normalized_name,
                'algo': algo_name,
                'status': 'model_not_found',
                'model_path': None
            })
            fail_count += 1
            continue
        
        # 评估模型
        eval_result = evaluate_model(env_name, model_path, args.num_episodes, args.save_video)
        
        result_entry = {
            'env_name': env_name,
            'normalized_name': normalized_name,
            'algo': algo_name,
            'model_path': model_path,
            'status': 'success' if eval_result['success'] else 'failed',
            'num_episodes': args.num_episodes,
            'episode_rewards': eval_result.get('episode_rewards', []),  # 每次的详细奖励
            'mean_reward': eval_result.get('mean_reward'),
            'std_reward': eval_result.get('std_reward'),
            'min_reward': eval_result.get('min_reward'),
            'max_reward': eval_result.get('max_reward'),
        }
        
        results.append(result_entry)
        
        if eval_result['success']:
            success_count += 1
            if eval_result['mean_reward'] is not None:
                print(f"✅ {env_name}: {eval_result['mean_reward']:.2f} ± {eval_result['std_reward']:.2f}")
                print(f"   范围: [{eval_result['min_reward']:.2f}, {eval_result['max_reward']:.2f}]")
                if eval_result['episode_rewards']:
                    print(f"   每次结果: {[f'{r:.1f}' for r in eval_result['episode_rewards'][:5]]}{'...' if len(eval_result['episode_rewards']) > 5 else ''}")
        else:
            fail_count += 1
            print(f"❌ {env_name}: 评估失败")
    
    # 保存结果到JSON
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = "outputs/evaluation_reports"
    os.makedirs(output_dir, exist_ok=True)
    
    report_file = os.path.join(output_dir, f"evaluation_report_{timestamp}.json")
    
    report = {
        'timestamp': timestamp,
        'datetime': datetime.now().isoformat(),
        'total_envs': len(envs_to_eval),
        'success_count': success_count,
        'fail_count': fail_count,
        'num_episodes_per_env': args.num_episodes,
        'results': results
    }
    
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    # 打印总结
    print("\n" + "="*60)
    print("📊 评估总结")
    print("="*60)
    print(f"总环境数: {len(envs_to_eval)}")
    print(f"成功评估: {success_count}")
    print(f"失败/跳过: {fail_count}")
    print(f"\n报告已保存到: {report_file}")
    print("="*60)
    
    # 打印详细结果表格
    print("\n" + "="*60)
    print("详细结果")
    print("="*60)
    print(f"{'环境':<30} {'算法':<8} {'平均奖励':<15} {'标准差':<10} {'状态'}")
    print("-"*60)
    
    for result in results:
        env_display = result['env_name'][:28]
        status_symbol = "✅" if result['status'] == 'success' else "❌" if result['status'] == 'failed' else "⚠️"
        
        if result['mean_reward'] is not None:
            reward_str = f"{result['mean_reward']:.2f}"
            std_str = f"{result['std_reward']:.2f}"
        else:
            reward_str = "N/A"
            std_str = "N/A"
        
        print(f"{env_display:<30} {result['algo']:<8} {reward_str:<15} {std_str:<10} {status_symbol}")
    
    print("="*60)
    
    # 生成详细的CSV报告（包含每次评估的结果）
    csv_report_file = os.path.join(output_dir, f"detailed_results_{timestamp}.csv")
    
    import csv
    with open(csv_report_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # 写表头
        max_episodes = max([len(r.get('episode_rewards', [])) for r in results] + [0])
        header = ['Environment', 'Algorithm', 'Mean_Reward', 'Std_Reward', 'Min_Reward', 'Max_Reward', 'Num_Episodes']
        header += [f'Episode_{i+1}' for i in range(max_episodes)]
        writer.writerow(header)
        
        # 写数据
        for result in results:
            if result['status'] == 'success' and result.get('episode_rewards'):
                row = [
                    result['env_name'],
                    result['algo'],
                    f"{result['mean_reward']:.4f}" if result['mean_reward'] is not None else 'N/A',
                    f"{result['std_reward']:.4f}" if result['std_reward'] is not None else 'N/A',
                    f"{result['min_reward']:.4f}" if result['min_reward'] is not None else 'N/A',
                    f"{result['max_reward']:.4f}" if result['max_reward'] is not None else 'N/A',
                    len(result['episode_rewards'])
                ]
                # 添加每次的详细奖励
                row += [f"{r:.4f}" for r in result['episode_rewards']]
                # 补齐空列
                row += [''] * (max_episodes - len(result['episode_rewards']))
                writer.writerow(row)
    
    print(f"\n📊 详细CSV报告已保存到: {csv_report_file}")
    
    # 按算法分组显示
    print("\n" + "="*60)
    print("按算法分组")
    print("="*60)
    
    dqn_results = [r for r in results if r['algo'] == 'DQN' and r['mean_reward'] is not None]
    ppo_results = [r for r in results if r['algo'] == 'PPO' and r['mean_reward'] is not None]
    
    if dqn_results:
        print("\nDQN (Atari):")
        avg_dqn = sum(r['mean_reward'] for r in dqn_results) / len(dqn_results)
        print(f"  平均奖励: {avg_dqn:.2f}")
        print(f"  成功环境: {len(dqn_results)}")
    
    if ppo_results:
        print("\nPPO (MuJoCo):")
        avg_ppo = sum(r['mean_reward'] for r in ppo_results) / len(ppo_results)
        print(f"  平均奖励: {avg_ppo:.2f}")
        print(f"  成功环境: {len(ppo_results)}")
    
    print("\n" + "="*60)
    print("✨ 评估完成！")
    print("="*60)
    print(f"\n生成的报告文件:")
    print(f"  1. JSON报告: {report_file}")
    print(f"  2. CSV详细报告: {csv_report_file}")
    print(f"\nCSV报告包含每个环境{args.num_episodes}次评估的详细结果！")
    print("="*60)


if __name__ == '__main__':
    main()

