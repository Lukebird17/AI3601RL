"""
超参数调优结果分析和可视化脚本
从训练日志中提取数据并生成对比图表
"""
import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import json

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

def parse_log_file(log_path):
    """解析训练日志文件，提取episode和reward数据"""
    episodes = []
    rewards = []
    avg_rewards = []
    
    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            # 匹配 Episode X: Reward=Y.YY
            match = re.search(r'Episode (\d+): Reward=([-\d.]+)', line)
            if match:
                ep = int(match.group(1))
                reward = float(match.group(2))
                episodes.append(ep)
                rewards.append(reward)
                
                # 提取Avg10或AvgX
                avg_match = re.search(r'Avg\d+=([-\d.]+)', line)
                if avg_match:
                    avg_rewards.append(float(avg_match.group(1)))
                else:
                    avg_rewards.append(None)
    
    return episodes, rewards, avg_rewards

def smooth_curve(data, window=10):
    """平滑曲线"""
    if len(data) < window:
        return data
    smoothed = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        smoothed.append(np.mean(data[start:i+1]))
    return smoothed

def plot_dqn_learning_rate():
    """绘制DQN学习率对比图"""
    base_dir = Path('outputs/hyperparameter_tuning/dqn/pong/learning_rate')
    
    configs = [
        ('lr_1e-3.log', 'LR=1e-3 (high)', 'red'),
        ('lr_1e-4.log', 'LR=1e-4 (baseline)', 'blue'),
        ('lr_1e-5.log', 'LR=1e-5 (low)', 'green')
    ]
    
    plt.figure(figsize=(12, 6))
    
    for log_file, label, color in configs:
        log_path = base_dir / log_file
        if not log_path.exists():
            print(f"⚠️  文件不存在: {log_path}")
            continue
        
        episodes, rewards, _ = parse_log_file(log_path)
        if len(episodes) > 0:
            smoothed = smooth_curve(rewards, window=20)
            plt.plot(episodes, smoothed, label=label, color=color, linewidth=2, alpha=0.8)
            plt.plot(episodes, rewards, color=color, alpha=0.15, linewidth=0.5)
    
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Reward', fontsize=12)
    plt.title('DQN Learning Rate Comparison (Pong)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    output_path = Path('outputs/figures/tuning_dqn_learning_rate.png')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ 已保存: {output_path}")
    plt.close()

def plot_dqn_batch_size():
    """绘制DQN批次大小对比图"""
    base_dir = Path('outputs/hyperparameter_tuning/dqn/pong/batch_size')
    
    configs = [
        ('bs_16.log', 'BS=16 (small)', 'orange'),
        ('bs_32.log', 'BS=32 (baseline)', 'blue'),
        ('bs_64.log', 'BS=64 (large)', 'purple')
    ]
    
    plt.figure(figsize=(12, 6))
    
    for log_file, label, color in configs:
        log_path = base_dir / log_file
        if not log_path.exists():
            print(f"⚠️  文件不存在: {log_path}")
            continue
        
        episodes, rewards, _ = parse_log_file(log_path)
        if len(episodes) > 0:
            smoothed = smooth_curve(rewards, window=20)
            plt.plot(episodes, smoothed, label=label, color=color, linewidth=2, alpha=0.8)
            plt.plot(episodes, rewards, color=color, alpha=0.15, linewidth=0.5)
    
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Reward', fontsize=12)
    plt.title('DQN Batch Size Comparison (Pong)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    output_path = Path('outputs/figures/tuning_dqn_batch_size.png')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ 已保存: {output_path}")
    plt.close()

def plot_ppo_learning_rate():
    """绘制PPO学习率对比图"""
    base_dir = Path('outputs/hyperparameter_tuning/ppo/hopper/learning_rate')
    
    configs = [
        ('lr_1e-3.log', 'LR=1e-3 (high)', 'red'),
        ('lr_3e-4.log', 'LR=3e-4 (baseline)', 'blue'),
        ('lr_1e-4.log', 'LR=1e-4 (low)', 'green')
    ]
    
    plt.figure(figsize=(12, 6))
    
    for log_file, label, color in configs:
        log_path = base_dir / log_file
        if not log_path.exists():
            print(f"⚠️  文件不存在: {log_path}")
            continue
        
        episodes, rewards, _ = parse_log_file(log_path)
        if len(episodes) > 0:
            smoothed = smooth_curve(rewards, window=50)
            plt.plot(episodes, smoothed, label=label, color=color, linewidth=2, alpha=0.8)
            plt.plot(episodes, rewards, color=color, alpha=0.1, linewidth=0.5)
    
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Reward', fontsize=12)
    plt.title('PPO Learning Rate Comparison (Hopper-v4)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    output_path = Path('outputs/figures/tuning_ppo_learning_rate.png')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ 已保存: {output_path}")
    plt.close()

def plot_ppo_batch_size():
    """绘制PPO批次大小对比图"""
    base_dir = Path('outputs/hyperparameter_tuning/ppo/hopper/batch_size')
    
    configs = [
        ('bs_32.log', 'BS=32 (small)', 'orange'),
        ('bs_64.log', 'BS=64 (baseline)', 'blue'),
        ('bs_128.log', 'BS=128 (large)', 'purple')
    ]
    
    plt.figure(figsize=(12, 6))
    
    for log_file, label, color in configs:
        log_path = base_dir / log_file
        if not log_path.exists():
            print(f"⚠️  文件不存在: {log_path}")
            continue
        
        episodes, rewards, _ = parse_log_file(log_path)
        if len(episodes) > 0:
            smoothed = smooth_curve(rewards, window=50)
            plt.plot(episodes, smoothed, label=label, color=color, linewidth=2, alpha=0.8)
            plt.plot(episodes, rewards, color=color, alpha=0.1, linewidth=0.5)
    
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Reward', fontsize=12)
    plt.title('PPO Batch Size Comparison (Hopper-v4)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    output_path = Path('outputs/figures/tuning_ppo_batch_size.png')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ 已保存: {output_path}")
    plt.close()

def generate_summary_statistics():
    """生成汇总统计数据"""
    results = {}
    
    # DQN Learning Rate
    dqn_lr_dir = Path('outputs/hyperparameter_tuning/dqn/pong/learning_rate')
    dqn_lr_configs = {
        '1e-3': 'lr_1e-3.log',
        '1e-4': 'lr_1e-4.log',
        '1e-5': 'lr_1e-5.log'
    }
    
    results['dqn_learning_rate'] = {}
    for lr, log_file in dqn_lr_configs.items():
        log_path = dqn_lr_dir / log_file
        if log_path.exists():
            _, rewards, _ = parse_log_file(log_path)
            if len(rewards) > 100:
                # 取最后100个episodes的平均
                final_avg = np.mean(rewards[-100:])
                max_reward = np.max(rewards)
                results['dqn_learning_rate'][lr] = {
                    'final_avg': float(final_avg),
                    'max': float(max_reward),
                    'total_episodes': len(rewards)
                }
    
    # DQN Batch Size
    dqn_bs_dir = Path('outputs/hyperparameter_tuning/dqn/pong/batch_size')
    dqn_bs_configs = {
        '16': 'bs_16.log',
        '32': 'bs_32.log',
        '64': 'bs_64.log'
    }
    
    results['dqn_batch_size'] = {}
    for bs, log_file in dqn_bs_configs.items():
        log_path = dqn_bs_dir / log_file
        if log_path.exists():
            _, rewards, _ = parse_log_file(log_path)
            if len(rewards) > 100:
                final_avg = np.mean(rewards[-100:])
                max_reward = np.max(rewards)
                results['dqn_batch_size'][bs] = {
                    'final_avg': float(final_avg),
                    'max': float(max_reward),
                    'total_episodes': len(rewards)
                }
    
    # PPO Learning Rate
    ppo_lr_dir = Path('outputs/hyperparameter_tuning/ppo/hopper/learning_rate')
    ppo_lr_configs = {
        '1e-3': 'lr_1e-3.log',
        '3e-4': 'lr_3e-4.log',
        '1e-4': 'lr_1e-4.log'
    }
    
    results['ppo_learning_rate'] = {}
    for lr, log_file in ppo_lr_configs.items():
        log_path = ppo_lr_dir / log_file
        if log_path.exists():
            _, rewards, _ = parse_log_file(log_path)
            if len(rewards) > 100:
                final_avg = np.mean(rewards[-100:])
                max_reward = np.max(rewards)
                results['ppo_learning_rate'][lr] = {
                    'final_avg': float(final_avg),
                    'max': float(max_reward),
                    'total_episodes': len(rewards)
                }
    
    # PPO Batch Size
    ppo_bs_dir = Path('outputs/hyperparameter_tuning/ppo/hopper/batch_size')
    ppo_bs_configs = {
        '32': 'bs_32.log',
        '64': 'bs_64.log',
        '128': 'bs_128.log'
    }
    
    results['ppo_batch_size'] = {}
    for bs, log_file in ppo_bs_configs.items():
        log_path = ppo_bs_dir / log_file
        if log_path.exists():
            _, rewards, _ = parse_log_file(log_path)
            if len(rewards) > 100:
                final_avg = np.mean(rewards[-100:])
                max_reward = np.max(rewards)
                results['ppo_batch_size'][bs] = {
                    'final_avg': float(final_avg),
                    'max': float(max_reward),
                    'total_episodes': len(rewards)
                }
    
    # 保存结果
    output_path = Path('outputs/figures/tuning_summary_statistics.json')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"✅ 统计数据已保存: {output_path}")
    return results

def print_summary(results):
    """打印汇总统计"""
    print("\n" + "="*60)
    print("📊 超参数调优结果汇总")
    print("="*60)
    
    print("\n🎮 DQN on Pong - Learning Rate:")
    if 'dqn_learning_rate' in results:
        for lr, stats in sorted(results['dqn_learning_rate'].items()):
            print(f"  LR={lr}: 最终平均={stats['final_avg']:.2f}, 最大={stats['max']:.2f}")
    
    print("\n🎮 DQN on Pong - Batch Size:")
    if 'dqn_batch_size' in results:
        for bs, stats in sorted(results['dqn_batch_size'].items(), key=lambda x: int(x[0])):
            print(f"  BS={bs}: 最终平均={stats['final_avg']:.2f}, 最大={stats['max']:.2f}")
    
    print("\n🤖 PPO on Hopper - Learning Rate:")
    if 'ppo_learning_rate' in results:
        for lr, stats in sorted(results['ppo_learning_rate'].items()):
            print(f"  LR={lr}: 最终平均={stats['final_avg']:.2f}, 最大={stats['max']:.2f}")
    
    print("\n🤖 PPO on Hopper - Batch Size:")
    if 'ppo_batch_size' in results:
        for bs, stats in sorted(results['ppo_batch_size'].items(), key=lambda x: int(x[0])):
            print(f"  BS={bs}: 最终平均={stats['final_avg']:.2f}, 最大={stats['max']:.2f}")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    print("🚀 开始分析超参数调优结果...")
    print()
    
    print("📈 生成DQN学习率对比图...")
    plot_dqn_learning_rate()
    
    print("📈 生成DQN批次大小对比图...")
    plot_dqn_batch_size()
    
    print("📈 生成PPO学习率对比图...")
    plot_ppo_learning_rate()
    
    print("📈 生成PPO批次大小对比图...")
    plot_ppo_batch_size()
    
    print("\n📊 生成统计数据...")
    results = generate_summary_statistics()
    
    print_summary(results)
    
    print("\n✅ 所有分析完成！")
    print(f"📁 图表保存在: outputs/figures/")
