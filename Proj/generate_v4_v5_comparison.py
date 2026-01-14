#!/usr/bin/env python3
"""
生成DQN v4和v5环境的对比图表
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

# 配置matplotlib
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.dpi'] = 150

def smooth_curve(data, window=10):
    """平滑曲线"""
    if len(data) < window:
        return data
    return pd.Series(data).rolling(window=window, min_periods=1).mean().values

def calculate_metrics(rewards, window=100):
    """计算训练指标"""
    smoothed = smooth_curve(rewards, window=min(window, len(rewards)))
    
    # 计算稳定性（最后1000个episode的标准差）
    stability_window = min(1000, len(rewards))
    stability = np.std(rewards[-stability_window:])
    
    # 计算最终性能
    final_window = min(50, len(rewards))
    final_mean = np.mean(rewards[-final_window:])
    
    # 计算学习曲线面积（AUC）
    auc = np.mean(smoothed)
    
    return {
        'final_mean': final_mean,
        'max_smoothed': np.max(smoothed),
        'stability': stability,
        'auc': auc
    }

def load_and_merge_csvs(file_paths):
    """加载并合并多个CSV文件"""
    all_data = []
    for fp in file_paths:
        if Path(fp).exists():
            df = pd.read_csv(fp)
            all_data.append(df)
    
    if not all_data:
        return None
    
    # 合并所有数据
    merged = pd.concat(all_data, ignore_index=True)
    # 按episode排序
    merged = merged.sort_values('episode').reset_index(drop=True)
    return merged

def plot_comparison(env_name, v4_paths, v5_paths, output_path):
    """绘制v4和v5的对比图（包含多个指标）"""
    # 加载数据
    v4_data = load_and_merge_csvs(v4_paths)
    v5_data = load_and_merge_csvs(v5_paths)
    
    if v4_data is None and v5_data is None:
        print(f"⚠️  {env_name}: 没有找到训练数据")
        return False
    
    # 截断到较短的长度
    min_episodes = float('inf')
    if v4_data is not None:
        min_episodes = min(min_episodes, len(v4_data))
    if v5_data is not None:
        min_episodes = min(min_episodes, len(v5_data))
    
    if v4_data is not None:
        v4_data = v4_data.iloc[:min_episodes]
    if v5_data is not None:
        v5_data = v5_data.iloc[:min_episodes]
    
    print(f"  截断至 {min_episodes} episodes")
    
    # 创建4个子图
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # 子图1: 训练曲线
    ax1 = fig.add_subplot(gs[0, :])
    
    # 子图2: 滑动平均对比
    ax2 = fig.add_subplot(gs[1, 0])
    
    # 子图3: 累积奖励对比
    ax3 = fig.add_subplot(gs[1, 1])
    
    # 子图4: 指标对比柱状图
    ax4 = fig.add_subplot(gs[2, :])
    
    metrics_v4 = None
    metrics_v5 = None
    
    # 绘制v4数据
    if v4_data is not None:
        episodes_v4 = v4_data['episode'].values
        rewards_v4 = v4_data['reward'].values
        smoothed_v4 = smooth_curve(rewards_v4, window=20)
        
        # 子图1: 原始+平滑曲线
        ax1.plot(episodes_v4, rewards_v4, alpha=0.2, color='blue', linewidth=0.5)
        ax1.plot(episodes_v4, smoothed_v4, label='v4 (NoFrameskip)', 
                color='blue', linewidth=2.5)
        
        # 子图2: 滑动窗口平均
        window_100 = smooth_curve(rewards_v4, window=100)
        ax2.plot(episodes_v4, window_100, color='blue', linewidth=2, label='v4')
        
        # 子图3: 累积平均奖励
        cumulative_v4 = np.cumsum(rewards_v4) / np.arange(1, len(rewards_v4) + 1)
        ax3.plot(episodes_v4, cumulative_v4, color='blue', linewidth=2, label='v4')
        
        # 计算指标
        metrics_v4 = calculate_metrics(rewards_v4)
        print(f"  v4: 最终={metrics_v4['final_mean']:.2f}, "
              f"最大={metrics_v4['max_smoothed']:.2f}, "
              f"稳定性={metrics_v4['stability']:.2f}, "
              f"AUC={metrics_v4['auc']:.2f}")
    
    # 绘制v5数据
    if v5_data is not None:
        episodes_v5 = v5_data['episode'].values
        rewards_v5 = v5_data['reward'].values
        smoothed_v5 = smooth_curve(rewards_v5, window=20)
        
        # 子图1: 原始+平滑曲线
        ax1.plot(episodes_v5, rewards_v5, alpha=0.2, color='red', linewidth=0.5)
        ax1.plot(episodes_v5, smoothed_v5, label='v5 (ALE)', 
                color='red', linewidth=2.5)
        
        # 子图2: 滑动窗口平均
        window_100 = smooth_curve(rewards_v5, window=100)
        ax2.plot(episodes_v5, window_100, color='red', linewidth=2, label='v5')
        
        # 子图3: 累积平均奖励
        cumulative_v5 = np.cumsum(rewards_v5) / np.arange(1, len(rewards_v5) + 1)
        ax3.plot(episodes_v5, cumulative_v5, color='red', linewidth=2, label='v5')
        
        # 计算指标
        metrics_v5 = calculate_metrics(rewards_v5)
        print(f"  v5: 最终={metrics_v5['final_mean']:.2f}, "
              f"最大={metrics_v5['max_smoothed']:.2f}, "
              f"稳定性={metrics_v5['stability']:.2f}, "
              f"AUC={metrics_v5['auc']:.2f}")
    
    # 配置子图1
    ax1.set_xlabel('Episode', fontsize=11)
    ax1.set_ylabel('Episode Reward', fontsize=11)
    ax1.set_title(f'{env_name}: Training Curves Comparison', fontsize=12, fontweight='bold')
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 配置子图2
    ax2.set_xlabel('Episode', fontsize=11)
    ax2.set_ylabel('Moving Average (window=100)', fontsize=11)
    ax2.set_title('Learning Progress', fontsize=11)
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    
    # 配置子图3
    ax3.set_xlabel('Episode', fontsize=11)
    ax3.set_ylabel('Cumulative Average Reward', fontsize=11)
    ax3.set_title('Overall Performance', fontsize=11)
    ax3.legend(loc='best')
    ax3.grid(True, alpha=0.3)
    
    # 子图4: 指标对比
    if metrics_v4 is not None and metrics_v5 is not None:
        metric_names = ['Final\nPerformance', 'Peak\nPerformance', 'Stability\n(lower=better)', 'Average\nReward (AUC)']
        v4_values = [metrics_v4['final_mean'], metrics_v4['max_smoothed'], 
                     metrics_v4['stability'], metrics_v4['auc']]
        v5_values = [metrics_v5['final_mean'], metrics_v5['max_smoothed'], 
                     metrics_v5['stability'], metrics_v5['auc']]
        
        x = np.arange(len(metric_names))
        width = 0.35
        
        # 归一化稳定性（翻转，因为越小越好）
        max_stability = max(metrics_v4['stability'], metrics_v5['stability'])
        if max_stability > 0:
            v4_values_norm = v4_values.copy()
            v5_values_norm = v5_values.copy()
            v4_values_norm[2] = max_stability - metrics_v4['stability']
            v5_values_norm[2] = max_stability - metrics_v5['stability']
        else:
            v4_values_norm = v4_values
            v5_values_norm = v5_values
        
        bars1 = ax4.bar(x - width/2, v4_values_norm, width, label='v4', color='blue', alpha=0.7)
        bars2 = ax4.bar(x + width/2, v5_values_norm, width, label='v5', color='red', alpha=0.7)
        
        # 添加数值标签
        for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
            height1 = bar1.get_height()
            height2 = bar2.get_height()
            # 使用原始值（除了稳定性）
            val1 = v4_values[i]
            val2 = v5_values[i]
            ax4.text(bar1.get_x() + bar1.get_width()/2., height1,
                    f'{val1:.1f}', ha='center', va='bottom', fontsize=9)
            ax4.text(bar2.get_x() + bar2.get_width()/2., height2,
                    f'{val2:.1f}', ha='center', va='bottom', fontsize=9)
        
        ax4.set_ylabel('Value', fontsize=11)
        ax4.set_title('Performance Metrics Comparison', fontsize=11)
        ax4.set_xticks(x)
        ax4.set_xticklabels(metric_names, fontsize=10)
        ax4.legend(fontsize=10)
        ax4.grid(True, alpha=0.3, axis='y')
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 已保存: {output_path}")
    return True

def main():
    """主函数"""
    base_dir = Path('outputs/results/logs')
    output_dir = Path('outputs/figures')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 定义每个环境的v4和v5路径
    environments = {
        'Pong': {
            'v4': [
                base_dir / 'DQN_PongNoFrameskip-v4_20251228_172326/DQN_PongNoFrameskip-v4_20251228_172326_training.csv',
                base_dir / 'DQN_PongNoFrameskip-v4/session_20260111_211738_training.csv',
                base_dir / 'DQN_PongNoFrameskip-v4/session_20260111_225542_training.csv',
                base_dir / 'DQN_PongNoFrameskip-v4/session_20260112_034107_training.csv',
                base_dir / 'DQN_PongNoFrameskip-v4/session_20260112_062619_training.csv',
                base_dir / 'DQN_PongNoFrameskip-v4/session_20260112_095404_training.csv',
                base_dir / 'DQN_PongNoFrameskip-v4/session_20260112_120654_training.csv',
            ],
            'v5': [
                base_dir / 'DQN_ALE/Pong-v5/session_20251230_181720_training.csv',
                base_dir / 'DQN_ALE/Pong-v5/session_20251230_213058_training.csv',
            ]
        },
        'Breakout': {
            'v4': [
                base_dir / 'DQN_BreakoutNoFrameskip-v4_20251228_172252/DQN_BreakoutNoFrameskip-v4_20251228_172252_training.csv',
            ],
            'v5': [
                base_dir / 'DQN_ALE/Breakout-v5/session_20251230_181740_training.csv',
            ]
        },
        'Boxing': {
            'v4': [
                base_dir / 'DQN_BoxingNoFrameskip-v4_20251228_172356/DQN_BoxingNoFrameskip-v4_20251228_172356_training.csv',
            ],
            'v5': [
                base_dir / 'DQN_ALE/Boxing-v5/session_20251230_181744_training.csv',
            ]
        },
        'VideoPinball': {
            'v4': [
                base_dir / 'DQN_VideoPinballNoFrameskip-v4_20251228_172422/DQN_VideoPinballNoFrameskip-v4_20251228_172422_training.csv',
            ],
            'v5': [
                base_dir / 'DQN_ALE/VideoPinball-v5/session_20251230_181757_training.csv',
            ]
        }
    }
    
    print("\n" + "="*60)
    print("生成DQN v4 vs v5对比图表")
    print("="*60 + "\n")
    
    for env_name, paths in environments.items():
        print(f"\n处理 {env_name}:")
        output_path = output_dir / f'dqn_{env_name.lower()}_v4_v5_comparison.png'
        plot_comparison(env_name, paths['v4'], paths['v5'], output_path)
    
    print("\n" + "="*60)
    print("✅ 所有对比图表生成完成！")
    print("="*60)

if __name__ == '__main__':
    main()
