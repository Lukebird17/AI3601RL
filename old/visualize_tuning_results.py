#!/usr/bin/env python3
"""
超参数调优结果可视化脚本
生成丰富的分析图表来展示不同超参数对训练效果的影响
"""

import os
import json
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import csv
from datetime import datetime
from pathlib import Path

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100

# 颜色方案
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
          '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

LINE_STYLES = ['-', '--', '-.', ':']

def load_training_log(log_path):
    """从CSV日志加载训练数据"""
    try:
        df = pd.read_csv(log_path)
        return df
    except Exception as e:
        print(f"警告: 无法加载 {log_path}: {e}")
        return None

def find_experiment_results(base_dir, algorithm, env_name, param_name):
    """查找所有实验结果"""
    env_folder = env_name.replace('NoFrameskip-v4', '').replace('-v4', '').lower()
    search_pattern = os.path.join(
        base_dir, algorithm, env_folder, param_name, '*'
    )
    
    exp_dirs = glob.glob(search_pattern)
    results = []
    
    for exp_dir in exp_dirs:
        # 读取结果JSON
        result_json = os.path.join(exp_dir, 'result.json')
        if not os.path.exists(result_json):
            continue
            
        with open(result_json, 'r') as f:
            result = json.load(f)
        
        # 查找训练日志CSV
        csv_files = glob.glob(os.path.join(exp_dir, '*_log.csv'))
        if not csv_files:
            continue
        
        log_df = load_training_log(csv_files[0])
        if log_df is None:
            continue
        
        result['log_df'] = log_df
        result['exp_dir'] = exp_dir
        results.append(result)
    
    return results

def plot_param_comparison_curves(results, param_name, param_display_name, env_name, output_path):
    """绘制不同参数值的训练曲线对比"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'{param_display_name} Impact on {env_name}\nTraining Curves Comparison', 
                 fontsize=16, fontweight='bold')
    
    # 按参数值排序
    results = sorted(results, key=lambda x: x['param_value'])
    
    for idx, result in enumerate(results):
        if result['status'] != 'success' or 'log_df' not in result:
            continue
        
        df = result['log_df']
        param_value = result['param_value']
        color = COLORS[idx % len(COLORS)]
        
        # 子图1: Episode Reward
        if 'episode' in df.columns and 'reward' in df.columns:
            axes[0, 0].plot(df['episode'], df['reward'], 
                           label=f'{param_name}={param_value}',
                           color=color, alpha=0.3, linewidth=0.5)
            # 平滑曲线
            window = min(50, len(df) // 10)
            if window > 1:
                smoothed = df['reward'].rolling(window=window, center=True).mean()
                axes[0, 0].plot(df['episode'], smoothed, 
                               color=color, linewidth=2)
        
        # 子图2: Average Reward (if available)
        if 'episode' in df.columns and 'avg_reward' in df.columns:
            axes[0, 1].plot(df['episode'], df['avg_reward'],
                           label=f'{param_name}={param_value}',
                           color=color, linewidth=2)
        elif 'episode' in df.columns and 'reward' in df.columns:
            # 计算移动平均
            window = min(100, len(df) // 5)
            if window > 1:
                moving_avg = df['reward'].rolling(window=window).mean()
                axes[0, 1].plot(df['episode'], moving_avg,
                               label=f'{param_name}={param_value}',
                               color=color, linewidth=2)
        
        # 子图3: Loss (if available)
        if 'episode' in df.columns and 'loss' in df.columns:
            axes[1, 0].plot(df['episode'], df['loss'],
                           label=f'{param_name}={param_value}',
                           color=color, alpha=0.6, linewidth=1.5)
        
        # 子图4: Cumulative Reward
        if 'reward' in df.columns:
            cumulative = df['reward'].cumsum()
            axes[1, 1].plot(df['episode'], cumulative,
                           label=f'{param_name}={param_value}',
                           color=color, linewidth=2)
    
    # 设置子图
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Raw Reward')
    axes[0, 0].set_title('Episode Rewards (with smoothing)')
    axes[0, 0].legend(loc='best', fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Average Reward')
    axes[0, 1].set_title('Moving Average Reward')
    axes[0, 1].legend(loc='best', fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].set_title('Training Loss')
    axes[1, 0].legend(loc='best', fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Cumulative Reward')
    axes[1, 1].set_title('Cumulative Reward Over Time')
    axes[1, 1].legend(loc='best', fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 保存训练曲线对比图: {output_path}")

def plot_final_performance_comparison(results, param_name, param_display_name, env_name, output_path):
    """绘制最终性能对比（柱状图 + 箱线图）"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'{param_display_name} Impact on {env_name}\nFinal Performance Comparison',
                 fontsize=14, fontweight='bold')
    
    # 收集数据
    param_values = []
    best_rewards = []
    final_rewards = []
    last_100_rewards = []  # 最后100 episodes的reward分布
    
    for result in sorted(results, key=lambda x: x['param_value']):
        if result['status'] != 'success' or 'log_df' not in result:
            continue
        
        param_values.append(str(result['param_value']))
        best_rewards.append(result.get('best_reward', 0))
        final_rewards.append(result.get('final_reward', 0))
        
        # 获取最后100 episodes的rewards
        df = result['log_df']
        if 'reward' in df.columns:
            last_100 = df['reward'].tail(100).values
            last_100_rewards.append(last_100)
        else:
            last_100_rewards.append([])
    
    # 子图1: 柱状图 - Best vs Final
    x = np.arange(len(param_values))
    width = 0.35
    
    axes[0].bar(x - width/2, best_rewards, width, label='Best Reward', 
                color='#2ca02c', alpha=0.8)
    axes[0].bar(x + width/2, final_rewards, width, label='Final Reward',
                color='#1f77b4', alpha=0.8)
    
    axes[0].set_xlabel(param_display_name, fontsize=12)
    axes[0].set_ylabel('Reward', fontsize=12)
    axes[0].set_title('Best vs Final Reward')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(param_values, rotation=45)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # 标注数值
    for i, (best, final) in enumerate(zip(best_rewards, final_rewards)):
        axes[0].text(i - width/2, best + max(best_rewards)*0.01, f'{best:.1f}',
                    ha='center', va='bottom', fontsize=8)
        axes[0].text(i + width/2, final + max(final_rewards)*0.01, f'{final:.1f}',
                    ha='center', va='bottom', fontsize=8)
    
    # 子图2: 箱线图 - 最后100 episodes的分布
    positions = list(range(1, len(param_values) + 1))
    bp = axes[1].boxplot(last_100_rewards, positions=positions, widths=0.6,
                         patch_artist=True, showmeans=True,
                         meanprops=dict(marker='D', markerfacecolor='red', markersize=6))
    
    # 美化箱线图
    for patch, color in zip(bp['boxes'], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    
    axes[1].set_xlabel(param_display_name, fontsize=12)
    axes[1].set_ylabel('Reward Distribution', fontsize=12)
    axes[1].set_title('Last 100 Episodes Performance Distribution')
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(param_values, rotation=45)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 保存最终性能对比图: {output_path}")

def plot_convergence_speed_analysis(results, param_name, param_display_name, env_name, output_path, threshold=None):
    """分析收敛速度"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'{param_display_name} Impact on {env_name}\nConvergence Speed Analysis',
                 fontsize=14, fontweight='bold')
    
    # 自动设置阈值（如果未提供）
    if threshold is None:
        all_rewards = []
        for result in results:
            if result['status'] == 'success' and 'log_df' in result:
                all_rewards.extend(result['log_df']['reward'].values)
        if all_rewards:
            threshold = np.percentile(all_rewards, 75)  # 75百分位作为阈值
    
    param_values = []
    episodes_to_threshold = []
    max_rewards = []
    
    for result in sorted(results, key=lambda x: x['param_value']):
        if result['status'] != 'success' or 'log_df' not in result:
            continue
        
        df = result['log_df']
        param_values.append(str(result['param_value']))
        
        # 计算达到阈值所需episodes
        if 'reward' in df.columns:
            # 使用移动平均来判断
            window = min(50, len(df) // 10)
            if window > 1:
                smoothed = df['reward'].rolling(window=window).mean()
                reached = smoothed >= threshold
                if reached.any():
                    first_reach = df.loc[reached.idxmax(), 'episode']
                    episodes_to_threshold.append(first_reach)
                else:
                    episodes_to_threshold.append(df['episode'].max())  # 未达到
            else:
                episodes_to_threshold.append(df['episode'].max())
            
            max_rewards.append(df['reward'].max())
        else:
            episodes_to_threshold.append(0)
            max_rewards.append(0)
    
    # 子图1: 收敛速度柱状图
    x = np.arange(len(param_values))
    bars = axes[0].bar(x, episodes_to_threshold, color=COLORS[:len(x)], alpha=0.7)
    axes[0].axhline(y=threshold, color='r', linestyle='--', linewidth=2,
                    label=f'Threshold = {threshold:.1f}')
    axes[0].set_xlabel(param_display_name, fontsize=12)
    axes[0].set_ylabel('Episodes to Reach Threshold', fontsize=12)
    axes[0].set_title(f'Convergence Speed (Threshold={threshold:.1f})')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(param_values, rotation=45)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # 标注数值
    for i, val in enumerate(episodes_to_threshold):
        axes[0].text(i, val + max(episodes_to_threshold)*0.01, f'{int(val)}',
                    ha='center', va='bottom', fontsize=9)
    
    # 子图2: 最大reward对比
    bars = axes[1].bar(x, max_rewards, color=COLORS[:len(x)], alpha=0.7)
    axes[1].set_xlabel(param_display_name, fontsize=12)
    axes[1].set_ylabel('Maximum Reward Achieved', fontsize=12)
    axes[1].set_title('Peak Performance')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(param_values, rotation=45)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # 标注数值
    for i, val in enumerate(max_rewards):
        axes[1].text(i, val + max(max_rewards)*0.01, f'{val:.1f}',
                    ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 保存收敛速度分析图: {output_path}")

def plot_comprehensive_summary(all_results, algorithm, env_name, output_path):
    """生成综合总结图"""
    n_params = len(all_results)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'{algorithm.upper()} Hyperparameter Sensitivity on {env_name}\nComprehensive Summary',
                 fontsize=16, fontweight='bold')
    
    # 收集所有参数的最佳性能
    param_names = []
    param_best_configs = []
    param_best_rewards = []
    param_worst_rewards = []
    param_mean_rewards = []
    
    for param_name, results in all_results.items():
        if not results:
            continue
        
        param_names.append(param_name)
        
        rewards = []
        for result in results:
            if result['status'] == 'success':
                rewards.append(result.get('best_reward', 0))
        
        if rewards:
            best_idx = np.argmax(rewards)
            param_best_rewards.append(max(rewards))
            param_worst_rewards.append(min(rewards))
            param_mean_rewards.append(np.mean(rewards))
            param_best_configs.append(results[best_idx]['param_value'])
        else:
            param_best_rewards.append(0)
            param_worst_rewards.append(0)
            param_mean_rewards.append(0)
            param_best_configs.append('N/A')
    
    x = np.arange(len(param_names))
    
    # 子图1: 最佳性能对比
    bars = axes[0, 0].bar(x, param_best_rewards, color=COLORS[:len(x)], alpha=0.7)
    axes[0, 0].set_ylabel('Best Reward', fontsize=12)
    axes[0, 0].set_title('Best Performance per Parameter')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(param_names, rotation=45, ha='right')
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    for i, (reward, config) in enumerate(zip(param_best_rewards, param_best_configs)):
        axes[0, 0].text(i, reward + max(param_best_rewards)*0.01,
                       f'{reward:.1f}\n({config})',
                       ha='center', va='bottom', fontsize=8)
    
    # 子图2: 性能范围 (min, mean, max)
    axes[0, 1].plot(x, param_best_rewards, 'o-', label='Best', linewidth=2, markersize=8)
    axes[0, 1].plot(x, param_mean_rewards, 's-', label='Mean', linewidth=2, markersize=8)
    axes[0, 1].plot(x, param_worst_rewards, '^-', label='Worst', linewidth=2, markersize=8)
    axes[0, 1].fill_between(x, param_worst_rewards, param_best_rewards, alpha=0.2)
    axes[0, 1].set_ylabel('Reward', fontsize=12)
    axes[0, 1].set_title('Performance Range Across Configurations')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(param_names, rotation=45, ha='right')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 子图3: 敏感性分析 (range / mean)
    sensitivity = [(best - worst) / mean if mean > 0 else 0 
                   for best, worst, mean in zip(param_best_rewards, param_worst_rewards, param_mean_rewards)]
    bars = axes[1, 0].bar(x, sensitivity, color=COLORS[:len(x)], alpha=0.7)
    axes[1, 0].set_ylabel('Sensitivity Score', fontsize=12)
    axes[1, 0].set_title('Parameter Sensitivity (Variance/Mean Ratio)')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(param_names, rotation=45, ha='right')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    for i, val in enumerate(sensitivity):
        axes[1, 0].text(i, val + max(sensitivity)*0.01, f'{val:.2f}',
                       ha='center', va='bottom', fontsize=9)
    
    # 子图4: 推荐配置表
    axes[1, 1].axis('off')
    table_data = []
    for name, config, reward in zip(param_names, param_best_configs, param_best_rewards):
        table_data.append([name, str(config), f'{reward:.2f}'])
    
    table = axes[1, 1].table(cellText=table_data,
                            colLabels=['Parameter', 'Best Value', 'Best Reward'],
                            cellLoc='center',
                            loc='center',
                            bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # 美化表格
    for i in range(len(table_data) + 1):
        for j in range(3):
            cell = table[(i, j)]
            if i == 0:
                cell.set_facecolor('#4CAF50')
                cell.set_text_props(weight='bold', color='white')
            else:
                cell.set_facecolor('#f0f0f0' if i % 2 == 0 else 'white')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 保存综合总结图: {output_path}")

def analyze_hyperparameter_study(base_dir, algorithm, env_name):
    """分析特定环境的超参数研究"""
    print(f"\n{'='*80}")
    print(f"📊 分析 {algorithm.upper()} 在 {env_name} 上的超参数研究")
    print(f"{'='*80}\n")
    
    # 创建输出目录
    vis_dir = os.path.join(base_dir, algorithm, 'visualizations', env_name.replace('NoFrameskip-v4', '').replace('-v4', '').lower())
    os.makedirs(vis_dir, exist_ok=True)
    
    # 参数配置
    if algorithm == 'dqn':
        param_configs = {
            'learning_rate': 'Learning Rate',
            'batch_size': 'Batch Size',
            'epsilon_decay': 'Epsilon Decay',
            'target_update_freq': 'Target Update Frequency'
        }
        thresholds = {
            'PongNoFrameskip-v4': 18.0,
            'BreakoutNoFrameskip-v4': 30.0
        }
    else:  # ppo
        param_configs = {
            'learning_rate': 'Learning Rate',
            'batch_size': 'Batch Size',
            'entropy_coef': 'Entropy Coefficient',
            'clip_epsilon': 'Clip Range'
        }
        thresholds = {
            'Hopper-v4': 800.0,
            'HalfCheetah-v4': 1000.0
        }
    
    threshold = thresholds.get(env_name, None)
    all_results = {}
    
    # 为每个参数生成可视化
    for param_name, param_display in param_configs.items():
        print(f"\n分析参数: {param_display}")
        
        results = find_experiment_results(base_dir, algorithm, env_name, param_name)
        if not results:
            print(f"⚠️  未找到 {param_name} 的实验结果")
            continue
        
        print(f"   找到 {len(results)} 个实验")
        all_results[param_name] = results
        
        # 生成各类图表
        # 1. 训练曲线对比
        curves_path = os.path.join(vis_dir, f'{param_name}_training_curves.png')
        plot_param_comparison_curves(results, param_name, param_display, env_name, curves_path)
        
        # 2. 最终性能对比
        performance_path = os.path.join(vis_dir, f'{param_name}_final_performance.png')
        plot_final_performance_comparison(results, param_name, param_display, env_name, performance_path)
        
        # 3. 收敛速度分析
        convergence_path = os.path.join(vis_dir, f'{param_name}_convergence_speed.png')
        plot_convergence_speed_analysis(results, param_name, param_display, env_name, convergence_path, threshold)
    
    # 生成综合总结
    if all_results:
        summary_path = os.path.join(vis_dir, f'comprehensive_summary.png')
        plot_comprehensive_summary(all_results, algorithm, env_name, summary_path)
    
    print(f"\n✅ {env_name} 分析完成！可视化保存至: {vis_dir}\n")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='超参数调优结果可视化')
    parser.add_argument('--algo', type=str, required=True, choices=['dqn', 'ppo'],
                        help='算法类型')
    parser.add_argument('--env', type=str, required=True,
                        help='环境名称')
    parser.add_argument('--base-dir', type=str, 
                        default='outputs/hyperparameter_tuning',
                        help='实验结果基础目录')
    
    args = parser.parse_args()
    
    analyze_hyperparameter_study(args.base_dir, args.algo, args.env)

if __name__ == '__main__':
    main()
