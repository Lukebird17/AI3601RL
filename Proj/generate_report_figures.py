#!/usr/bin/env python3
"""
生成项目报告所需的所有可视化图表
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-whitegrid')

# 读取评估结果
eval_json = "/home/honglianglu/hdd/AI3601RL/Proj/outputs/evaluation_reports/evaluation_report_20260104_184442.json"
with open(eval_json, 'r') as f:
    data = json.load(f)

# 创建输出目录
output_dir = Path("/home/honglianglu/hdd/AI3601RL/Proj/outputs/report_figures")
output_dir.mkdir(parents=True, exist_ok=True)

results = data['results']

# 分离DQN和PPO结果
dqn_results = [r for r in results if r['algo'] == 'DQN']
ppo_results = [r for r in results if r['algo'] == 'PPO']

# 分离v4和v5
dqn_v4 = [r for r in dqn_results if 'NoFrameskip-v4' in r['env_name']]
dqn_v5 = [r for r in dqn_results if '-v5' in r['env_name'] and 'NoFrameskip' not in r['env_name']]

print("生成报告图表...")
print("=" * 60)

# ============================================================================
# 图1: DQN v4 vs v5 性能对比
# ============================================================================
print("生成图1: DQN v4 vs v5 性能对比...")

fig, ax = plt.subplots(figsize=(14, 6))

games = ['Breakout', 'Pong', 'Boxing', 'VideoPinball']
x = np.arange(len(games))
width = 0.35

v4_means = [r['mean_reward'] for r in dqn_v4]
v4_stds = [r['std_reward'] for r in dqn_v4]
v5_means = [r['mean_reward'] for r in dqn_v5]
v5_stds = [r['std_reward'] for r in dqn_v5]

bars1 = ax.bar(x - width/2, v4_means, width, yerr=v4_stds, 
               label='v4 (NoFrameskip)', capsize=5, alpha=0.8, color='#3498db')
bars2 = ax.bar(x + width/2, v5_means, width, yerr=v5_stds,
               label='v5 (ALE)', capsize=5, alpha=0.8, color='#e74c3c')

ax.set_xlabel('Environment', fontsize=14, fontweight='bold')
ax.set_ylabel('Mean Reward (20 episodes)', fontsize=14, fontweight='bold')
ax.set_title('DQN Performance: v4 vs v5 Comparison', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(games, fontsize=12)
ax.legend(fontsize=12)
ax.grid(axis='y', alpha=0.3)

# 添加数值标签
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}',
                ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig(output_dir / 'dqn_v4_vs_v5_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ 已保存: {output_dir / 'dqn_v4_vs_v5_comparison.png'}")

# ============================================================================
# 图2: PPO各环境性能对比
# ============================================================================
print("生成图2: PPO各环境性能对比...")

fig, ax = plt.subplots(figsize=(12, 6))

ppo_envs = [r['env_name'].replace('-v4', '') for r in ppo_results]
ppo_means = [r['mean_reward'] for r in ppo_results]
ppo_stds = [r['std_reward'] for r in ppo_results]

colors = ['#2ecc71', '#3498db', '#9b59b6', '#e67e22']
bars = ax.bar(ppo_envs, ppo_means, yerr=ppo_stds, capsize=5, 
              alpha=0.8, color=colors, edgecolor='black', linewidth=1.5)

ax.set_xlabel('Environment', fontsize=14, fontweight='bold')
ax.set_ylabel('Mean Reward (20 episodes)', fontsize=14, fontweight='bold')
ax.set_title('PPO Performance on MuJoCo Tasks', fontsize=16, fontweight='bold')
ax.grid(axis='y', alpha=0.3)

# 添加数值标签
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.1f}',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig(output_dir / 'ppo_mujoco_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ 已保存: {output_dir / 'ppo_mujoco_comparison.png'}")

# ============================================================================
# 图3: DQN所有环境详细对比（包括v4和v5）
# ============================================================================
print("生成图3: DQN所有环境详细对比...")

fig, ax = plt.subplots(figsize=(16, 7))

all_dqn_envs = [r['env_name'] for r in dqn_results]
all_dqn_means = [r['mean_reward'] for r in dqn_results]
all_dqn_stds = [r['std_reward'] for r in dqn_results]

# 设置颜色：v4用蓝色，v5用红色
colors = ['#3498db' if 'NoFrameskip' in env else '#e74c3c' for env in all_dqn_envs]

bars = ax.bar(range(len(all_dqn_envs)), all_dqn_means, yerr=all_dqn_stds,
              capsize=5, alpha=0.8, color=colors, edgecolor='black', linewidth=1)

ax.set_xlabel('Environment', fontsize=14, fontweight='bold')
ax.set_ylabel('Mean Reward (20 episodes)', fontsize=14, fontweight='bold')
ax.set_title('DQN Performance Across All Atari Environments', fontsize=16, fontweight='bold')
ax.set_xticks(range(len(all_dqn_envs)))
ax.set_xticklabels(all_dqn_envs, rotation=45, ha='right', fontsize=10)
ax.grid(axis='y', alpha=0.3)

# 添加图例
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#3498db', label='v4 (NoFrameskip)'),
                   Patch(facecolor='#e74c3c', label='v5 (ALE)')]
ax.legend(handles=legend_elements, fontsize=12)

# 添加数值标签
for i, bar in enumerate(bars):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.1f}',
            ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(output_dir / 'dqn_all_environments.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ 已保存: {output_dir / 'dqn_all_environments.png'}")

# ============================================================================
# 图4: 所有环境性能总览（DQN+PPO）
# ============================================================================
print("生成图4: 所有环境性能总览...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))

# DQN部分
ax1.bar(range(len(all_dqn_envs)), all_dqn_means, color=colors, alpha=0.8, edgecolor='black')
ax1.set_xlabel('Atari Games', fontsize=13, fontweight='bold')
ax1.set_ylabel('Mean Reward', fontsize=13, fontweight='bold')
ax1.set_title('DQN on Atari (v4 & v5)', fontsize=14, fontweight='bold')
ax1.set_xticks(range(len(all_dqn_envs)))
ax1.set_xticklabels([env.replace('NoFrameskip-', '') for env in all_dqn_envs], 
                     rotation=45, ha='right', fontsize=9)
ax1.grid(axis='y', alpha=0.3)

# PPO部分
ppo_colors = ['#2ecc71', '#3498db', '#9b59b6', '#e67e22']
ax2.bar(range(len(ppo_envs)), ppo_means, color=ppo_colors, alpha=0.8, edgecolor='black')
ax2.set_xlabel('MuJoCo Tasks', fontsize=13, fontweight='bold')
ax2.set_ylabel('Mean Reward', fontsize=13, fontweight='bold')
ax2.set_title('PPO on MuJoCo', fontsize=14, fontweight='bold')
ax2.set_xticks(range(len(ppo_envs)))
ax2.set_xticklabels(ppo_envs, fontsize=11)
ax2.grid(axis='y', alpha=0.3)

plt.suptitle('Complete Performance Overview: DQN & PPO', 
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(output_dir / 'complete_performance_overview.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ 已保存: {output_dir / 'complete_performance_overview.png'}")

# ============================================================================
# 图5: DQN各游戏的20次评估分布（箱线图）
# ============================================================================
print("生成图5: DQN评估分布箱线图...")

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()

for idx, result in enumerate(dqn_results):
    ax = axes[idx]
    episodes = result['episode_rewards']
    
    # 箱线图
    bp = ax.boxplot([episodes], widths=0.6, patch_artist=True,
                     boxprops=dict(facecolor='lightblue', alpha=0.7),
                     medianprops=dict(color='red', linewidth=2),
                     whiskerprops=dict(linewidth=1.5),
                     capprops=dict(linewidth=1.5))
    
    # 叠加散点图
    y = episodes
    x = np.random.normal(1, 0.04, size=len(y))
    ax.scatter(x, y, alpha=0.6, s=50, c='darkblue')
    
    # 添加统计信息
    ax.axhline(result['mean_reward'], color='green', linestyle='--', 
               linewidth=2, label=f"Mean: {result['mean_reward']:.1f}")
    
    ax.set_title(result['env_name'], fontsize=11, fontweight='bold')
    ax.set_ylabel('Reward', fontsize=10)
    ax.set_xticks([])
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=8, loc='best')

plt.suptitle('DQN Evaluation Distribution (20 Episodes per Environment)', 
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'dqn_evaluation_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ 已保存: {output_dir / 'dqn_evaluation_distribution.png'}")

# ============================================================================
# 图6: PPO各任务的20次评估分布（箱线图）
# ============================================================================
print("生成图6: PPO评估分布箱线图...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

colors = ['#2ecc71', '#3498db', '#9b59b6', '#e67e22']

for idx, result in enumerate(ppo_results):
    ax = axes[idx]
    episodes = result['episode_rewards']
    
    # 箱线图
    bp = ax.boxplot([episodes], widths=0.6, patch_artist=True,
                     boxprops=dict(facecolor=colors[idx], alpha=0.5),
                     medianprops=dict(color='red', linewidth=2),
                     whiskerprops=dict(linewidth=1.5),
                     capprops=dict(linewidth=1.5))
    
    # 叠加散点图
    y = episodes
    x = np.random.normal(1, 0.04, size=len(y))
    ax.scatter(x, y, alpha=0.6, s=60, c=colors[idx], edgecolors='black')
    
    # 添加统计信息
    ax.axhline(result['mean_reward'], color='darkred', linestyle='--', 
               linewidth=2, label=f"Mean: {result['mean_reward']:.1f}")
    ax.axhline(result['mean_reward'] + result['std_reward'], 
               color='gray', linestyle=':', linewidth=1, alpha=0.7)
    ax.axhline(result['mean_reward'] - result['std_reward'], 
               color='gray', linestyle=':', linewidth=1, alpha=0.7)
    
    ax.set_title(result['env_name'], fontsize=13, fontweight='bold')
    ax.set_ylabel('Reward', fontsize=11)
    ax.set_xticks([])
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=10, loc='best')

plt.suptitle('PPO Evaluation Distribution (20 Episodes per Environment)', 
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'ppo_evaluation_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ 已保存: {output_dir / 'ppo_evaluation_distribution.png'}")

# ============================================================================
# 图7: DQN v4 vs v5 详细对比（每个游戏独立子图）
# ============================================================================
print("生成图7: DQN v4 vs v5 详细对比（子图）...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

for idx, game in enumerate(games):
    ax = axes[idx]
    
    v4_result = dqn_v4[idx]
    v5_result = dqn_v5[idx]
    
    # 绘制每次评估的结果
    episodes = range(1, 21)
    ax.plot(episodes, v4_result['episode_rewards'], 'o-', 
            label=f"v4 (Mean: {v4_result['mean_reward']:.1f})", 
            linewidth=2, markersize=6, color='#3498db')
    ax.plot(episodes, v5_result['episode_rewards'], 's-', 
            label=f"v5 (Mean: {v5_result['mean_reward']:.1f})", 
            linewidth=2, markersize=6, color='#e74c3c')
    
    # 添加均值线
    ax.axhline(v4_result['mean_reward'], color='#3498db', 
               linestyle='--', alpha=0.5, linewidth=1.5)
    ax.axhline(v5_result['mean_reward'], color='#e74c3c', 
               linestyle='--', alpha=0.5, linewidth=1.5)
    
    ax.set_xlabel('Episode', fontsize=11, fontweight='bold')
    ax.set_ylabel('Reward', fontsize=11, fontweight='bold')
    ax.set_title(f'{game}: v4 vs v5', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

plt.suptitle('DQN Episode-by-Episode Comparison: v4 vs v5', 
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'dqn_v4_vs_v5_detailed.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ 已保存: {output_dir / 'dqn_v4_vs_v5_detailed.png'}")

# ============================================================================
# 图8: PPO各任务的逐episode表现
# ============================================================================
print("生成图8: PPO逐episode表现...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

for idx, result in enumerate(ppo_results):
    ax = axes[idx]
    
    episodes = range(1, 21)
    rewards = result['episode_rewards']
    
    # 绘制折线图
    ax.plot(episodes, rewards, 'o-', linewidth=2.5, markersize=7, 
            color=colors[idx], label=f"Episodes")
    
    # 添加均值线和标准差区域
    mean = result['mean_reward']
    std = result['std_reward']
    ax.axhline(mean, color='darkred', linestyle='--', 
               linewidth=2, label=f"Mean: {mean:.1f}")
    ax.fill_between(episodes, mean - std, mean + std, 
                     alpha=0.2, color=colors[idx])
    
    ax.set_xlabel('Episode', fontsize=11, fontweight='bold')
    ax.set_ylabel('Reward', fontsize=11, fontweight='bold')
    ax.set_title(result['env_name'], fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

plt.suptitle('PPO Episode-by-Episode Performance', 
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / 'ppo_episode_by_episode.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ 已保存: {output_dir / 'ppo_episode_by_episode.png'}")

# ============================================================================
# 图9: 稳定性分析（标准差对比）
# ============================================================================
print("生成图9: 稳定性分析...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# DQN稳定性
ax1.bar(range(len(all_dqn_envs)), all_dqn_stds, color=colors, alpha=0.8, edgecolor='black')
ax1.set_xlabel('Environment', fontsize=12, fontweight='bold')
ax1.set_ylabel('Standard Deviation', fontsize=12, fontweight='bold')
ax1.set_title('DQN Performance Stability (Lower is Better)', fontsize=14, fontweight='bold')
ax1.set_xticks(range(len(all_dqn_envs)))
ax1.set_xticklabels([env.replace('NoFrameskip-', '') for env in all_dqn_envs], 
                     rotation=45, ha='right', fontsize=9)
ax1.grid(axis='y', alpha=0.3)

# 添加数值标签
for i, v in enumerate(all_dqn_stds):
    ax1.text(i, v, f'{v:.1f}', ha='center', va='bottom', fontsize=9)

# PPO稳定性
ppo_stds = [r['std_reward'] for r in ppo_results]
ax2.bar(range(len(ppo_envs)), ppo_stds, color=ppo_colors, alpha=0.8, edgecolor='black')
ax2.set_xlabel('Environment', fontsize=12, fontweight='bold')
ax2.set_ylabel('Standard Deviation', fontsize=12, fontweight='bold')
ax2.set_title('PPO Performance Stability (Lower is Better)', fontsize=14, fontweight='bold')
ax2.set_xticks(range(len(ppo_envs)))
ax2.set_xticklabels(ppo_envs, fontsize=11)
ax2.grid(axis='y', alpha=0.3)

# 添加数值标签
for i, v in enumerate(ppo_stds):
    ax2.text(i, v, f'{v:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.suptitle('Algorithm Stability Analysis', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(output_dir / 'stability_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ 已保存: {output_dir / 'stability_analysis.png'}")

# ============================================================================
# 图10: 性能范围对比（Min-Max）
# ============================================================================
print("生成图10: 性能范围对比...")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))

# DQN范围
x_pos = np.arange(len(all_dqn_envs))
dqn_range_colors = ['#3498db' if 'NoFrameskip' in env else '#e74c3c' for env in all_dqn_envs]
for i, result in enumerate(dqn_results):
    min_r = result['min_reward']
    max_r = result['max_reward']
    mean_r = result['mean_reward']
    
    # 绘制范围线
    ax1.plot([i, i], [min_r, max_r], 'k-', linewidth=2, alpha=0.5)
    # 绘制最小值
    ax1.scatter(i, min_r, s=100, color='red', marker='v', zorder=3, label='Min' if i == 0 else '')
    # 绘制最大值
    ax1.scatter(i, max_r, s=100, color='green', marker='^', zorder=3, label='Max' if i == 0 else '')
    # 绘制均值
    ax1.scatter(i, mean_r, s=150, color=dqn_range_colors[i], marker='o', zorder=4, 
                edgecolors='black', linewidths=2, label='Mean' if i == 0 else '')

ax1.set_xlabel('Environment', fontsize=12, fontweight='bold')
ax1.set_ylabel('Reward', fontsize=12, fontweight='bold')
ax1.set_title('DQN Performance Range (Min, Mean, Max)', fontsize=14, fontweight='bold')
ax1.set_xticks(x_pos)
ax1.set_xticklabels([env.replace('NoFrameskip-', '') for env in all_dqn_envs], 
                     rotation=45, ha='right', fontsize=10)
ax1.legend(fontsize=11)
ax1.grid(axis='y', alpha=0.3)

# PPO范围
x_pos = np.arange(len(ppo_results))
for i, result in enumerate(ppo_results):
    min_r = result['min_reward']
    max_r = result['max_reward']
    mean_r = result['mean_reward']
    
    # 绘制范围线
    ax2.plot([i, i], [min_r, max_r], 'k-', linewidth=3, alpha=0.5)
    # 绘制最小值
    ax2.scatter(i, min_r, s=120, color='red', marker='v', zorder=3, label='Min' if i == 0 else '')
    # 绘制最大值
    ax2.scatter(i, max_r, s=120, color='green', marker='^', zorder=3, label='Max' if i == 0 else '')
    # 绘制均值
    ax2.scatter(i, mean_r, s=180, color=ppo_colors[i], marker='o', zorder=4, 
                edgecolors='black', linewidths=2, label='Mean' if i == 0 else '')

ax2.set_xlabel('Environment', fontsize=12, fontweight='bold')
ax2.set_ylabel('Reward', fontsize=12, fontweight='bold')
ax2.set_title('PPO Performance Range (Min, Mean, Max)', fontsize=14, fontweight='bold')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(ppo_envs, fontsize=12)
ax2.legend(fontsize=11)
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / 'performance_range_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ 已保存: {output_dir / 'performance_range_comparison.png'}")

print("\n" + "=" * 60)
print("✅ 所有图表生成完成！")
print(f"📁 输出目录: {output_dir}")
print("=" * 60)
print("\n生成的图表列表:")
print("  1. dqn_v4_vs_v5_comparison.png - DQN v4 vs v5 性能对比")
print("  2. ppo_mujoco_comparison.png - PPO各环境性能对比")
print("  3. dqn_all_environments.png - DQN所有环境详细对比")
print("  4. complete_performance_overview.png - 所有环境性能总览")
print("  5. dqn_evaluation_distribution.png - DQN评估分布箱线图")
print("  6. ppo_evaluation_distribution.png - PPO评估分布箱线图")
print("  7. dqn_v4_vs_v5_detailed.png - DQN v4 vs v5 详细对比")
print("  8. ppo_episode_by_episode.png - PPO逐episode表现")
print("  9. stability_analysis.png - 稳定性分析")
print(" 10. performance_range_comparison.png - 性能范围对比")
print("=" * 60)
