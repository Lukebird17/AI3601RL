"""
可视化工具
用于绘制训练曲线、性能对比等
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from matplotlib.font_manager import FontProperties

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")


def plot_training_curve(rewards, losses, save_path, title="训练曲线"):
    """绘制训练曲线"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # 绘制奖励曲线
    ax1.plot(rewards, alpha=0.6, label='Episode Reward')
    if len(rewards) > 10:
        # 计算移动平均
        window_size = min(100, len(rewards) // 10)
        moving_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
        ax1.plot(range(window_size-1, len(rewards)), moving_avg, 
                linewidth=2, label=f'Moving Average ({window_size})')
    
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.set_title(f'{title} - Episode Rewards')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 绘制损失曲线
    if len(losses) > 0:
        ax2.plot(losses, alpha=0.6, color='orange', label='Loss')
        if len(losses) > 100:
            window_size = min(100, len(losses) // 10)
            moving_avg_loss = np.convolve(losses, np.ones(window_size)/window_size, mode='valid')
            ax2.plot(range(window_size-1, len(losses)), moving_avg_loss,
                    linewidth=2, color='red', label=f'Moving Average ({window_size})')
    
    ax2.set_xlabel('Update Step')
    ax2.set_ylabel('Loss')
    ax2.set_title(f'{title} - Training Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"训练曲线已保存到: {save_path}")


def plot_evaluation_results(eval_rewards, save_path, title="评估结果"):
    """绘制评估结果"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    episodes = range(1, len(eval_rewards) + 1)
    ax.plot(episodes, eval_rewards, marker='o', linewidth=2, markersize=8)
    ax.axhline(y=np.mean(eval_rewards), color='r', linestyle='--', 
              label=f'Average: {np.mean(eval_rewards):.2f}')
    
    ax.set_xlabel('Evaluation Episode')
    ax.set_ylabel('Total Reward')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 添加统计信息
    stats_text = f'Mean: {np.mean(eval_rewards):.2f}\n'
    stats_text += f'Std: {np.std(eval_rewards):.2f}\n'
    stats_text += f'Max: {np.max(eval_rewards):.2f}\n'
    stats_text += f'Min: {np.min(eval_rewards):.2f}'
    
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
           verticalalignment='top', bbox=dict(boxstyle='round', 
           facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"评估结果已保存到: {save_path}")


def plot_comparison(results_dict, save_path, title="算法对比"):
    """对比多个算法的性能"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. 训练曲线对比
    ax1 = axes[0, 0]
    for name, data in results_dict.items():
        rewards = data['rewards']
        if len(rewards) > 10:
            window_size = min(100, len(rewards) // 10)
            moving_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
            ax1.plot(range(window_size-1, len(rewards)), moving_avg, 
                    linewidth=2, label=name)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Average Reward')
    ax1.set_title('Training Curve Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 最终性能对比
    ax2 = axes[0, 1]
    names = list(results_dict.keys())
    final_rewards = [np.mean(data['rewards'][-100:]) for data in results_dict.values()]
    colors = sns.color_palette("husl", len(names))
    bars = ax2.bar(names, final_rewards, color=colors, alpha=0.7)
    ax2.set_ylabel('Average Reward (Last 100 Episodes)')
    ax2.set_title('Final Performance Comparison')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 在柱状图上添加数值
    for bar, reward in zip(bars, final_rewards):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{reward:.1f}', ha='center', va='bottom')
    
    # 3. 收敛速度对比
    ax3 = axes[1, 0]
    for name, data in results_dict.items():
        rewards = data['rewards']
        # 计算累积最大奖励
        cummax = np.maximum.accumulate(
            [np.mean(rewards[max(0, i-100):i+1]) for i in range(len(rewards))]
        )
        ax3.plot(cummax, linewidth=2, label=name)
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Best Average Reward So Far')
    ax3.set_title('Convergence Speed')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 统计信息对比
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    stats_text = "Performance Statistics:\n\n"
    for name, data in results_dict.items():
        rewards = data['rewards']
        stats_text += f"{name}:\n"
        stats_text += f"  Mean: {np.mean(rewards):.2f}\n"
        stats_text += f"  Std: {np.std(rewards):.2f}\n"
        stats_text += f"  Max: {np.max(rewards):.2f}\n"
        stats_text += f"  Final 100: {np.mean(rewards[-100:]):.2f}\n\n"
    
    ax4.text(0.1, 0.9, stats_text, transform=ax4.transAxes,
            verticalalignment='top', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle(title, fontsize=16, y=0.995)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"对比结果已保存到: {save_path}")


def save_gif(frames, save_path, fps=30):
    """保存GIF动画"""
    import imageio
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    imageio.mimsave(save_path, frames, fps=fps)
    print(f"GIF已保存到: {save_path}")

