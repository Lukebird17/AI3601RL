import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from hw3 import CliffWalkingEnv, q_learning, sarsa


def evaluate_epsilon_impact(env, epsilons, episodes=500, alpha=0.5, gamma=1.0, n_runs=5):
    results = {
        'epsilons': epsilons,
        'qlearning': {},
        'sarsa': {}
    }
    
    for algo_name in ['qlearning', 'sarsa']:
        results[algo_name]['avg_rewards'] = []
        results[algo_name]['final_rewards'] = []
        results[algo_name]['convergence_speed'] = []
        results[algo_name]['all_rewards'] = []
        results[algo_name]['std_rewards'] = []
    
    print("\n" + "="*70)
    print("开始评估不同 Epsilon 值的影响")
    print("="*70)
    print(f"配置: episodes={episodes}, alpha={alpha}, gamma={gamma}, runs_per_epsilon={n_runs}")
    print(f"Epsilon 值: {epsilons}")
    print("="*70 + "\n")
    
    for eps in epsilons:
        print(f"正在测试 ε = {eps}...")

        qlearning_rewards_runs = []
        for run in range(n_runs):
            _, rewards, _ = q_learning(env, episodes=episodes, alpha=alpha, 
                                      gamma=gamma, epsilon=eps, track_convergence=False)
            qlearning_rewards_runs.append(rewards)

        sarsa_rewards_runs = []
        for run in range(n_runs):
            _, rewards, _ = sarsa(env, episodes=episodes, alpha=alpha, 
                                 gamma=gamma, epsilon=eps, track_convergence=False)
            sarsa_rewards_runs.append(rewards)
        
        qlearning_avg = np.mean(qlearning_rewards_runs, axis=0)
        sarsa_avg = np.mean(sarsa_rewards_runs, axis=0)
        
        qlearning_std = np.std(qlearning_rewards_runs, axis=0)
        sarsa_std = np.std(sarsa_rewards_runs, axis=0)
        
        results['qlearning']['all_rewards'].append(qlearning_avg)
        results['qlearning']['std_rewards'].append(qlearning_std)
        results['qlearning']['avg_rewards'].append(np.mean(qlearning_avg[-100:]))  
        results['qlearning']['final_rewards'].append(qlearning_avg[-1])
        
        results['sarsa']['all_rewards'].append(sarsa_avg)
        results['sarsa']['std_rewards'].append(sarsa_std)
        results['sarsa']['avg_rewards'].append(np.mean(sarsa_avg[-100:]))
        results['sarsa']['final_rewards'].append(sarsa_avg[-1])
        
        window = 50
        qlearning_smoothed = np.convolve(qlearning_avg, np.ones(window)/window, mode='valid')
        sarsa_smoothed = np.convolve(sarsa_avg, np.ones(window)/window, mode='valid')
        
        target_q = qlearning_smoothed[-1] * 0.9
        target_s = sarsa_smoothed[-1] * 0.9
        
        conv_q = np.argmax(qlearning_smoothed >= target_q) if np.any(qlearning_smoothed >= target_q) else len(qlearning_smoothed)
        conv_s = np.argmax(sarsa_smoothed >= target_s) if np.any(sarsa_smoothed >= target_s) else len(sarsa_smoothed)
        
        results['qlearning']['convergence_speed'].append(conv_q)
        results['sarsa']['convergence_speed'].append(conv_s)
        
        print(f"  ε={eps}: Q-learning avg={results['qlearning']['avg_rewards'][-1]:.2f}, "
              f"Sarsa avg={results['sarsa']['avg_rewards'][-1]:.2f}")
    
    print("\n评估完成！\n")
    return results


def plot_epsilon_comparison(results):
    epsilons = results['epsilons']
    colors = plt.cm.viridis(np.linspace(0, 1, len(epsilons)))
    
    avg_rewards_q = results['qlearning']['avg_rewards']
    avg_rewards_s = results['sarsa']['avg_rewards']
    conv_speed_q = results['qlearning']['convergence_speed']
    conv_speed_s = results['sarsa']['convergence_speed']
    
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    for i, eps in enumerate(epsilons):
        rewards_q = results['qlearning']['all_rewards'][i]
        std_q = results['qlearning']['std_rewards'][i]
        episodes = np.arange(len(rewards_q))
        
        ax1.plot(episodes, rewards_q, color=colors[i], linewidth=2.5, 
                label=f'ε={eps}', alpha=0.85)
        ax1.fill_between(episodes, rewards_q - std_q, rewards_q + std_q, 
                        color=colors[i], alpha=0.15)
    
    ax1.set_xlabel('Episode', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Average Reward', fontsize=13, fontweight='bold')
    ax1.set_title('Q-learning: Learning Curves for Different ε', fontsize=15, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=11, framealpha=0.9)
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    for i, eps in enumerate(epsilons):
        rewards_s = results['sarsa']['all_rewards'][i]
        std_s = results['sarsa']['std_rewards'][i]
        episodes = np.arange(len(rewards_s))
        
        ax2.plot(episodes, rewards_s, color=colors[i], linewidth=2.5, 
                label=f'ε={eps}', alpha=0.85)
        ax2.fill_between(episodes, rewards_s - std_s, rewards_s + std_s, 
                        color=colors[i], alpha=0.15)
    
    ax2.set_xlabel('Episode', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Average Reward', fontsize=13, fontweight='bold')
    ax2.set_title('Sarsa: Learning Curves for Different ε', fontsize=15, fontweight='bold')
    ax2.legend(loc='lower right', fontsize=11, framealpha=0.9)
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig('1_learning_curves_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ 图1已保存")
    
    fig2, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(epsilons))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, avg_rewards_q, width, label='Q-learning', 
                   color='steelblue', alpha=0.85, edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, avg_rewards_s, width, label='Sarsa', 
                   color='coral', alpha=0.85, edgecolor='black', linewidth=1.5)
    
    ax.set_xlabel('Epsilon (ε)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Average Reward (Last 100 Episodes)', fontsize=13, fontweight='bold')
    ax.set_title('Average Performance: Q-learning vs Sarsa', fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{eps}' for eps in epsilons], fontsize=11)
    ax.legend(fontsize=12, loc='lower right')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('2_average_rewards_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ 图2已保存")
    
    fig3, ax = plt.subplots(figsize=(12, 7))
    
    ax.plot(epsilons, conv_speed_q, marker='o', linewidth=3, markersize=10, 
           label='Q-learning', color='steelblue', markeredgecolor='black', markeredgewidth=1.5)
    ax.plot(epsilons, conv_speed_s, marker='s', linewidth=3, markersize=10, 
           label='Sarsa', color='coral', markeredgecolor='black', markeredgewidth=1.5)
    
    ax.set_xlabel('Epsilon (ε)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Convergence Speed (Episodes)', fontsize=13, fontweight='bold')
    ax.set_title('Convergence Speed: Q-learning vs Sarsa', fontsize=15, fontweight='bold')
    ax.legend(fontsize=12, loc='best')
    ax.grid(True, alpha=0.3, linestyle='--')
    
    for i, eps in enumerate(epsilons):
        ax.text(eps, conv_speed_q[i], f'{conv_speed_q[i]}', 
               ha='center', va='bottom', fontsize=9, color='steelblue', fontweight='bold')
        ax.text(eps, conv_speed_s[i], f'{conv_speed_s[i]}', 
               ha='center', va='top', fontsize=9, color='coral', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('3_convergence_speed_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ 图3已保存")
    
    fig4, ax = plt.subplots(figsize=(12, 7))
    
    performance_diff = np.array(avg_rewards_q) - np.array(avg_rewards_s)
    colors_diff = ['forestgreen' if x > 0 else 'crimson' for x in performance_diff]
    
    bars = ax.bar(epsilons, performance_diff, width=0.06, color=colors_diff,
                  alpha=0.8, edgecolor='black', linewidth=1.5)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=2)
    
    ax.set_xlabel('Epsilon (ε)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Performance Difference (Q-learning - Sarsa)', fontsize=13, fontweight='bold')
    ax.set_title('Performance Gap: Q-learning vs Sarsa', fontsize=15, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    for i, (eps, diff) in enumerate(zip(epsilons, performance_diff)):
        ax.text(eps, diff, f'{diff:.2f}', 
               ha='center', va='bottom' if diff > 0 else 'top', 
               fontsize=10, fontweight='bold')
    
    legend_elements = [Patch(facecolor='forestgreen', alpha=0.8, label='Q-learning Better'),
                      Patch(facecolor='crimson', alpha=0.8, label='Sarsa Better')]
    ax.legend(handles=legend_elements, fontsize=11, loc='best')
    
    plt.tight_layout()
    plt.savefig('4_performance_difference.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ 图4已保存")
    
    fig5, ax = plt.subplots(figsize=(12, 7))
    
    min_reward_q = min(avg_rewards_q)  
    max_reward_q = max(avg_rewards_q)  
    min_reward_s = min(avg_rewards_s)
    max_reward_s = max(avg_rewards_s)
    
    max_conv_q = max(conv_speed_q)
    max_conv_s = max(conv_speed_s)
    
    score_q = [0.7 * ((r - min_reward_q) / (max_reward_q - min_reward_q + 0.001)) + 
               0.3 * (1 - c / (max_conv_q + 1))
               for r, c in zip(avg_rewards_q, conv_speed_q)]
    score_s = [0.7 * ((r - min_reward_s) / (max_reward_s - min_reward_s + 0.001)) + 
               0.3 * (1 - c / (max_conv_s + 1))
               for r, c in zip(avg_rewards_s, conv_speed_s)]
    
    x = np.arange(len(epsilons))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, score_q, width, label='Q-learning', 
                  color='steelblue', alpha=0.85, edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, score_s, width, label='Sarsa', 
                  color='coral', alpha=0.85, edgecolor='black', linewidth=1.5)
    
    ax.set_xlabel('Epsilon (ε)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Comprehensive Score', fontsize=13, fontweight='bold')
    ax.set_title('Comprehensive Score (Performance 70% + Speed 30%)', fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{eps}' for eps in epsilons], fontsize=11)
    ax.legend(fontsize=12, loc='best')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_ylim(0, 1.1)
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout(pad=2.0)
    plt.savefig('5_comprehensive_score.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ 图5已保存")


def print_epsilon_summary(results):
    """打印epsilon评测的详细总结"""
    epsilons = results['epsilons']
    
    print("\n" + "="*80)
    print(" "*25 + "EPSILON 评测总结报告")
    print("="*80 + "\n")
    
    print(f"{'Epsilon':<10} {'Q-learning':<35} {'Sarsa':<35}")
    print(f"{'(ε)':<10} {'Avg Reward':<15} {'Conv Speed':<20} {'Avg Reward':<15} {'Conv Speed':<20}")
    print("-" * 80)
    
    for i, eps in enumerate(epsilons):
        q_avg = results['qlearning']['avg_rewards'][i]
        q_conv = results['qlearning']['convergence_speed'][i]
        s_avg = results['sarsa']['avg_rewards'][i]
        s_conv = results['sarsa']['convergence_speed'][i]
        
        print(f"{eps:<10.2f} {q_avg:<15.2f} {q_conv:<20} {s_avg:<15.2f} {s_conv:<20}")
    
    print("-" * 80)
    
    best_q_idx = np.argmax(results['qlearning']['avg_rewards'])
    best_s_idx = np.argmax(results['sarsa']['avg_rewards'])
    
    print(f"\n最佳 Epsilon:")
    print(f"  Q-learning: ε = {epsilons[best_q_idx]} (平均奖励: {results['qlearning']['avg_rewards'][best_q_idx]:.2f})")
    print(f"  Sarsa:      ε = {epsilons[best_s_idx]} (平均奖励: {results['sarsa']['avg_rewards'][best_s_idx]:.2f})")
    
    print(f"\n关键发现:")
    if 0 in epsilons:
        idx_0 = epsilons.index(0)
        print(f"  1. ε=0 (纯贪心): 性能 Q-learning={results['qlearning']['avg_rewards'][idx_0]:.2f}, "
              f"Sarsa={results['sarsa']['avg_rewards'][idx_0]:.2f}")
        print(f"     特点: 完全利用，无探索，可能陷入局部最优")
    
    if 0.1 in epsilons:
        idx_01 = epsilons.index(0.1)
        print(f"  2. ε=0.1 (常用值): 性能 Q-learning={results['qlearning']['avg_rewards'][idx_01]:.2f}, "
              f"Sarsa={results['sarsa']['avg_rewards'][idx_01]:.2f}")
        print(f"     特点: 90%利用 + 10%探索，平衡良好")
    
    print(f"  3. 总体趋势: 随着ε增加，探索更充分，但短期性能可能下降")
    print(f"  4. Q-learning vs Sarsa: Q-learning倾向于更激进的策略，Sarsa更保守安全")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    env = CliffWalkingEnv(rows=4, cols=12)
    
    print("="*70)
    print(" "*15 + "Epsilon (ε) 影响评测实验")
    print("="*70)
    
    epsilons = [0.0, 0.1, 0.2, 0.3, 0.5]
    
    print(f"将测试以下epsilon值: {epsilons}")
    print(f"每个epsilon值运行 5 次取平均，共 {len(epsilons) * 5 * 2} 次训练")
    
    results = evaluate_epsilon_impact(
        env, 
        epsilons=epsilons, 
        episodes=500, 
        alpha=0.5, 
        gamma=1.0, 
        n_runs=5
    )
    
    print_epsilon_summary(results)

    print("正在生成可视化图表...")
    plot_epsilon_comparison(results)

