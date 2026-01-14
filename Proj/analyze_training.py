"""
训练记录分析工具
用于分析和可视化训练记录
"""
import os
import json
import csv
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from datetime import datetime


def parse_log_file(log_path):
    """Parse training data from LOG file"""
    import re
    
    data = {
        'episode': [],
        'reward': [],
        'length': [],
        'loss': [],
        'epsilon': []
    }
    
    # Regular expression to match Episode lines
    # Format: [timestamp] Episode N: Reward=X.XX, Length=XXX, Loss=X.XXXX, Epsilon=X.XXXX
    episode_pattern = re.compile(r'Episode (\d+): Reward=([\d.]+), Length=(\d+), Loss=([\d.]+), Epsilon=([\d.]+)')
    
    with open(log_path, 'r') as f:
        for line in f:
            match = episode_pattern.search(line)
            if match:
                episode, reward, length, loss, epsilon = match.groups()
                data['episode'].append(int(episode))
                data['reward'].append(float(reward))
                data['length'].append(int(length))
                data['loss'].append(float(loss))
                data['epsilon'].append(float(epsilon))
    
    # Calculate moving averages
    rewards = np.array(data['reward'])
    data['avg_reward_10'] = []
    data['avg_reward_100'] = []
    
    for i in range(len(rewards)):
        if i >= 9:
            data['avg_reward_10'].append(np.mean(rewards[i-9:i+1]))
        else:
            data['avg_reward_10'].append(rewards[i])
        
        if i >= 99:
            data['avg_reward_100'].append(np.mean(rewards[i-99:i+1]))
        else:
            data['avg_reward_100'].append(rewards[i])
    
    # Add elapsed_time (estimated)
    data['elapsed_time'] = list(range(len(data['episode'])))
    
    return data


def load_training_data(log_dir, exp_prefix):
    """Load training data (supports both CSV and LOG formats)
    
    Args:
        log_dir: Log directory path
        exp_prefix: Experiment name prefix. Can be:
            - Full prefix: "DQN_BreakoutNoFrameskip-v4" or "PPO_Hopper-v4"
            - Environment name only: "BreakoutNoFrameskip-v4" or "Hopper-v4"
            (Will automatically try DQN_ and PPO_ prefixes)
    """
    # 首先尝试直接查找完整的文件夹名
    task_folder = os.path.join(log_dir, exp_prefix)
    if os.path.isdir(task_folder):
        print(f"找到任务文件夹: {task_folder}")
        return load_training_data_from_task_folder(task_folder, exp_prefix)
    
    # 如果没有找到，尝试添加算法前缀
    if not exp_prefix.startswith('DQN_') and not exp_prefix.startswith('PPO_'):
        # 尝试DQN前缀
        dqn_folder = os.path.join(log_dir, f"DQN_{exp_prefix}")
        if os.path.isdir(dqn_folder):
            print(f"找到任务文件夹: {dqn_folder}")
            return load_training_data_from_task_folder(dqn_folder, f"DQN_{exp_prefix}")
        
        # 尝试PPO前缀
        ppo_folder = os.path.join(log_dir, f"PPO_{exp_prefix}")
        if os.path.isdir(ppo_folder):
            print(f"找到任务文件夹: {ppo_folder}")
            return load_training_data_from_task_folder(ppo_folder, f"PPO_{exp_prefix}")
    
    # 否则尝试在所有task文件夹中搜索匹配的实验
    matching_tasks = []
    if os.path.isdir(log_dir):
        for item in os.listdir(log_dir):
            item_path = os.path.join(log_dir, item)
            if os.path.isdir(item_path):
                # 检查这个文件夹是否包含匹配的训练文件
                files = os.listdir(item_path)
                matching_files = [f for f in files if f.startswith(exp_prefix) and f.endswith('_training.csv')]
                
                # 如果没有直接匹配，尝试添加DQN_或PPO_前缀
                if not matching_files:
                    if not exp_prefix.startswith('DQN_') and not exp_prefix.startswith('PPO_'):
                        dqn_prefix = f"DQN_{exp_prefix}"
                        ppo_prefix = f"PPO_{exp_prefix}"
                        matching_files = [f for f in files if 
                                        (f.startswith(dqn_prefix) or f.startswith(ppo_prefix)) 
                                        and f.endswith('_training.csv')]
                
                if matching_files:
                    matching_tasks.append((item_path, item, matching_files))
    
    if not matching_tasks:
        # 回退到原有的查找逻辑（向后兼容）
        return load_training_data_legacy(log_dir, exp_prefix)
    
    # 如果找到多个任务，让用户选择或使用最新的
    if len(matching_tasks) > 1:
        print(f"\n找到 {len(matching_tasks)} 个匹配的任务:")
        for i, (path, name, files) in enumerate(matching_tasks):
            print(f"  {i+1}. {name} ({len(files)} 个训练文件)")
        print(f"\n使用最新的任务: {matching_tasks[-1][1]}")
    
    # 使用最新的任务（按文件夹名称排序，最后一个是最新的）
    task_path, task_name, _ = matching_tasks[-1]
    return load_training_data_from_task_folder(task_path, exp_prefix)


def load_training_data_from_task_folder(task_folder, exp_prefix):
    """从任务文件夹中加载所有训练数据并合并"""
    files = os.listdir(task_folder)
    
    # 查找所有训练CSV文件（包括session开头的）
    matching_csv = [f for f in files if f.endswith('_training.csv')]
    
    if not matching_csv:
        print(f"错误: 在 {task_folder} 中没有找到训练CSV文件")
        return None
    
    # 加载并合并所有CSV文件
    print(f"在任务文件夹中找到 {len(matching_csv)} 个训练文件，合并中...")
    
    all_records = []
    for csv_file in sorted(matching_csv):
        csv_path = os.path.join(task_folder, csv_file)
        print(f"  加载: {csv_file}")
        
        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Convert to float/int as needed
                record = {}
                for key, value in row.items():
                    if value and value.strip():
                        try:
                            if key == 'episode':
                                record[key] = int(float(value))
                            else:
                                record[key] = float(value)
                        except (ValueError, TypeError):
                            record[key] = 0
                    else:
                        record[key] = 0
                all_records.append(record)
    
    if not all_records:
        print("警告: CSV文件中没有找到记录")
        return None
    
    # 按episode排序并去重（保留最新的）
    seen_episodes = {}
    for record in all_records:
        ep = record.get('episode', 0)
        seen_episodes[ep] = record  # 后面的会覆盖前面的
    
    # 转换为排序列表
    all_records = sorted(seen_episodes.values(), key=lambda x: x.get('episode', 0))
    
    # 提取数据
    data = {
        'episode': [r.get('episode', 0) for r in all_records],
        'reward': [r.get('reward', 0) for r in all_records],
        'length': [r.get('length', 0) for r in all_records],
        'loss': [r.get('loss', 0) for r in all_records],
        'epsilon': [r.get('epsilon', 0) for r in all_records],
        'elapsed_time': [r.get('elapsed_time', 0) for r in all_records],
    }
    
    # 重新计算移动平均
    rewards = np.array(data['reward'])
    data['avg_reward_10'] = []
    data['avg_reward_100'] = []
    
    for i in range(len(rewards)):
        if i >= 9:
            data['avg_reward_10'].append(np.mean(rewards[i-9:i+1]))
        else:
            data['avg_reward_10'].append(np.mean(rewards[:i+1]) if i > 0 else rewards[i])
        
        if i >= 99:
            data['avg_reward_100'].append(np.mean(rewards[i-99:i+1]))
        else:
            data['avg_reward_100'].append(np.mean(rewards[:i+1]) if i > 0 else rewards[i])
    
    print(f"✓ 合并了 {len(all_records)} 条记录（来自 {len(matching_csv)} 个文件）")
    print(f"  Episode 范围: {min(data['episode'])} - {max(data['episode'])}")
    
    # 尝试加载metrics
    metrics = None
    latest_csv = sorted(matching_csv)[-1]
    json_path = os.path.join(task_folder, latest_csv.replace('_training.csv', '_metrics.json'))
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            metrics = json.load(f)
    
    # 输出图片保存到任务文件夹
    output_path = os.path.join(task_folder, 'training_analysis.png')
    
    return data, metrics, output_path


def load_training_data_legacy(log_dir, exp_prefix):
    """向后兼容的数据加载函数（用于没有task_id文件夹的旧格式）"""
    files = os.listdir(log_dir)
    
    # Try direct match first
    matching_csv = [f for f in files if f.startswith(exp_prefix) and f.endswith('_training.csv')]
    matching_log = [f for f in files if f.startswith(exp_prefix) and f.endswith('.log')]
def load_training_data_legacy(log_dir, exp_prefix):
    """向后兼容的数据加载函数（用于没有task_id文件夹的旧格式）"""
    files = os.listdir(log_dir)
    
    # Try direct match first
    matching_csv = [f for f in files if f.startswith(exp_prefix) and f.endswith('_training.csv')]
    matching_log = [f for f in files if f.startswith(exp_prefix) and f.endswith('.log')]
    
    # If not found and exp_prefix doesn't start with DQN_ or PPO_, try adding prefixes
    if not matching_csv and not matching_log:
        if not exp_prefix.startswith('DQN_') and not exp_prefix.startswith('PPO_'):
            # Try with DQN_ prefix
            dqn_prefix = f"DQN_{exp_prefix}"
            matching_csv = [f for f in files if f.startswith(dqn_prefix) and f.endswith('_training.csv')]
            matching_log = [f for f in files if f.startswith(dqn_prefix) and f.endswith('.log')]
            
            # If still not found, try PPO_ prefix
            if not matching_csv and not matching_log:
                ppo_prefix = f"PPO_{exp_prefix}"
                matching_csv = [f for f in files if f.startswith(ppo_prefix) and f.endswith('_training.csv')]
                matching_log = [f for f in files if f.startswith(ppo_prefix) and f.endswith('.log')]
    
    # Process CSV files (new format)
    if matching_csv:
        # Load and merge all matching CSV files (for resume training)
        print(f"Found {len(matching_csv)} training file(s), merging...")
        
        # Load records from each file, keeping track of which file they came from
        file_records = []
        for csv_file in sorted(matching_csv):
            csv_path = os.path.join(log_dir, csv_file)
            print(f"  Loading: {csv_file}")
            
            file_episodes = []
            with open(csv_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Convert to float/int as needed
                    record = {}
                    for key, value in row.items():
                        if value and value.strip():
                            try:
                                if key == 'episode':
                                    record[key] = int(float(value))
                                else:
                                    record[key] = float(value)
                            except (ValueError, TypeError):
                                record[key] = 0
                        else:
                            record[key] = 0
                    file_episodes.append(record)
            
            file_records.append((csv_file, file_episodes))
        
        if not file_records or not any(records for _, records in file_records):
            print("Warning: No records found in CSV files")
            return None
        
        # Merge records: for overlapping episodes, keep the one from the newer file
        # Files are already sorted by name (which includes timestamp), so later files are newer
        seen_episodes = {}
        total_records = 0
        
        for csv_file, records in file_records:
            for record in records:
                ep = record.get('episode', 0)
                if ep not in seen_episodes:
                    seen_episodes[ep] = record
                else:
                    # Overwrite with newer file's record (resume training should use latest)
                    seen_episodes[ep] = record
                total_records += 1
        
        # Convert to sorted list
        all_records = sorted(seen_episodes.values(), key=lambda x: x.get('episode', 0))
        
        if len(all_records) < total_records:
            print(f"  Removed {total_records - len(all_records)} duplicate episode(s) (kept latest)")
        
        # Extract data
        data = {
            'episode': [r.get('episode', 0) for r in all_records],
            'reward': [r.get('reward', 0) for r in all_records],
            'length': [r.get('length', 0) for r in all_records],
            'loss': [r.get('loss', 0) for r in all_records],
            'epsilon': [r.get('epsilon', 0) for r in all_records],
            'elapsed_time': [r.get('elapsed_time', 0) for r in all_records],
        }
        
        # Recalculate moving averages for merged data
        rewards = np.array(data['reward'])
        data['avg_reward_10'] = []
        data['avg_reward_100'] = []
        
        for i in range(len(rewards)):
            if i >= 9:
                data['avg_reward_10'].append(np.mean(rewards[i-9:i+1]))
            else:
                data['avg_reward_10'].append(np.mean(rewards[:i+1]) if i > 0 else rewards[i])
            
            if i >= 99:
                data['avg_reward_100'].append(np.mean(rewards[i-99:i+1]))
            else:
                data['avg_reward_100'].append(np.mean(rewards[:i+1]) if i > 0 else rewards[i])
        
        print(f"✓ Merged {len(all_records)} records from {len(matching_csv)} file(s)")
        print(f"  Episode range: {min(data['episode'])} - {max(data['episode'])}")
        
        # Try to load JSON metrics from the latest file
        latest_file = sorted(matching_csv)[-1]
        latest_csv_path = os.path.join(log_dir, latest_file)
        json_path = latest_csv_path.replace('_training.csv', '_metrics.json')
        metrics = None
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                metrics = json.load(f)
        
        return data, metrics, latest_csv_path
    
    # If CSV not found, try to parse from LOG file (old format)
    if matching_log:
        latest_log = sorted(matching_log)[-1]
        log_path = os.path.join(log_dir, latest_log)
        
        print(f"Loading training data (LOG format): {log_path}")
        print("Note: This is an old format training record, some statistics may be incomplete")
        
        data = parse_log_file(log_path)
        metrics = None
        
        return data, metrics, log_path
    
    # Not found - provide helpful error message
    print(f"Error: No training files matching '{exp_prefix}' found in {log_dir}")
    print(f"  Looking for file types: *_training.csv or *.log")
    
    # List available files to help user
    available_files = [f for f in files if f.endswith('_training.csv') or f.endswith('.log')]
    if available_files:
        print(f"\n  Available training files ({len(available_files)} found):")
        # Group by environment name
        env_files = {}
        for f in sorted(available_files):
            # Extract environment name (remove algorithm prefix and timestamp)
            parts = f.replace('_training.csv', '').replace('.log', '').split('_')
            if len(parts) >= 2:
                env_name = '_'.join(parts[1:-1]) if len(parts) > 2 else parts[1]
                if env_name not in env_files:
                    env_files[env_name] = []
                env_files[env_name].append(f)
        
        for env_name in sorted(env_files.keys())[:10]:  # Show first 10
            files_list = env_files[env_name]
            print(f"    - {env_name}: {len(files_list)} file(s)")
            if len(files_list) == 1:
                print(f"        {files_list[0]}")
        
        print(f"\n  Tip: Use --exp_name with full prefix (e.g., DQN_BreakoutNoFrameskip-v4)")
        print(f"       Or use environment name only (e.g., BreakoutNoFrameskip-v4)")
    
    return None


def plot_training_curves(data, metrics, output_path):
    """Plot comprehensive training analysis with multiple figures"""
    import os
    
    # 创建输出目录（用于保存多张图）
    output_dir = os.path.dirname(output_path)
    base_name = os.path.splitext(os.path.basename(output_path))[0]
    
    # 1. 基础训练曲线（原有的2x2图）
    plot_basic_curves(data, output_path)
    
    # 2. 详细奖励分析
    reward_path = os.path.join(output_dir, f"{base_name}_reward_analysis.png")
    plot_reward_analysis(data, reward_path)
    
    # 3. 学习进度分析
    progress_path = os.path.join(output_dir, f"{base_name}_learning_progress.png")
    plot_learning_progress(data, progress_path)
    
    # 4. 稳定性和波动性分析
    stability_path = os.path.join(output_dir, f"{base_name}_stability.png")
    plot_stability_analysis(data, stability_path)
    
    # 5. 综合报告图
    summary_path = os.path.join(output_dir, f"{base_name}_summary.png")
    plot_comprehensive_summary(data, metrics, summary_path)
    
    print(f"\n📊 可视化分析完成，已生成以下图表:")
    print(f"  1. 基础训练曲线: {output_path}")
    print(f"  2. 奖励详细分析: {reward_path}")
    print(f"  3. 学习进度分析: {progress_path}")
    print(f"  4. 稳定性分析: {stability_path}")
    print(f"  5. 综合报告: {summary_path}")


def plot_basic_curves(data, output_path):
    """绘制基础训练曲线（原有的2x2图）"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training Curves - Overview', fontsize=16, fontweight='bold')
    
    episodes = data['episode']
    
    # 1. Reward curve
    ax1 = axes[0, 0]
    ax1.plot(episodes, data['reward'], alpha=0.3, label='Episode Reward', color='blue')
    ax1.plot(episodes, data['avg_reward_10'], alpha=0.7, label='Avg 10 Episodes', color='orange', linewidth=2)
    if len(data['avg_reward_100']) > 0 and data['avg_reward_100'][-1] > 0:
        ax1.plot(episodes, data['avg_reward_100'], label='Avg 100 Episodes', color='red', linewidth=2)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.set_title('Training Reward')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Episode length
    ax2 = axes[0, 1]
    ax2.plot(episodes, data['length'], alpha=0.5, color='green')
    if len(data['length']) >= 10:
        ma_length = np.convolve(data['length'], np.ones(10)/10, mode='valid')
        ax2.plot(episodes[9:], ma_length, color='darkgreen', linewidth=2, label='MA 10')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Episode Length')
    ax2.set_title('Episode Length')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Loss curve
    ax3 = axes[1, 0]
    if len(data['loss']) > 0 and any(l != 0 for l in data['loss']):
        ax3.plot(episodes, data['loss'], alpha=0.5, color='purple')
        if len(data['loss']) >= 10:
            ma_loss = np.convolve(data['loss'], np.ones(10)/10, mode='valid')
            ax3.plot(episodes[9:], ma_loss, color='darkviolet', linewidth=2, label='MA 10')
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Loss')
        ax3.set_title('Training Loss')
        ax3.legend()
    else:
        ax3.text(0.5, 0.5, 'No Loss Data', ha='center', va='center', transform=ax3.transAxes)
    ax3.grid(True, alpha=0.3)
    
    # 4. Epsilon or Time
    ax4 = axes[1, 1]
    if len(data['epsilon']) > 0 and any(e != 0 for e in data['epsilon']):
        ax4.plot(episodes, data['epsilon'], color='brown', linewidth=2)
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Epsilon')
        ax4.set_title('Exploration Rate (Epsilon)')
        ax4.grid(True, alpha=0.3)
    else:
        if len(data['elapsed_time']) > 0:
            ax4.plot(episodes, np.array(data['elapsed_time']) / 3600, color='teal', linewidth=2)
            ax4.set_xlabel('Episode')
            ax4.set_ylabel('Time (hours)')
            ax4.set_title('Training Time')
            ax4.grid(True, alpha=0.3)
        else:
            ax4.text(0.5, 0.5, 'No Epsilon Data', ha='center', va='center', transform=ax4.transAxes)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_reward_analysis(data, output_path):
    """绘制详细的奖励分析图"""
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('Reward Analysis - Detailed View', fontsize=16, fontweight='bold')
    
    rewards = np.array(data['reward'])
    episodes = np.array(data['episode'])
    
    # 1. 奖励分布直方图
    ax1 = plt.subplot(2, 3, 1)
    ax1.hist(rewards, bins=50, alpha=0.7, color='blue', edgecolor='black')
    ax1.axvline(np.mean(rewards), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(rewards):.2f}')
    ax1.axvline(np.median(rewards), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(rewards):.2f}')
    ax1.set_xlabel('Reward')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Reward Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 箱线图（分段显示）
    ax2 = plt.subplot(2, 3, 2)
    n_segments = min(10, len(rewards) // 100 + 1)
    segment_size = len(rewards) // n_segments
    segments_data = []
    segments_labels = []
    for i in range(n_segments):
        start_idx = i * segment_size
        end_idx = (i + 1) * segment_size if i < n_segments - 1 else len(rewards)
        segments_data.append(rewards[start_idx:end_idx])
        segments_labels.append(f'{episodes[start_idx]}-{episodes[end_idx-1]}')
    
    bp = ax2.boxplot(segments_data, labels=segments_labels, patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
    ax2.set_xlabel('Episode Range')
    ax2.set_ylabel('Reward')
    ax2.set_title('Reward Distribution Over Time')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)
    
    # 3. 奖励趋势（多种平滑）
    ax3 = plt.subplot(2, 3, 3)
    ax3.plot(episodes, rewards, alpha=0.2, label='Raw', color='gray')
    ax3.plot(episodes, data['avg_reward_10'], alpha=0.7, label='MA 10', color='orange', linewidth=1.5)
    if len(data['avg_reward_100']) > 0:
        ax3.plot(episodes, data['avg_reward_100'], label='MA 100', color='red', linewidth=2)
    # 添加趋势线
    if len(episodes) > 10:
        z = np.polyfit(episodes, rewards, 2)
        p = np.poly1d(z)
        ax3.plot(episodes, p(episodes), '--', label='Trend', color='purple', linewidth=2)
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Reward')
    ax3.set_title('Reward Trend with Multiple Smoothing')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 奖励变化率
    ax4 = plt.subplot(2, 3, 4)
    if len(rewards) > 1:
        reward_diff = np.diff(data['avg_reward_10'])
        ax4.plot(episodes[1:len(reward_diff)+1], reward_diff, alpha=0.6, color='green')
        ax4.axhline(0, color='red', linestyle='--', linewidth=1)
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Reward Change')
        ax4.set_title('Learning Rate (Reward Change per Episode)')
        ax4.grid(True, alpha=0.3)
    
    # 5. 累积奖励
    ax5 = plt.subplot(2, 3, 5)
    cumsum_reward = np.cumsum(rewards)
    ax5.plot(episodes, cumsum_reward, color='purple', linewidth=2)
    ax5.set_xlabel('Episode')
    ax5.set_ylabel('Cumulative Reward')
    ax5.set_title('Cumulative Reward Over Training')
    ax5.grid(True, alpha=0.3)
    
    # 6. 最大/最小奖励趋势
    ax6 = plt.subplot(2, 3, 6)
    window = 100
    if len(rewards) >= window:
        max_rewards = [np.max(rewards[max(0, i-window):i+1]) for i in range(len(rewards))]
        min_rewards = [np.min(rewards[max(0, i-window):i+1]) for i in range(len(rewards))]
        ax6.plot(episodes, max_rewards, label=f'Max (window={window})', color='green', linewidth=1.5)
        ax6.plot(episodes, min_rewards, label=f'Min (window={window})', color='red', linewidth=1.5)
        ax6.fill_between(episodes, min_rewards, max_rewards, alpha=0.2, color='blue')
        ax6.legend()
    ax6.set_xlabel('Episode')
    ax6.set_ylabel('Reward')
    ax6.set_title(f'Reward Range (Rolling Window={window})')
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_learning_progress(data, output_path):
    """绘制学习进度分析图"""
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('Learning Progress Analysis', fontsize=16, fontweight='bold')
    
    rewards = np.array(data['reward'])
    episodes = np.array(data['episode'])
    
    # 将训练分为几个阶段
    n_phases = 5
    phase_size = len(rewards) // n_phases
    
    # 1. 各阶段奖励对比
    ax1 = plt.subplot(2, 3, 1)
    phase_means = []
    phase_stds = []
    phase_labels = []
    for i in range(n_phases):
        start = i * phase_size
        end = (i + 1) * phase_size if i < n_phases - 1 else len(rewards)
        phase_rewards = rewards[start:end]
        phase_means.append(np.mean(phase_rewards))
        phase_stds.append(np.std(phase_rewards))
        phase_labels.append(f'Phase {i+1}\n({episodes[start]}-{episodes[end-1]})')
    
    bars = ax1.bar(range(n_phases), phase_means, yerr=phase_stds, capsize=5, 
                   color=['lightcoral', 'lightsalmon', 'lightgreen', 'lightblue', 'plum'])
    ax1.set_xlabel('Training Phase')
    ax1.set_ylabel('Mean Reward')
    ax1.set_title('Performance by Training Phase')
    ax1.set_xticks(range(n_phases))
    ax1.set_xticklabels(phase_labels, fontsize=8)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for i, (mean, std) in enumerate(zip(phase_means, phase_stds)):
        ax1.text(i, mean + std + 0.5, f'{mean:.1f}', ha='center', fontsize=9)
    
    # 2. 进步速度（每1000 episodes的提升）
    ax2 = plt.subplot(2, 3, 2)
    window = min(1000, len(rewards) // 5)
    if len(rewards) > window:
        improvements = []
        improvement_episodes = []
        for i in range(window, len(rewards), window // 2):
            before = np.mean(rewards[i-window:i])
            after = np.mean(rewards[i:min(i+window, len(rewards))])
            improvements.append(after - before)
            improvement_episodes.append(episodes[i])
        
        colors = ['green' if imp > 0 else 'red' for imp in improvements]
        ax2.bar(range(len(improvements)), improvements, color=colors, alpha=0.7)
        ax2.axhline(0, color='black', linestyle='-', linewidth=1)
        ax2.set_xlabel(f'Measurement Point (every {window//2} eps)')
        ax2.set_ylabel('Improvement')
        ax2.set_title(f'Learning Improvement (window={window})')
        ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. 达到里程碑所需episodes
    ax3 = plt.subplot(2, 3, 3)
    milestones = [0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    max_reward = np.max(rewards)
    milestone_episodes = []
    milestone_labels = []
    
    for milestone in milestones:
        target = max_reward * milestone
        idx = np.where(data['avg_reward_100'] >= target)[0]
        if len(idx) > 0:
            milestone_episodes.append(episodes[idx[0]])
            milestone_labels.append(f'{int(milestone*100)}%')
        else:
            milestone_episodes.append(np.nan)
            milestone_labels.append(f'{int(milestone*100)}%')
    
    valid_milestones = [m for m, e in zip(milestone_labels, milestone_episodes) if not np.isnan(e)]
    valid_episodes = [e for e in milestone_episodes if not np.isnan(e)]
    
    if valid_episodes:
        ax3.plot(range(len(valid_episodes)), valid_episodes, marker='o', markersize=8, linewidth=2, color='purple')
        ax3.set_xticks(range(len(valid_episodes)))
        ax3.set_xticklabels(valid_milestones)
        ax3.set_xlabel('Performance Milestone')
        ax3.set_ylabel('Episode')
        ax3.set_title('Episodes to Reach Milestones')
        ax3.grid(True, alpha=0.3)
        
        # 添加数值标签
        for i, ep in enumerate(valid_episodes):
            ax3.text(i, ep, f'{int(ep)}', ha='center', va='bottom', fontsize=9)
    
    # 4. 学习曲线（log scale）
    ax4 = plt.subplot(2, 3, 4)
    ax4.plot(episodes, data['avg_reward_100'], linewidth=2, color='red', label='MA 100')
    ax4.set_xlabel('Episode (log scale)')
    ax4.set_ylabel('Reward')
    ax4.set_xscale('log')
    ax4.set_title('Learning Curve (Log Scale)')
    ax4.legend()
    ax4.grid(True, alpha=0.3, which='both')
    
    # 5. 前后期对比
    ax5 = plt.subplot(2, 3, 5)
    early_phase = rewards[:len(rewards)//3]
    late_phase = rewards[-len(rewards)//3:]
    
    data_to_plot = [early_phase, late_phase]
    bp = ax5.boxplot(data_to_plot, labels=['Early\n(First 1/3)', 'Late\n(Last 1/3)'], patch_artist=True)
    bp['boxes'][0].set_facecolor('lightcoral')
    bp['boxes'][1].set_facecolor('lightgreen')
    ax5.set_ylabel('Reward')
    ax5.set_title('Early vs Late Training Performance')
    ax5.grid(True, alpha=0.3, axis='y')
    
    # 添加统计信息
    ax5.text(1, np.median(early_phase), f'Median: {np.median(early_phase):.1f}', 
             ha='center', va='bottom', fontsize=9)
    ax5.text(2, np.median(late_phase), f'Median: {np.median(late_phase):.1f}', 
             ha='center', va='bottom', fontsize=9)
    
    # 6. 效率分析（每小时的进步）
    ax6 = plt.subplot(2, 3, 6)
    if len(data['elapsed_time']) > 0 and data['elapsed_time'][-1] > 0:
        time_hours = np.array(data['elapsed_time']) / 3600
        # 计算每小时的奖励增长
        if len(time_hours) > 10:
            reward_per_hour = []
            time_points = []
            window_hours = 0.5  # 0.5小时窗口
            
            for i in range(len(time_hours)):
                if time_hours[i] >= window_hours:
                    # 找到window_hours之前的位置
                    past_idx = np.where(time_hours <= time_hours[i] - window_hours)[0]
                    if len(past_idx) > 0:
                        past_idx = past_idx[-1]
                        reward_gain = data['avg_reward_10'][i] - data['avg_reward_10'][past_idx]
                        time_diff = time_hours[i] - time_hours[past_idx]
                        if time_diff > 0:
                            reward_per_hour.append(reward_gain / time_diff)
                            time_points.append(time_hours[i])
            
            if reward_per_hour:
                ax6.plot(time_points, reward_per_hour, linewidth=2, color='teal')
                ax6.set_xlabel('Training Time (hours)')
                ax6.set_ylabel('Reward Gain per Hour')
                ax6.set_title('Training Efficiency Over Time')
                ax6.grid(True, alpha=0.3)
                ax6.axhline(0, color='red', linestyle='--', linewidth=1)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_stability_analysis(data, output_path):
    """绘制稳定性和波动性分析图"""
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('Training Stability Analysis', fontsize=16, fontweight='bold')
    
    rewards = np.array(data['reward'])
    episodes = np.array(data['episode'])
    
    # 1. 滚动标准差
    ax1 = plt.subplot(2, 3, 1)
    window = min(100, len(rewards) // 10)
    if len(rewards) > window:
        rolling_std = [np.std(rewards[max(0, i-window):i+1]) for i in range(len(rewards))]
        ax1.plot(episodes, rolling_std, linewidth=2, color='orange')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Standard Deviation')
        ax1.set_title(f'Reward Volatility (Rolling Window={window})')
        ax1.grid(True, alpha=0.3)
    
    # 2. 变异系数 (CV = std/mean)
    ax2 = plt.subplot(2, 3, 2)
    if len(rewards) > window:
        cv = []
        for i in range(len(rewards)):
            window_data = rewards[max(0, i-window):i+1]
            mean_val = np.mean(window_data)
            if mean_val != 0:
                cv.append(np.std(window_data) / abs(mean_val))
            else:
                cv.append(0)
        ax2.plot(episodes, cv, linewidth=2, color='purple')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Coefficient of Variation')
        ax2.set_title('Relative Variability (CV)')
        ax2.grid(True, alpha=0.3)
    
    # 3. 奖励范围（max-min）
    ax3 = plt.subplot(2, 3, 3)
    if len(rewards) > window:
        reward_range = []
        for i in range(len(rewards)):
            window_data = rewards[max(0, i-window):i+1]
            reward_range.append(np.max(window_data) - np.min(window_data))
        ax3.plot(episodes, reward_range, linewidth=2, color='green')
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Reward Range')
        ax3.set_title(f'Reward Range (Max-Min, window={window})')
        ax3.grid(True, alpha=0.3)
    
    # 4. 连续下降/上升分析
    ax4 = plt.subplot(2, 3, 4)
    smooth_rewards = data['avg_reward_10']
    consecutive_ups = []
    consecutive_downs = []
    current_streak = 0
    last_reward = smooth_rewards[0]
    
    for reward in smooth_rewards[1:]:
        if reward > last_reward:
            if current_streak >= 0:
                current_streak += 1
            else:
                current_streak = 1
        elif reward < last_reward:
            if current_streak <= 0:
                current_streak -= 1
            else:
                current_streak = -1
        
        consecutive_ups.append(max(0, current_streak))
        consecutive_downs.append(min(0, current_streak))
        last_reward = reward
    
    ax4.fill_between(range(len(consecutive_ups)), consecutive_ups, alpha=0.5, color='green', label='Improving')
    ax4.fill_between(range(len(consecutive_downs)), consecutive_downs, alpha=0.5, color='red', label='Declining')
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Consecutive Trend')
    ax4.set_title('Training Trend Stability')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. 突变检测（显著的奖励跳跃）
    ax5 = plt.subplot(2, 3, 5)
    if len(rewards) > 1:
        reward_changes = np.diff(data['avg_reward_10'])
        threshold = np.std(reward_changes) * 2  # 2个标准差
        
        significant_jumps_pos = np.where(reward_changes > threshold)[0]
        significant_jumps_neg = np.where(reward_changes < -threshold)[0]
        
        ax5.plot(episodes[1:len(reward_changes)+1], reward_changes, alpha=0.5, color='gray')
        if len(significant_jumps_pos) > 0:
            ax5.scatter(episodes[significant_jumps_pos+1], reward_changes[significant_jumps_pos], 
                       color='green', s=100, marker='^', label='Significant Improvement', zorder=5)
        if len(significant_jumps_neg) > 0:
            ax5.scatter(episodes[significant_jumps_neg+1], reward_changes[significant_jumps_neg], 
                       color='red', s=100, marker='v', label='Significant Decline', zorder=5)
        
        ax5.axhline(threshold, color='green', linestyle='--', alpha=0.5)
        ax5.axhline(-threshold, color='red', linestyle='--', alpha=0.5)
        ax5.axhline(0, color='black', linestyle='-', linewidth=1)
        ax5.set_xlabel('Episode')
        ax5.set_ylabel('Reward Change')
        ax5.set_title('Significant Performance Jumps')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
    
    # 6. 稳定性得分随时间变化
    ax6 = plt.subplot(2, 3, 6)
    if len(rewards) > window:
        # 稳定性得分 = 1 / (1 + CV)，越高越稳定
        stability_scores = []
        for i in range(len(rewards)):
            window_data = rewards[max(0, i-window):i+1]
            mean_val = np.mean(window_data)
            if mean_val != 0:
                cv_val = np.std(window_data) / abs(mean_val)
                stability_scores.append(1 / (1 + cv_val))
            else:
                stability_scores.append(0)
        
        ax6.plot(episodes, stability_scores, linewidth=2, color='blue')
        ax6.set_xlabel('Episode')
        ax6.set_ylabel('Stability Score')
        ax6.set_title('Overall Training Stability (higher is better)')
        ax6.set_ylim([0, 1])
        ax6.grid(True, alpha=0.3)
        
        # 添加平均线
        mean_stability = np.mean(stability_scores)
        ax6.axhline(mean_stability, color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {mean_stability:.3f}')
        ax6.legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_comprehensive_summary(data, metrics, output_path):
    """绘制综合报告图"""
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle('Comprehensive Training Summary', fontsize=18, fontweight='bold')
    
    rewards = np.array(data['reward'])
    episodes = np.array(data['episode'])
    
    # 创建一个3x3的网格
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. 主要奖励曲线（占两格）
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(episodes, rewards, alpha=0.2, color='lightblue', label='Raw')
    ax1.plot(episodes, data['avg_reward_10'], alpha=0.6, color='orange', linewidth=2, label='MA 10')
    ax1.plot(episodes, data['avg_reward_100'], color='red', linewidth=3, label='MA 100')
    ax1.fill_between(episodes, rewards, alpha=0.1, color='blue')
    ax1.set_xlabel('Episode', fontsize=12)
    ax1.set_ylabel('Reward', fontsize=12)
    ax1.set_title('Training Reward Progress', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 2. 关键统计信息（文本框）
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    
    stats_text = f"""
    📊 Training Statistics
    
    Total Episodes: {len(episodes)}
    Total Steps: {sum(data['length']):.0f}
    
    Reward Statistics:
      • Mean: {np.mean(rewards):.2f}
      • Median: {np.median(rewards):.2f}
      • Std: {np.std(rewards):.2f}
      • Max: {np.max(rewards):.2f}
      • Min: {np.min(rewards):.2f}
    
    Last 100 Episodes:
      • Mean: {np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards):.2f}
      • Std: {np.std(rewards[-100:]) if len(rewards) >= 100 else np.std(rewards):.2f}
    
    Improvement:
      • First 10: {np.mean(rewards[:10]):.2f}
      • Last 10: {np.mean(rewards[-10:]):.2f}
      • Gain: {np.mean(rewards[-10:]) - np.mean(rewards[:10]):+.2f}
    """
    
    if metrics:
        stats_text += f"\n    Training Time: {metrics.get('training_time_hours', 0):.2f}h"
    
    ax2.text(0.1, 0.5, stats_text, fontsize=10, verticalalignment='center',
             fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # 3. 奖励分布
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.hist(rewards, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    ax3.axvline(np.mean(rewards), color='red', linestyle='--', linewidth=2, label='Mean')
    ax3.axvline(np.median(rewards), color='green', linestyle='--', linewidth=2, label='Median')
    ax3.set_xlabel('Reward')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Reward Distribution')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. 学习阶段对比
    ax4 = fig.add_subplot(gs[1, 1])
    n_phases = 4
    phase_size = len(rewards) // n_phases
    phase_data = []
    phase_labels = []
    for i in range(n_phases):
        start = i * phase_size
        end = (i + 1) * phase_size if i < n_phases - 1 else len(rewards)
        phase_data.append(rewards[start:end])
        phase_labels.append(f'Q{i+1}')
    
    bp = ax4.boxplot(phase_data, labels=phase_labels, patch_artist=True,
                     boxprops=dict(facecolor='lightgreen', alpha=0.7))
    ax4.set_xlabel('Quarter')
    ax4.set_ylabel('Reward')
    ax4.set_title('Performance by Quarter')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 5. 稳定性趋势
    ax5 = fig.add_subplot(gs[1, 2])
    window = min(100, len(rewards) // 10)
    if len(rewards) > window:
        rolling_std = [np.std(rewards[max(0, i-window):i+1]) for i in range(len(rewards))]
        ax5.plot(episodes, rolling_std, linewidth=2, color='purple')
        ax5.set_xlabel('Episode')
        ax5.set_ylabel('Std Dev')
        ax5.set_title(f'Volatility (window={window})')
        ax5.grid(True, alpha=0.3)
    
    # 6. Episode Length
    ax6 = fig.add_subplot(gs[2, 0])
    ax6.plot(episodes, data['length'], alpha=0.3, color='green')
    if len(data['length']) >= 10:
        ma_length = np.convolve(data['length'], np.ones(10)/10, mode='valid')
        ax6.plot(episodes[9:], ma_length, color='darkgreen', linewidth=2)
    ax6.set_xlabel('Episode')
    ax6.set_ylabel('Length')
    ax6.set_title('Episode Length')
    ax6.grid(True, alpha=0.3)
    
    # 7. Loss
    ax7 = fig.add_subplot(gs[2, 1])
    if len(data['loss']) > 0 and any(l != 0 for l in data['loss']):
        ax7.semilogy(episodes, data['loss'], alpha=0.5, color='purple')
        if len(data['loss']) >= 10:
            ma_loss = np.convolve(data['loss'], np.ones(10)/10, mode='valid')
            ax7.semilogy(episodes[9:], ma_loss, color='darkviolet', linewidth=2)
        ax7.set_xlabel('Episode')
        ax7.set_ylabel('Loss (log scale)')
        ax7.set_title('Training Loss')
        ax7.grid(True, alpha=0.3, which='both')
    else:
        ax7.text(0.5, 0.5, 'No Loss Data', ha='center', va='center', transform=ax7.transAxes)
    
    # 8. 累积奖励
    ax8 = fig.add_subplot(gs[2, 2])
    cumsum_reward = np.cumsum(rewards)
    ax8.plot(episodes, cumsum_reward, color='teal', linewidth=2)
    ax8.fill_between(episodes, cumsum_reward, alpha=0.3, color='teal')
    ax8.set_xlabel('Episode')
    ax8.set_ylabel('Cumulative Reward')
    ax8.set_title('Total Reward Accumulated')
    ax8.grid(True, alpha=0.3)
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def print_statistics(data, metrics):
    """Print training statistics"""
    print("\n" + "="*60)
    print("Training Statistics Analysis")
    print("="*60)
    
    if metrics:
        print(f"\nExperiment Name: {metrics.get('experiment_name', 'N/A')}")
        print(f"Start Time: {metrics.get('start_time', 'N/A')}")
        print(f"End Time: {metrics.get('end_time', 'N/A')}")
        print(f"Training Duration: {metrics.get('training_time_hours', 0):.2f} hours")
    
    print(f"\nTotal Episodes: {len(data['episode'])}")
    print(f"Total Steps: {sum(data['length']):.0f}")
    
    print("\nReward Statistics:")
    print(f"  Mean Reward: {np.mean(data['reward']):.2f} ± {np.std(data['reward']):.2f}")
    print(f"  Min Reward: {np.min(data['reward']):.2f}")
    print(f"  Max Reward: {np.max(data['reward']):.2f}")
    print(f"  Median: {np.median(data['reward']):.2f}")
    
    # Last 100 episodes statistics
    if len(data['reward']) >= 100:
        last_100 = data['reward'][-100:]
        print(f"\nLast 100 Episodes:")
        print(f"  Mean Reward: {np.mean(last_100):.2f} ± {np.std(last_100):.2f}")
        print(f"  Min Reward: {np.min(last_100):.2f}")
        print(f"  Max Reward: {np.max(last_100):.2f}")
    
    # Episode length
    print(f"\nEpisode Length:")
    print(f"  Mean: {np.mean(data['length']):.1f} ± {np.std(data['length']):.1f}")
    print(f"  Min: {np.min(data['length']):.0f}")
    print(f"  Max: {np.max(data['length']):.0f}")
    
    # Loss
    if len(data['loss']) > 0 and any(l != 0 for l in data['loss']):
        print(f"\nTraining Loss:")
        print(f"  Mean: {np.mean(data['loss']):.4f}")
        print(f"  Final: {data['loss'][-1]:.4f}")
    
    # Learning progress
    if len(data['reward']) >= 10:
        first_10 = np.mean(data['reward'][:10])
        last_10 = np.mean(data['reward'][-10:])
        improvement = last_10 - first_10
        improvement_pct = (improvement / abs(first_10) * 100) if first_10 != 0 else 0
        print(f"\nLearning Progress:")
        print(f"  First 10 Episodes Avg: {first_10:.2f}")
        print(f"  Last 10 Episodes Avg: {last_10:.2f}")
        print(f"  Improvement: {improvement:+.2f} ({improvement_pct:+.1f}%)")
    
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description='Analyze training records')
    parser.add_argument('--log_dir', type=str, default='./outputs/results/logs',
                       help='Log directory')
    parser.add_argument('--exp_name', type=str, required=True,
                       help='Experiment name. Can be full prefix (DQN_BreakoutNoFrameskip-v4) or env name only (BreakoutNoFrameskip-v4)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output image path')
    
    args = parser.parse_args()
    
    # Load data
    result = load_training_data(args.log_dir, args.exp_name)
    if result is None:
        return
    
    data, metrics, csv_path = result
    
    # Print statistics
    print_statistics(data, metrics)
    
    # Plot curves
    if args.output is None:
        # Use the output path from load function (either task folder or csv path based)
        if isinstance(csv_path, str):
            if csv_path.endswith('.png'):
                args.output = csv_path  # Already a png path from task folder
            elif csv_path.endswith('_training.csv'):
                args.output = csv_path.replace('_training.csv', '_analysis.png')
            elif csv_path.endswith('.log'):
                args.output = csv_path.replace('.log', '_analysis.png')
            else:
                args.output = csv_path.rsplit('.', 1)[0] + '_analysis.png'
    
    plot_training_curves(data, metrics, args.output)
    
    print(f"\nAnalysis complete!")


if __name__ == '__main__':
    main()


