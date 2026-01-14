#!/usr/bin/env python3
"""
DQN超参数调优脚本
系统化地测试不同超参数配置对DQN训练的影响
"""

import os
import sys
import json
import time
import subprocess
from datetime import datetime
from itertools import product
import numpy as np
import torch

# 基础配置
BASE_CONFIG = {
    'learning_rate': 1e-4,
    'batch_size': 32,
    'gamma': 0.99,
    'epsilon_start': 1.0,
    'epsilon_end': 0.01,
    'epsilon_decay': 0.9999,
    'target_update_freq': 1000,
    'buffer_size': 100000,
    'learning_starts': 10000,
    'model_dir': 'outputs/hyperparameter_tuning/dqn',
    'log_dir': 'outputs/hyperparameter_tuning/dqn/logs',
    'save_interval': 1000
}

# 环境配置（减少episodes以加速实验）
ENVIRONMENTS = {
    'PongNoFrameskip-v4': {
        'num_episodes': 800,  # 足够收敛
        'eval_interval': 100
    },
    'BreakoutNoFrameskip-v4': {
        'num_episodes': 2000,  # 中等训练
        'eval_interval': 200
    }
}

# 超参数变化范围
HYPERPARAMETER_CONFIGS = {
    'learning_rate': {
        'values': [1e-3, 5e-4, 1e-4, 5e-5],
        'name': 'Learning Rate'
    },
    'batch_size': {
        'values': [16, 32, 64, 128],
        'name': 'Batch Size'
    },
    'epsilon_decay': {
        'values': [0.999, 0.9995, 0.9999],
        'name': 'Epsilon Decay'
    },
    'target_update_freq': {
        'values': [500, 1000, 2000],
        'name': 'Target Update Frequency'
    }
}

def create_config(base_config, param_name, param_value, env_config):
    """创建特定超参数配置"""
    config = base_config.copy()
    config.update(env_config)
    config[param_name] = param_value
    return config

def run_single_experiment(env_name, param_name, param_value, run_id, total_runs):
    """运行单个实验配置"""
    print(f"\n{'='*80}")
    print(f"🔬 实验 [{run_id}/{total_runs}]")
    print(f"   环境: {env_name}")
    print(f"   参数: {param_name} = {param_value}")
    print(f"{'='*80}\n")
    
    # 创建配置
    env_config = ENVIRONMENTS[env_name]
    config = create_config(BASE_CONFIG, param_name, param_value, env_config)
    
    # 创建实验目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    param_value_str = str(param_value).replace('.', '_').replace('-', 'neg')
    exp_dir = os.path.join(
        'outputs/hyperparameter_tuning/dqn',
        env_name.replace('NoFrameskip-v4', '').lower(),
        param_name,
        f"{param_name}_{param_value_str}_{timestamp}"
    )
    os.makedirs(exp_dir, exist_ok=True)
    
    # 保存配置
    config_path = os.path.join(exp_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    # 更新输出目录
    config['model_dir'] = exp_dir
    config['log_dir'] = exp_dir
    
    # 运行训练（通过subprocess调用run.py）
    start_time = time.time()
    try:
        # 构建命令行参数
        cmd = [
            'python', 'run.py',
            '--env_name', env_name,
            '--mode', 'train',
            '--algorithm', 'dqn',
            '--num_episodes', str(config['num_episodes']),
            '--learning_rate', str(config['learning_rate']),
            '--batch_size', str(config['batch_size']),
            '--gamma', str(config['gamma']),
            '--epsilon_start', str(config['epsilon_start']),
            '--epsilon_end', str(config['epsilon_end']),
            '--epsilon_decay', str(config['epsilon_decay']),
            '--target_update_freq', str(config['target_update_freq']),
            '--buffer_size', str(config['buffer_size'])
        ]
        
        # 运行训练
        result_proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        elapsed_time = time.time() - start_time
        
        # 从日志中提取最终性能（简化版）
        # 实际应该解析CSV日志
        result = {
            'env_name': env_name,
            'param_name': param_name,
            'param_value': param_value,
            'config': config,
            'final_reward': None,  # 需要从日志解析
            'best_reward': None,   # 需要从日志解析
            'training_time': elapsed_time,
            'status': 'success',
            'exp_dir': exp_dir,
            'stdout': result_proc.stdout[-1000:] if len(result_proc.stdout) > 1000 else result_proc.stdout
        }
        
    except subprocess.CalledProcessError as e:
        print(f"❌ 实验失败: {e}")
        elapsed_time = time.time() - start_time
        result = {
            'env_name': env_name,
            'param_name': param_name,
            'param_value': param_value,
            'config': config,
            'error': str(e),
            'stderr': e.stderr[-1000:] if hasattr(e, 'stderr') and e.stderr else '',
            'training_time': elapsed_time,
            'status': 'failed',
            'exp_dir': exp_dir
        }
    except Exception as e:
        print(f"❌ 实验失败: {e}")
        elapsed_time = time.time() - start_time
        result = {
            'env_name': env_name,
            'param_name': param_name,
            'param_value': param_value,
            'config': config,
            'error': str(e),
            'training_time': elapsed_time,
            'status': 'failed',
            'exp_dir': exp_dir
        }
    
    # 保存结果
    result_path = os.path.join(exp_dir, 'result.json')
    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"\n✅ 实验完成！")
    print(f"   状态: {result['status']}")
    if result['status'] == 'success':
        print(f"   最佳Reward: {result['best_reward']:.2f}")
    print(f"   用时: {elapsed_time/60:.1f}分钟")
    print(f"   结果保存至: {exp_dir}")
    
    return result

def run_hyperparameter_study(param_name, environments=None, dry_run=False):
    """运行特定超参数的研究"""
    if environments is None:
        environments = list(ENVIRONMENTS.keys())
    
    param_config = HYPERPARAMETER_CONFIGS[param_name]
    param_values = param_config['values']
    
    print(f"\n{'='*80}")
    print(f"🎯 开始超参数调优: {param_config['name']}")
    print(f"   参数: {param_name}")
    print(f"   测试值: {param_values}")
    print(f"   环境: {environments}")
    print(f"   总实验数: {len(param_values) * len(environments)}")
    print(f"{'='*80}\n")
    
    if dry_run:
        print("🔍 Dry run模式 - 只显示实验计划")
        for env_name in environments:
            for param_value in param_values:
                print(f"   - {env_name}: {param_name}={param_value}")
        return []
    
    # 运行所有实验
    results = []
    total_runs = len(param_values) * len(environments)
    run_id = 0
    
    for env_name in environments:
        for param_value in param_values:
            run_id += 1
            result = run_single_experiment(
                env_name, param_name, param_value, run_id, total_runs
            )
            results.append(result)
    
    # 保存所有结果汇总
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_dir = 'outputs/hyperparameter_tuning/dqn/summaries'
    os.makedirs(summary_dir, exist_ok=True)
    
    summary_path = os.path.join(
        summary_dir, 
        f"{param_name}_summary_{timestamp}.json"
    )
    with open(summary_path, 'w') as f:
        json.dump({
            'param_name': param_name,
            'param_display_name': param_config['name'],
            'environments': environments,
            'param_values': param_values,
            'total_experiments': total_runs,
            'results': results,
            'timestamp': timestamp
        }, f, indent=2)
    
    print(f"\n{'='*80}")
    print(f"🎉 超参数调优完成！")
    print(f"   成功: {sum(1 for r in results if r['status']=='success')}/{total_runs}")
    print(f"   失败: {sum(1 for r in results if r['status']=='failed')}/{total_runs}")
    print(f"   汇总保存至: {summary_path}")
    print(f"{'='*80}\n")
    
    return results

def run_all_studies(environments=None, dry_run=False):
    """运行所有超参数研究"""
    if environments is None:
        environments = list(ENVIRONMENTS.keys())
    
    print("\n" + "="*80)
    print("🚀 开始完整的DQN超参数调优研究")
    print("="*80)
    
    all_results = {}
    for param_name in HYPERPARAMETER_CONFIGS.keys():
        results = run_hyperparameter_study(param_name, environments, dry_run)
        all_results[param_name] = results
    
    if not dry_run:
        # 保存总汇总
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_summary_path = os.path.join(
            'outputs/hyperparameter_tuning/dqn',
            f"complete_study_{timestamp}.json"
        )
        with open(final_summary_path, 'w') as f:
            json.dump({
                'study_type': 'DQN Hyperparameter Tuning',
                'environments': environments,
                'parameters_studied': list(HYPERPARAMETER_CONFIGS.keys()),
                'total_experiments': sum(len(r) for r in all_results.values()),
                'results_by_parameter': all_results,
                'timestamp': timestamp
            }, f, indent=2)
        
        print(f"\n✅ 完整研究汇总保存至: {final_summary_path}")
    
    return all_results

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='DQN超参数调优')
    parser.add_argument('--param', type=str, 
                        choices=list(HYPERPARAMETER_CONFIGS.keys()) + ['all'],
                        default='all',
                        help='要调优的超参数（或all表示全部）')
    parser.add_argument('--env', type=str, nargs='+',
                        choices=list(ENVIRONMENTS.keys()),
                        default=None,
                        help='测试环境（默认全部）')
    parser.add_argument('--dry-run', action='store_true',
                        help='只显示实验计划，不实际运行')
    
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🖥️  使用设备: {device}")
    
    if args.param == 'all':
        run_all_studies(args.env, args.dry_run)
    else:
        run_hyperparameter_study(args.param, args.env, args.dry_run)
