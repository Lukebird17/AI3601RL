#!/usr/bin/env python3
"""
PPO超参数调优脚本
系统化地测试不同超参数配置对PPO训练的影响
"""

import os
import sys
import json
import time
from datetime import datetime
from itertools import product
import numpy as np
import torch

# 导入训练函数
from train_ppo import train_ppo
from utils.logger import Logger

# 基础配置
BASE_CONFIG = {
    'learning_rate': 3e-4,
    'num_steps': 2048,
    'batch_size': 64,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_epsilon': 0.2,
    'entropy_coef': 0.0,
    'value_coef': 0.5,
    'max_grad_norm': 0.5,
    'num_epochs': 10,
    'hidden_dim': 64,
    'model_dir': 'outputs/hyperparameter_tuning/ppo',
    'log_dir': 'outputs/hyperparameter_tuning/ppo/logs',
    'save_interval': 1000
}

# 环境配置（减少episodes以加速实验）
ENVIRONMENTS = {
    'Hopper-v4': {
        'num_episodes': 8000,  # 足够看到收敛趋势
        'eval_interval': 500,
        'hidden_dim': 64
    },
    'HalfCheetah-v4': {
        'num_episodes': 12000,  # 中等训练
        'eval_interval': 1000,
        'hidden_dim': 64
    }
}

# 超参数变化范围
HYPERPARAMETER_CONFIGS = {
    'learning_rate': {
        'values': [1e-3, 5e-4, 3e-4, 1e-4],
        'name': 'Learning Rate'
    },
    'batch_size': {
        'values': [32, 64, 128, 256],
        'name': 'Batch Size'
    },
    'entropy_coef': {
        'values': [0.0, 0.01, 0.03, 0.05],
        'name': 'Entropy Coefficient'
    },
    'clip_epsilon': {
        'values': [0.1, 0.2, 0.3],
        'name': 'Clip Range'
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
        'outputs/hyperparameter_tuning/ppo',
        env_name.replace('-v4', '').lower(),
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
    
    # 运行训练
    start_time = time.time()
    try:
        metrics = train_ppo(
            env_name=env_name,
            config=config,
            task_id=f"{param_name}_{param_value_str}"
        )
        elapsed_time = time.time() - start_time
        
        # 保存结果摘要
        result = {
            'env_name': env_name,
            'param_name': param_name,
            'param_value': param_value,
            'config': config,
            'final_reward': metrics.get('final_reward', None) if metrics else None,
            'best_reward': metrics.get('best_reward', None) if metrics else None,
            'training_time': elapsed_time,
            'status': 'success',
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
    summary_dir = 'outputs/hyperparameter_tuning/ppo/summaries'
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
    print("🚀 开始完整的PPO超参数调优研究")
    print("="*80)
    
    all_results = {}
    for param_name in HYPERPARAMETER_CONFIGS.keys():
        results = run_hyperparameter_study(param_name, environments, dry_run)
        all_results[param_name] = results
    
    if not dry_run:
        # 保存总汇总
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_summary_path = os.path.join(
            'outputs/hyperparameter_tuning/ppo',
            f"complete_study_{timestamp}.json"
        )
        with open(final_summary_path, 'w') as f:
            json.dump({
                'study_type': 'PPO Hyperparameter Tuning',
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
    
    parser = argparse.ArgumentParser(description='PPO超参数调优')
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
