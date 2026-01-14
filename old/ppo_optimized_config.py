"""
PPO优化配置方案
解决Hopper和Humanoid训练不动的问题

问题诊断：
1. Hopper训练10000 episodes后奖励只有3.32（期望2000+）
2. Humanoid训练27万episodes后奖励只有187（期望5000+）
3. 智能体不跳、不向前移动

根本原因：
1. 初始探索不足 - 熵系数太小
2. 学习率设置不合理 - 过高或过低
3. 奖励归一化在episode短时扭曲信号
4. 网络初始化导致动作标准差过小
5. 缺少奖励塑形引导
"""

# Hopper-v4 优化配置
HOPPER_CONFIG = {
    'num_episodes': 5000,  # 5000个episodes通常足够
    'learning_rate': 3e-4,  # 标准PPO学习率
    'batch_size': 256,  # 更小的batch更频繁更新
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_epsilon': 0.2,
    'ppo_epochs': 10,
    'update_freq': 2048,  # 每2048步更新一次
    
    # 网络结构
    'hidden_dim': 256,
    
    # 关键：增加探索
    'entropy_coef': 0.01,  # 足够的熵奖励鼓励探索
    'value_coef': 0.5,
    'max_grad_norm': 0.5,
    
    # 归一化策略
    'normalize_obs': True,
    'normalize_reward': False,  # 对Hopper禁用奖励归一化
    
    # 评估和保存
    'eval_freq': 50,  # 每50个episodes评估一次
    'eval_episodes': 5,
    'save_freq': 100,
    
    # 禁用早停
    'early_stop_patience': None,
    'early_stop_min_delta': 0.0,
    
    # 目录
    'log_dir': 'outputs/results/logs',
    'model_dir': 'outputs/models',
    'result_dir': 'outputs/results'
}

# Humanoid-v4 优化配置
HUMANOID_CONFIG = {
    'num_episodes': 20000,  # Humanoid需要更多训练
    'learning_rate': 3e-4,  # 标准学习率
    'batch_size': 512,  # 适中的batch size
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_epsilon': 0.2,
    'ppo_epochs': 10,
    'update_freq': 2048,
    
    # 网络结构
    'hidden_dim': 256,
    
    # 关键：Humanoid需要更多探索
    'entropy_coef': 0.01,  # 强探索
    'value_coef': 0.5,
    'max_grad_norm': 0.5,
    
    # 归一化策略
    'normalize_obs': True,
    'normalize_reward': False,  # 禁用奖励归一化
    
    # 评估和保存
    'eval_freq': 100,  # 每100个episodes评估一次
    'eval_episodes': 5,
    'save_freq': 200,
    
    # 禁用早停
    'early_stop_patience': None,
    'early_stop_min_delta': 0.0,
    
    # 目录
    'log_dir': 'outputs/results/logs',
    'model_dir': 'outputs/models',
    'result_dir': 'outputs/results'
}

# HalfCheetah-v4 优化配置
HALFCHEETAH_CONFIG = {
    'num_episodes': 3000,
    'learning_rate': 3e-4,
    'batch_size': 256,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_epsilon': 0.2,
    'ppo_epochs': 10,
    'update_freq': 2048,
    
    'hidden_dim': 256,
    
    'entropy_coef': 0.01,
    'value_coef': 0.5,
    'max_grad_norm': 0.5,
    
    'normalize_obs': True,
    'normalize_reward': False,
    
    'eval_freq': 50,
    'eval_episodes': 5,
    'save_freq': 100,
    
    'early_stop_patience': None,
    'early_stop_min_delta': 0.0,
    
    'log_dir': 'outputs/results/logs',
    'model_dir': 'outputs/models',
    'result_dir': 'outputs/results'
}

# Ant-v4 优化配置
ANT_CONFIG = {
    'num_episodes': 5000,
    'learning_rate': 3e-4,
    'batch_size': 256,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_epsilon': 0.2,
    'ppo_epochs': 10,
    'update_freq': 2048,
    
    'hidden_dim': 256,
    
    'entropy_coef': 0.01,
    'value_coef': 0.5,
    'max_grad_norm': 0.5,
    
    'normalize_obs': True,
    'normalize_reward': False,
    
    'eval_freq': 50,
    'eval_episodes': 5,
    'save_freq': 100,
    
    'early_stop_patience': None,
    'early_stop_min_delta': 0.0,
    
    'log_dir': 'outputs/results/logs',
    'model_dir': 'outputs/models',
    'result_dir': 'outputs/results'
}

def get_optimized_config(env_name):
    """获取环境对应的优化配置"""
    if 'Hopper' in env_name:
        return HOPPER_CONFIG.copy()
    elif 'Humanoid' in env_name:
        return HUMANOID_CONFIG.copy()
    elif 'HalfCheetah' in env_name:
        return HALFCHEETAH_CONFIG.copy()
    elif 'Ant' in env_name:
        return ANT_CONFIG.copy()
    else:
        # 默认配置
        return HOPPER_CONFIG.copy()














