# 环境名称标准化 - ALE前缀处理

## 修改内容

为了让v4和v5版本的Atari环境平等对待，我们添加了自动处理`ALE/`前缀的功能。

### 核心改动

1. **添加了`normalize_env_name()`函数**
   - 自动移除环境名称中的`ALE/`前缀
   - 用于文件路径和目录名称
   - 例如: `ALE/Pong-v5` → `Pong-v5`

2. **修改的文件**
   - `run.py`
   - `train_dqn.py`
   - `train_ppo.py`

### 效果对比

#### 之前
```
环境名称: ALE/Pong-v5
保存路径: outputs/models/DQN_ALE/Pong-v5/
日志路径: outputs/results/logs/DQN_ALE/Pong-v5/
视频路径: outputs/videos/DQN_ALE/Pong-v5/
```

#### 现在
```
环境名称: ALE/Pong-v5 (创建环境时使用)
保存路径: outputs/models/DQN_Pong-v5/  ← 移除了ALE/
日志路径: outputs/results/logs/DQN_Pong-v5/
视频路径: outputs/videos/DQN_Pong-v5/
```

### 兼容性

#### v4环境（不受影响）
```python
# PongNoFrameskip-v4
normalize_env_name('PongNoFrameskip-v4')  # 返回: 'PongNoFrameskip-v4'
# 路径: outputs/models/DQN_PongNoFrameskip-v4/
```

#### v5环境（自动处理）
```python
# ALE/Pong-v5
normalize_env_name('ALE/Pong-v5')  # 返回: 'Pong-v5'
# 路径: outputs/models/DQN_Pong-v5/
```

### 使用示例

所有命令都可以正常使用，无需修改：

```bash
# v4环境（不变）
python run.py --env_name PongNoFrameskip-v4 --mode train

# v5环境（ALE/前缀会被自动处理）
python run.py --env_name ALE/Pong-v5 --mode train

# 评估时也一样
python run.py --env_name ALE/Pong-v5 --mode eval \
  --model_path outputs/models/DQN_Pong-v5/DQN_Pong-v5_best.pth
```

### 路径统一

现在v4和v5的保存路径更清晰：

```
outputs/
├── models/
│   ├── DQN_PongNoFrameskip-v4/      # v4版本
│   ├── DQN_Pong-v5/                 # v5版本（移除了ALE/）
│   ├── PPO_Hopper-v4/
│   └── PPO_Humanoid-v4/
├── results/
│   └── logs/
│       ├── DQN_PongNoFrameskip-v4/
│       ├── DQN_Pong-v5/             # 统一格式
│       ├── PPO_Hopper-v4/
│       └── PPO_Humanoid-v4/
└── videos/
    ├── DQN_PongNoFrameskip-v4/
    └── DQN_Pong-v5/                 # 统一格式
```

### 技术细节

#### normalize_env_name函数
```python
def normalize_env_name(env_name):
    """
    标准化环境名称，移除ALE/前缀
    用于文件路径和目录名称，让v4和v5环境平等对待
    
    例如: 'ALE/Pong-v5' -> 'Pong-v5'
          'PongNoFrameskip-v4' -> 'PongNoFrameskip-v4'
    """
    if env_name.startswith('ALE/'):
        return env_name[4:]  # 移除 'ALE/' 前缀（4个字符）
    return env_name
```

#### 使用位置
- 创建Logger时
- 保存模型时
- 保存训练曲线时
- 保存视频时
- 评估结果时
- 输出路径信息时

### 注意事项

1. **环境创建**仍使用原始名称（包含ALE/）
   - `gym.make('ALE/Pong-v5')` ✓ 正确

2. **文件保存**使用标准化名称（移除ALE/）
   - 路径更简洁
   - v4和v5统一风格

3. **向后兼容**
   - 已存在的模型路径不受影响
   - 新训练的模型使用新的路径格式

### 总结

✅ v4和v5环境现在使用统一的路径格式
✅ 移除了路径中多余的`ALE/`
✅ 不影响环境创建
✅ 向后兼容
✅ 代码更清晰










