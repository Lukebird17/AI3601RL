# 断点续训功能说明

## 功能简介

现在支持**断点续训**（Resume Training）功能，可以从之前保存的检查点继续训练，避免训练中断导致的进度丢失。

## 主要特性

### 保存的训练状态

每个保存的模型都包含完整的训练状态：

**PPO模型包含：**
- Actor和Critic网络参数
- Actor和Critic优化器状态
- 当前episode数
- 总训练步数
- 历史最佳奖励

**DQN模型包含：**
- Q网络和目标网络参数
- 优化器状态
- 当前epsilon值
- 总训练步数
- 当前episode数
- 历史最佳奖励

### 自动保存的检查点

训练过程中会自动保存多个检查点：

1. **最佳模型** (`*_best.pth`)
   - 每次评估时，如果性能超过历史最佳，自动保存
   - **推荐用于续训**（性能最好）

2. **定期检查点** (`*_ep{N}.pth`)
   - PPO: 每50个episodes保存一次
   - DQN: 每500个episodes保存一次
   - 用于回溯到特定训练阶段

3. **最终模型** (`*_final.pth`)
   - 训练完成时保存
   - 包含完整的最终状态

## 使用方法

### 1. 从头开始训练（普通模式）

```bash
# PPO训练
python run.py --env_name Humanoid-v4 --mode train

# DQN训练
python run.py --env_name BreakoutNoFrameskip-v4 --mode train
```

### 2. 续训模式

使用 `--resume` 参数指定要继续训练的模型：

```bash
# 从最佳模型继续训练（推荐）
python run.py --env_name Humanoid-v4 --mode train \
  --resume ./Proj/models/PPO_Humanoid-v4_best.pth

# 从特定检查点继续训练
python run.py --env_name Humanoid-v4 --mode train \
  --resume ./Proj/models/PPO_Humanoid-v4_ep5000.pth

# 从最终模型继续训练（进一步优化）
python run.py --env_name Humanoid-v4 --mode train \
  --resume ./Proj/models/PPO_Humanoid-v4_final.pth
```

### 3. 续训时修改配置

可以在续训时修改训练参数：

```bash
# 续训但延长训练时间
python run.py --env_name Humanoid-v4 --mode train \
  --resume ./Proj/models/PPO_Humanoid-v4_best.pth \
  --num_episodes 20000  # 延长到20000 episodes

# 续训但使用不同的学习率
python run.py --env_name Humanoid-v4 --mode train \
  --resume ./Proj/models/PPO_Humanoid-v4_best.pth \
  --learning_rate 0.0001  # 降低学习率进行fine-tuning
```

## 续训信息显示

续训时会显示详细信息：

```
🔄 从检查点恢复训练: ./Proj/models/PPO_Humanoid-v4_best.pth
✓ 已加载模型和优化器状态: ./Proj/models/PPO_Humanoid-v4_best.pth
  续训信息: Episode 5000, Steps 2500000, Best Reward 4523.45
✓ 将从 Episode 5001 继续训练

🔄 续训开始 - Episode 5001
  已完成steps: 2500000
  历史最佳奖励: 4523.45
============================================================
```

## 常见使用场景

### 场景1：训练被中断

训练过程中服务器重启或被kill：

```bash
# 查看最后保存的模型
ls -lt Proj/models/PPO_Humanoid-v4_*.pth | head -5

# 从最佳模型继续
python run.py --env_name Humanoid-v4 --mode train \
  --resume ./Proj/models/PPO_Humanoid-v4_best.pth
```

### 场景2：训练完成但想继续优化

```bash
# 从最终模型继续训练更多episodes
python run.py --env_name Humanoid-v4 --mode train \
  --resume ./Proj/models/PPO_Humanoid-v4_final.pth \
  --num_episodes 20000
```

### 场景3：Fine-tuning

从最佳模型开始，使用更小的学习率进行微调：

```bash
python run.py --env_name Humanoid-v4 --mode train \
  --resume ./Proj/models/PPO_Humanoid-v4_best.pth \
  --learning_rate 0.0001 \
  --num_episodes 10000
```

### 场景4：实验不同的超参数

从同一个检查点尝试不同配置：

```bash
# 配置1：标准学习率
python run.py --env_name Hopper-v4 --mode train \
  --resume ./Proj/models/PPO_Hopper-v4_ep1000.pth \
  --learning_rate 0.0003

# 配置2：较小学习率（另一个终端）
python run.py --env_name Hopper-v4 --mode train \
  --resume ./Proj/models/PPO_Hopper-v4_ep1000.pth \
  --learning_rate 0.0001
```

## 注意事项

### 1. 模型兼容性

- 只能续训**相同环境**的模型
- 不能改变网络结构（如hidden_dim）
- 可以改变训练超参数（学习率、batch_size等）

### 2. Episode计数

- 续训时episode从上次中断的位置继续
- 例如：上次训练到episode 5000，续训从5001开始
- 日志会累积记录

### 3. 最佳模型更新

- 续训时会保留历史最佳奖励
- 只有超过历史最佳时才会更新最佳模型
- 确保不会覆盖之前的好结果

### 4. 文件命名

- 续训不会覆盖原有检查点
- 新的检查点会按照新的episode数命名
- 例如：`PPO_Humanoid-v4_ep10000.pth`（续训后的新检查点）

## 查看模型信息

可以用Python脚本查看模型包含的训练状态：

```python
import torch

# 加载模型检查点
checkpoint = torch.load('Proj/models/PPO_Humanoid-v4_best.pth')

# 查看训练状态
print(f"Episode: {checkpoint.get('episode', 'N/A')}")
print(f"Total Steps: {checkpoint.get('total_steps', 'N/A')}")
print(f"Best Reward: {checkpoint.get('best_reward', 'N/A')}")

# DQN还包含epsilon
if 'epsilon' in checkpoint:
    print(f"Epsilon: {checkpoint['epsilon']}")
```

## 完整示例

### 长时间训练工作流

```bash
# 第1天：开始训练
screen -S humanoid_train
python run.py --env_name Humanoid-v4 --mode train
# Ctrl+A D (detach)

# 第2天：检查进度，如果需要可以停止
screen -r humanoid_train
# Ctrl+C (停止训练)

# 评估当前最佳模型
python run.py --env_name Humanoid-v4 --mode eval \
  --model_path ./Proj/models/PPO_Humanoid-v4_best.pth \
  --num_eval_episodes 10

# 如果性能不够，继续训练
python run.py --env_name Humanoid-v4 --mode train \
  --resume ./Proj/models/PPO_Humanoid-v4_best.pth \
  --num_episodes 20000
```

### 多阶段训练策略

```bash
# 阶段1：快速探索（大学习率）
python run.py --env_name Humanoid-v4 --mode train \
  --num_episodes 5000 \
  --learning_rate 0.0003

# 阶段2：稳定提升（标准学习率）
python run.py --env_name Humanoid-v4 --mode train \
  --resume ./Proj/models/PPO_Humanoid-v4_final.pth \
  --num_episodes 10000 \
  --learning_rate 0.0002

# 阶段3：精细调优（小学习率）
python run.py --env_name Humanoid-v4 --mode train \
  --resume ./Proj/models/PPO_Humanoid-v4_final.pth \
  --num_episodes 15000 \
  --learning_rate 0.0001
```

## 优势

1. **节省时间**：不用从头开始重新训练
2. **实验灵活**：可以从任何检查点尝试不同配置
3. **容错性强**：训练中断不会丢失进度
4. **渐进优化**：可以分多个阶段逐步提升性能
5. **资源高效**：避免重复计算前期训练

## 技术细节

### 保存时机

- **最佳模型**：每次评估后，如果性能提升
- **定期检查点**：固定频率（PPO: 50 eps, DQN: 500 eps）
- **最终模型**：训练循环结束时

### 加载行为

- **续训模式** (`load_optimizer=True`)：加载网络+优化器+训练状态
- **评估模式** (`load_optimizer=False`)：只加载网络参数

### 训练状态恢复

续训时完整恢复：
- ✅ 网络权重
- ✅ 优化器动量/学习率调度
- ✅ Episode/Step计数
- ✅ Epsilon值（DQN）
- ✅ 历史最佳奖励

## 总结

断点续训功能让你可以：
- 🔄 从任何检查点继续训练
- ⏱️ 节省宝贵的训练时间
- 🎯 灵活调整训练策略
- 💪 应对训练中断
- 🚀 多阶段优化模型

推荐的最佳实践：
1. 使用最佳模型(`*_best.pth`)进行续训
2. 定期检查训练进度
3. 保存重要的检查点副本
4. 在续训前先评估当前模型性能


