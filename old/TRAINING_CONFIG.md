# 训练配置说明

## 环境特定配置

为了确保训练出有效的模型，针对不同难度的环境设置了合理的训练参数和早停标准。

### MuJoCo环境配置

#### Hopper-v4 (简单)
- **推荐训练episodes**: 1500+
- **早停patience**: 15次评估 (750 episodes)
- **最小提升阈值**: 50分
- **期望性能**: 3000+
- **训练时间**: ~2-3小时

#### HalfCheetah-v4 (中等)
- **推荐训练episodes**: 2000+
- **早停patience**: 20次评估 (1000 episodes)
- **最小提升阈值**: 100分
- **期望性能**: 4000+
- **训练时间**: ~3-4小时

#### Ant-v4 (较难)
- **推荐训练episodes**: 2500+
- **早停patience**: 25次评估 (1250 episodes)
- **最小提升阈值**: 80分
- **期望性能**: 3000+
- **训练时间**: ~4-5小时

#### Humanoid-v4 (非常难)
- **推荐训练episodes**: 3000+
- **早停patience**: 40次评估 (2000 episodes)
- **最小提升阈值**: 100分
- **期望性能**: 5000+
- **训练时间**: ~6-8小时
- **注意**: 这是最复杂的环境，需要长时间训练才能收敛

### Atari游戏配置

#### Breakout/Pong (简单)
- **推荐训练episodes**: 10000
- **早停patience**: 8次评估
- **最小提升阈值**: 1分
- **训练时间**: ~8-12小时

#### Boxing/VideoPinball (中等)
- **推荐训练episodes**: 10000
- **早停patience**: 10次评估
- **最小提升阈值**: 2分
- **训练时间**: ~10-15小时

## 使用方法

### 1. 使用自动配置（推荐）

直接运行训练，系统会自动根据环境设置合理的参数：

```bash
# 训练Hopper（自动配置：1500 episodes，patience=15）
python run.py --env_name Hopper-v4 --mode train

# 训练Humanoid（自动配置：3000 episodes，patience=40）
python run.py --env_name Humanoid-v4 --mode train
```

训练开始时会显示配置信息：
```
训练PPO智能体在 Humanoid-v4 环境
⚠️  Humanoid是高难度环境，建议训练至少3000个episodes
📊 早停配置: patience=40 (评估次数), min_delta=100.0
   最多在 2000 个episodes后触发早停
```

### 2. 自定义配置

可以手动覆盖默认配置：

```bash
# 禁用早停，训练5000个episodes
python run.py --env_name Humanoid-v4 --mode train \
  --num_episodes 5000 \
  --early_stop_patience 0

# 使用更严格的早停标准
python run.py --env_name Hopper-v4 --mode train \
  --early_stop_patience 20 \
  --early_stop_min_delta 100
```

### 3. 继续训练

如果模型被早停但还未达到理想性能，可以：

```bash
# 方法1：禁用早停，训练更多episodes
python run.py --env_name Humanoid-v4 --mode train \
  --num_episodes 5000 \
  --early_stop_patience 0

# 方法2：放宽早停条件
python run.py --env_name Humanoid-v4 --mode train \
  --early_stop_patience 50 \
  --early_stop_min_delta 50
```

## 早停机制说明

### 工作原理

早停会在以下情况触发：
1. 连续N次评估都没有达到最小提升阈值
2. N由`early_stop_patience`决定
3. 提升阈值由`early_stop_min_delta`决定

### 示例

假设配置：
- `early_stop_patience = 40`
- `early_stop_min_delta = 100.0`
- `eval_freq = 50`

训练过程：
```
Episode 50:  评估奖励 = 100.0  → 新最佳，重置计数器
Episode 100: 评估奖励 = 180.0  → 提升80.0 < 100.0，计数+1
Episode 150: 评估奖励 = 190.0  → 提升10.0 < 100.0，计数+2
...
Episode 2000: 连续40次评估无显著提升 → 触发早停
```

### 为什么需要环境特定配置？

1. **简单环境**（如Hopper）：
   - 快速收敛，通常1000 episodes内达到好性能
   - 使用较小的patience避免浪费时间

2. **复杂环境**（如Humanoid）：
   - 需要更长时间探索和学习
   - 可能经历长期plateau然后突然提升
   - 使用大patience避免过早停止

## 监控训练

### 1. 查看实时日志

训练日志保存在：
```
Proj/results/logs/<env_name>_<timestamp>.log
```

可以实时查看：
```bash
tail -f Proj/results/logs/PPO_Humanoid-v4_*.log
```

### 2. 分析训练曲线

训练完成后运行分析：
```bash
python analyze_training.py --exp_name PPO_Humanoid-v4
```

### 3. 检查早停是否合理

如果训练被早停：
- 查看最后100个episodes的平均奖励
- 如果远低于期望性能，考虑：
  - 增加`early_stop_patience`
  - 减小`early_stop_min_delta`
  - 或完全禁用早停

## 推荐工作流程

### 首次训练新环境

1. 使用默认配置快速测试：
```bash
python run.py --env_name Hopper-v4 --mode train
```

2. 查看性能是否接近期望值

3. 如果性能不理想：
   - 检查是否被过早停止
   - 使用更宽松的早停设置重新训练

### 最终训练

当确定超参数后，可以禁用早停进行最终训练：
```bash
python run.py --env_name Humanoid-v4 --mode train \
  --num_episodes 5000 \
  --early_stop_patience 0
```

## 常见问题

**Q: Humanoid训练950个episodes就停了，是否正常？**

A: 不正常。Humanoid默认配置是patience=40，应该至少训练2000个episodes才可能触发早停。检查：
- 日志中的早停配置
- 是否手动设置了较小的patience
- 评估奖励是否真的停止提升

**Q: 如何判断模型是否训练充分？**

A: 
1. 查看平均奖励是否接近该环境的期望值
2. 运行评估：`python run.py --env_name <env> --mode eval --model_path <model>`
3. 查看训练曲线是否已经平稳

**Q: 早停后想继续训练怎么办？**

A: 目前需要重新开始训练。建议：
- 首次训练使用默认配置
- 如果性能不够，用更宽松的设置重新训练
- 或者直接禁用早停

## 性能基准

### MuJoCo环境期望性能

| 环境 | 优秀 | 良好 | 及格 |
|------|------|------|------|
| Hopper-v4 | 3500+ | 3000+ | 2000+ |
| HalfCheetah-v4 | 5000+ | 4000+ | 3000+ |
| Ant-v4 | 4000+ | 3000+ | 2000+ |
| Humanoid-v4 | 6000+ | 5000+ | 3000+ |

### Atari游戏期望性能

| 游戏 | 优秀 | 良好 | 及格 |
|------|------|------|------|
| Breakout | 400+ | 300+ | 200+ |
| Pong | 20+ | 15+ | 10+ |
| Boxing | 80+ | 50+ | 30+ |

如果达不到"及格"水平，说明训练可能不充分，应该：
- 检查超参数
- 增加训练时间
- 放宽早停条件


