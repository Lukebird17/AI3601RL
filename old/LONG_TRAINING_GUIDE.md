# 训练配置 - 长时间完整训练

## 配置说明

为了确保模型充分训练，**所有环境默认禁用早停**，将完整训练到指定的episodes数。

## 训练配置

### MuJoCo环境（PPO）

| 环境 | Episodes | 预计时间 |
|------|----------|---------|
| Hopper-v4 | **5,000** | 约1-2小时 |
| HalfCheetah-v4 | **8,000** | 约2-4小时 |
| Ant-v4 | **10,000** | 约4-8小时 |
| Humanoid-v4 | **15,000** | 约12-24小时 |

### Atari环境（DQN）

| 环境 | Episodes | 预计时间 |
|------|----------|---------|
| 所有Atari游戏 | **20,000** | 约24-48小时 |

## 使用方法

### 直接运行（推荐）

所有环境默认禁用早停，直接运行即可：

```bash
# 训练Humanoid（15000 episodes，约12-24小时）
python run.py --env_name Humanoid-v4 --mode train

# 训练Hopper（5000 episodes，约1-2小时）
python run.py --env_name Hopper-v4 --mode train

# 训练Breakout（20000 episodes，约24-48小时）
python run.py --env_name BreakoutNoFrameskip-v4 --mode train
```

训练开始时会显示：
```
训练PPO智能体在 Humanoid-v4 环境
⚠️  Humanoid是高难度环境，将训练 15000 个episodes（约12-24小时）
⏱️  早停已禁用，将完整训练 15000 个episodes
```

### 自定义训练时长

如果想训练更长或更短时间：

```bash
# 训练30000个episodes（约2天）
python run.py --env_name Humanoid-v4 --mode train --num_episodes 30000

# 快速测试：只训练1000个episodes
python run.py --env_name Hopper-v4 --mode train --num_episodes 1000
```

### 启用早停（如果需要）

如果仍想使用早停：

```bash
# 启用早停：patience=40, min_delta=100
python run.py --env_name Humanoid-v4 --mode train \
  --early_stop_patience 40 \
  --early_stop_min_delta 100
```

## 后台运行建议

由于训练时间较长，建议使用screen或nohup在后台运行：

### 使用screen（推荐）

```bash
# 创建screen会话
screen -S humanoid_train

# 在screen中运行训练
cd /data/14thdd/users/honglianglu/AI3601RL/Proj
python run.py --env_name Humanoid-v4 --mode train

# 按 Ctrl+A，然后按 D 来detach
# 训练会在后台继续运行

# 重新连接查看进度
screen -r humanoid_train

# 列出所有screen会话
screen -ls
```

### 使用nohup

```bash
# 后台运行，输出重定向到日志文件
cd /data/14thdd/users/honglianglu/AI3601RL/Proj
nohup python run.py --env_name Humanoid-v4 --mode train > humanoid_train.out 2>&1 &

# 查看进度
tail -f humanoid_train.out

# 或者只看最近的输出
tail -100 humanoid_train.out
```

## 监控训练进度

### 1. 查看实时日志

训练日志保存在 `Proj/results/logs/` 目录：

```bash
# 实时查看日志
tail -f Proj/results/logs/PPO_Humanoid-v4_*.log

# 查看最近100行
tail -100 Proj/results/logs/PPO_Humanoid-v4_*.log

# 查看评估结果
grep "Evaluation" Proj/results/logs/PPO_Humanoid-v4_*.log
```

### 2. 查看CSV记录

```bash
# 查看训练记录（CSV格式）
cat Proj/results/logs/PPO_Humanoid-v4_*_training.csv | tail -20
```

### 3. 分析训练曲线

训练完成后（或中途）可以生成分析图表：

```bash
python analyze_training.py --exp_name PPO_Humanoid-v4
```

## 模型保存

模型会自动保存在 `Proj/models/` 目录：

- **最佳模型**: `PPO_Humanoid-v4_best.pth`（评估得分最高）
- **最终模型**: `PPO_Humanoid-v4_final.pth`（训练结束时）
- **定期检查点**: `PPO_Humanoid-v4_ep5000.pth`（每50个episodes）

## 训练完成后

### 评估模型

```bash
# 评估最佳模型
python run.py --env_name Humanoid-v4 --mode eval \
  --model_path ./Proj/models/PPO_Humanoid-v4_best.pth \
  --num_eval_episodes 10

# 评估并保存视频（可能在无头环境失败）
python run.py --env_name Humanoid-v4 --mode eval \
  --model_path ./Proj/models/PPO_Humanoid-v4_best.pth \
  --num_eval_episodes 10 --save_video
```

### 分析结果

```bash
# 生成训练曲线和统计
python analyze_training.py --exp_name PPO_Humanoid-v4

# 查看训练总结
cat Proj/results/logs/PPO_Humanoid-v4_*_summary.txt
```

## 多任务并行训练

如果有多个GPU或想同时训练多个环境，可以开多个screen会话：

```bash
# 训练Humanoid
screen -S humanoid
python run.py --env_name Humanoid-v4 --mode train
# Ctrl+A D

# 训练Ant
screen -S ant
python run.py --env_name Ant-v4 --mode train
# Ctrl+A D

# 训练HalfCheetah
screen -S cheetah
python run.py --env_name HalfCheetah-v4 --mode train
# Ctrl+A D

# 查看所有任务
screen -ls
```

## 注意事项

1. **磁盘空间**: 确保有足够空间保存模型和日志（约1-2GB per 环境）
2. **长时间运行**: 训练可能需要12-48小时，确保服务器稳定
3. **资源占用**: 单个训练任务会占用1个CPU核心（100%）和少量内存
4. **GPU**: 当前代码使用CPU训练，如需GPU需要修改设备配置
5. **监控**: 建议定期检查训练进度，确认loss在下降、reward在提升

## 示例：完整训练流程

```bash
# 1. 创建screen会话
screen -S humanoid_train

# 2. 激活环境并开始训练
cd /data/14thdd/users/honglianglu/AI3601RL/Proj
python run.py --env_name Humanoid-v4 --mode train

# 3. Detach（Ctrl+A D）

# 4. 定期查看进度
screen -r humanoid_train  # 进入会话查看
# 或
tail -f Proj/results/logs/PPO_Humanoid-v4_*.log

# 5. 训练完成后评估
python run.py --env_name Humanoid-v4 --mode eval \
  --model_path ./Proj/models/PPO_Humanoid-v4_best.pth \
  --num_eval_episodes 10

# 6. 生成分析报告
python analyze_training.py --exp_name PPO_Humanoid-v4
```

## 期望性能

训练完成后，期望达到的性能：

| 环境 | 优秀 | 良好 | 及格 |
|------|------|------|------|
| Hopper-v4 | 3500+ | 3000+ | 2000+ |
| HalfCheetah-v4 | 5000+ | 4000+ | 3000+ |
| Ant-v4 | 4000+ | 3000+ | 2000+ |
| Humanoid-v4 | 6000+ | 5000+ | 3000+ |

如果达不到"及格"水平，可能需要：
- 增加训练时间（--num_episodes 更大）
- 调整学习率
- 检查环境是否正确安装


