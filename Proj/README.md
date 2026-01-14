# AI3601 Reinforcement Learning Project

深度强化学习项目实现，包含 DQN 和 PPO 两种算法，分别应用于 Atari 游戏和 MuJoCo 连续控制任务。

**作者**: HongliangLu (523030910233)  
**课程**: AI3601 强化学习

---

## 📋 目录

- [项目概述](#项目概述)
- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [实验结果](#实验结果)
- [使用指南](#使用指南)

---

## 项目概述

本项目实现了两种主流的深度强化学习算法：

### DQN (Deep Q-Network)
- **应用场景**: Atari 2600 游戏（离散动作空间）
- **测试环境**: Pong, Breakout, Boxing, VideoPinball (v4 & v5)
- **核心技术**: 经验回放、目标网络、CNN特征提取、ε-greedy探索

### PPO (Proximal Policy Optimization)
- **应用场景**: MuJoCo 连续控制任务
- **测试环境**: Hopper, HalfCheetah, Ant, Humanoid (v4)
- **核心技术**: Clipped Surrogate、GAE、Actor-Critic、观察归一化

---

## 快速开始

### 1. 环境安装

```bash
# 安装依赖
pip install -r requirements.txt

# 安装 MuJoCo (可选，用于PPO)
# 参考: https://github.com/openai/mujoco-py
```

### 2. 训练模型

**DQN - Atari 游戏**
```bash
# 训练 Pong (约 2-4 小时)
python run.py --env_name PongNoFrameskip-v4 --mode train

# 训练 Breakout (约 8-12 小时)
python run.py --env_name BreakoutNoFrameskip-v4 --mode train
```

**PPO - MuJoCo 任务**
```bash
# 训练 Hopper (约 1-2 小时)
python run.py --env_name Hopper-v4 --mode train

# 训练 Humanoid (约 12-24 小时)
python run.py --env_name Humanoid-v4 --mode train
```

💡 **提示**: 长时间训练建议使用 `screen` 或 `nohup` 在后台运行

### 3. 评估模型

```bash
# 评估训练好的模型（20次测试）
python run.py --env_name PongNoFrameskip-v4 --mode eval \
  --model_path outputs/models/DQN_PongNoFrameskip-v4/DQN_PongNoFrameskip-v4_best.pth \
  --num_eval_episodes 20 --save_video
```

### 4. 批量评估所有模型

```bash
# 自动评估所有训练好的模型
bash eval_all_best_models.sh
```

---

## 项目结构

```
Proj/
├── agents/                      # 智能体实现
│   ├── dqn_agent.py            # DQN 算法
│   └── ppo_agent.py            # PPO 算法
├── envs/                        # 环境包装器
│   ├── atari_wrappers.py       # Atari 预处理
│   └── mujoco_wrapper.py       # MuJoCo 包装器
├── utils/                       # 工具函数
│   ├── logger.py               # 日志记录
│   └── visualization.py        # 可视化
├── outputs/                     # 输出目录
│   ├── models/                 # 保存的模型
│   ├── results/logs/           # 训练日志
│   ├── figures/                # 生成的图表
│   └── evaluation_reports/     # 评估报告
├── run.py                       # 🔥 统一训练/评估入口
├── train_dqn.py                # DQN 训练脚本
├── train_ppo.py                # PPO 训练脚本
├── eval_all_best_models.py     # 批量评估脚本
├── analyze_training.py         # 训练分析工具
├── generate_report_figures.py  # 报告图表生成
├── project_report.tex           # 📄 LaTeX 项目报告
└── old/                        # 历史文件归档
```

---

## 实验结果

### DQN 性能 (v4 vs v5)

| 环境 | v4 Mean ± Std | v5 Mean ± Std | 状态 |
|------|---------------|---------------|------|
| **Pong** | **21.00 ± 0.00** ✨ | 3.85 ± 5.25 | v4 完美收敛 |
| **Breakout** | 49.95 ± 21.81 | 17.70 ± 2.83 | v4 性能更好 |
| **Boxing** | **83.00 ± 10.22** | 18.00 ± 12.85 | v4 显著领先 |
| **VideoPinball** | 93.95 ± 43.43 | **114.30 ± 63.23** | v5 略胜一筹 |

**关键发现**:
- v4 (NoFrameskip) 环境在大多数游戏中表现更稳定
- v5 (ALE) 环境可能需要更长的训练时间或不同的超参数
- Pong-v4 达到完美性能 (21.0)，验证了 DQN 实现的正确性

### PPO 性能 (MuJoCo v4)

| 环境 | Mean ± Std | Min | Max | 状态 |
|------|------------|-----|-----|------|
| **HalfCheetah** | **1452.66 ± 57.18** | 1297 | 1531 | 最稳定 ✨ |
| **Ant** | **1565.98 ± 229.03** | 948 | 1818 | 最高分 ✨ |
| **Hopper** | 1001.02 ± 142.92 | 378 | 1040 | 良好收敛 |
| **Humanoid** | 424.14 ± 182.82 | 155 | 839 | 部分收敛 |

**关键发现**:
- HalfCheetah 展现出最佳的稳定性和收敛性
- Ant 的平均性能超过了公开基准 (~900)
- Humanoid 需要更长的训练时间以达到完全收敛
- 批次大小对 PPO 性能影响显著 (32 > 64 > 128)

### 超参数调优结果

经过系统的超参数消融实验，验证了以下最优配置：

**DQN 最优配置**:
- Learning Rate: `1e-4` (1e-3 发散, 1e-5 过慢)
- Batch Size: `64` (16-64 均可，64 略优)

**PPO 最优配置**:
- Learning Rate: `3e-4` (性能比 1e-3 高 3×)
- Batch Size: `32-64` (批次过大导致更新频率低)

详见报告第 3.5 节的超参数调优实验。

---

## 使用指南

### 训练参数配置

**DQN 训练**
```bash
python run.py --env_name PongNoFrameskip-v4 --mode train \
  --num_episodes 5000 \          # 训练轮数
  --learning_rate 0.0001 \       # 学习率
  --batch_size 32 \              # 批次大小
  --gamma 0.99                   # 折扣因子
```

**PPO 训练**
```bash
python run.py --env_name Hopper-v4 --mode train \
  --num_episodes 10000 \         # 训练轮数
  --learning_rate 0.0003 \       # 学习率
  --batch_size 64 \              # 批次大小
  --entropy_coef 0.01            # 熵系数 (Humanoid)
```

### 训练分析

```bash
# 分析训练曲线
python analyze_training.py --exp_name PPO_Hopper-v4

# 分析超参数调优结果
python analyze_tuning_results.py

# 生成报告图表
python generate_report_figures.py
python generate_v4_v5_comparison.py
```

### 输出文件说明

训练和评估的所有输出保存在 `outputs/` 目录：

```
outputs/
├── models/                      # 模型检查点
│   └── */
│       ├── *_best.pth          # 最佳模型 ⭐
│       ├── *_final.pth         # 最终模型
│       └── *_ep*.pth           # 定期检查点
├── results/logs/                # 训练日志
│   └── */
│       ├── *_training.csv      # CSV 格式日志
│       ├── *_metrics.json      # JSON 格式指标
│       └── *.log               # 文本日志
├── figures/                     # 分析图表
├── report_figures/              # 报告用图表
└── evaluation_reports/          # 评估报告
```

---

## 报告文档

### LaTeX 报告
- **源文件**: `project_report.tex`
- **编译**: `bash compile_report.sh` 或 `pdflatex project_report.tex`

### 报告内容

1. **算法描述** - DQN 和 PPO 的理论基础和实现细节
2. **实验结果** - 8 个环境的训练和评估结果
3. **超参数调优** - 学习率和批次大小的系统消融研究
4. **性能分析** - 稳定性、收敛性、环境版本对比
5. **Bonus** - 算法改进、网络初始化优化等

---

## 技术要点

### DQN 实现亮点

1. **网络架构**: 3 层 CNN + 2 层 FC
2. **经验回放**: 100K 容量缓冲区
3. **目标网络**: 每 1000 步更新
4. **ε-greedy**: 从 1.0 衰减到 0.01
5. **奖励裁剪**: [-1, 1] 范围标准化

### PPO 实现亮点

1. **网络初始化**: 正交初始化 + log_std 偏置优化
2. **批次大小**: 发现小批次 (32-64) 比大批次更有效
3. **奖励归一化**: 对 MuJoCo 禁用，避免信号扭曲
4. **Value Clipping**: 增加价值函数稳定性
5. **环境特定配置**: 根据任务调整网络和熵系数

---

## 常见问题

**Q: 训练需要多长时间？**
- DQN (Pong): 2-4 小时
- DQN (Breakout): 8-12 小时
- PPO (Hopper): 1-2 小时
- PPO (Humanoid): 12-24 小时

**Q: 如何在后台运行训练？**
```bash
# 使用 screen
screen -S my_training
python run.py --env_name Hopper-v4 --mode train
# Ctrl+A, D 分离

# 或使用 nohup
nohup python run.py --env_name Hopper-v4 --mode train > train.log 2>&1 &
```

**Q: 评估视频保存在哪里？**
- 位置: `outputs/evaluation/<ENV_NAME>/videos/`
- 格式: MP4 或 GIF

---

## 参考文献

1. **DQN**: Mnih, V., et al. (2015). *Human-level control through deep reinforcement learning*. Nature.
2. **PPO**: Schulman, J., et al. (2017). *Proximal Policy Optimization Algorithms*. arXiv:1707.06347.
3. **GAE**: Schulman, J., et al. (2015). *High-Dimensional Continuous Control Using GAE*. arXiv:1506.02438.
4. **OpenAI Spinning Up**: https://spinningup.openai.com
5. **Stable-Baselines3**: https://stable-baselines3.readthedocs.io/

---

## 许可证

本项目仅用于学习和研究目的。

---

**作者**: HongliangLu (523030910233)  
**课程**: AI3601 强化学习  

**⭐ 如果这个项目对你有帮助，请给一个 Star！**
