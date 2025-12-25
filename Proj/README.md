# 强化学习项目 - Value-Based & Policy-Based RL

本项目实现了两种无模型强化学习方法：
- **Value-based RL**: DQN（Deep Q-Network）用于Atari游戏
- **Policy-based RL**: PPO（Proximal Policy Optimization）用于MuJoCo连续控制

## 项目结构

```
Proj/
├── agents/                 # 智能体实现
│   ├── dqn_agent.py       # DQN智能体
│   └── ppo_agent.py       # PPO智能体
├── envs/                  # 环境包装器
│   ├── atari_wrappers.py  # Atari环境预处理
│   └── mujoco_wrappers.py # MuJoCo环境预处理
├── utils/                 # 工具函数
│   ├── visualization.py   # 可视化工具
│   └── logger.py          # 日志记录
├── models/                # 保存的模型
├── results/               # 训练结果和图表
├── run.py                 # 统一入口文件
├── train_dqn.py          # DQN训练脚本
├── train_ppo.py          # PPO训练脚本
└── requirements.txt       # 依赖包
```

## 安装依赖

```bash
cd Proj
pip install -r requirements.txt
```

注意：MuJoCo需要额外的配置，请参考 [MuJoCo官方文档](https://github.com/openai/mujoco-py)

## 使用方法

### 1. 训练DQN（Atari游戏）

```bash
# 训练Breakout
python run.py --env_name BreakoutNoFrameskip-v4 --mode train

# 其他Atari游戏
python run.py --env_name PongNoFrameskip-v4 --mode train
python run.py --env_name BoxingNoFrameskip-v4 --mode train
python run.py --env_name VideoPinballNoFrameskip-v4 --mode train
```

### 2. 训练PPO（MuJoCo）

```bash
# 训练Hopper
python run.py --env_name Hopper-v4 --mode train

# 其他MuJoCo环境
python run.py --env_name HalfCheetah-v4 --mode train
python run.py --env_name Ant-v4 --mode train
python run.py --env_name Humanoid-v4 --mode train
```

### 3. 评估训练好的模型

```bash
# 评估DQN
python run.py --env_name BreakoutNoFrameskip-v4 --mode eval \
  --model_path models/DQN_BreakoutNoFrameskip-v4_best.pth \
  --num_eval_episodes 10 --save_video

# 评估PPO
python run.py --env_name Hopper-v4 --mode eval \
  --model_path models/PPO_Hopper-v4_best.pth \
  --num_eval_episodes 10 --save_video
```

### 4. 自定义训练参数

```bash
# 自定义DQN训练
python run.py --env_name BreakoutNoFrameskip-v4 --mode train \
  --num_episodes 5000 \
  --learning_rate 0.0001 \
  --batch_size 32 \
  --gamma 0.99

# 自定义PPO训练
python run.py --env_name Hopper-v4 --mode train \
  --num_episodes 1000 \
  --learning_rate 0.0003 \
  --batch_size 64 \
  --gamma 0.99
```

## 算法说明

### DQN (Deep Q-Network)

**核心思想**: 使用深度神经网络近似Q值函数，通过经验回放和目标网络提高训练稳定性。

**主要特点**:
- 卷积神经网络处理图像输入
- 经验回放缓冲区（Experience Replay）
- 目标网络（Target Network）
- ε-greedy探索策略
- 奖励裁剪和帧堆叠

**网络结构**:
- 3层卷积层 (32, 64, 64 filters)
- 2层全连接层 (512, n_actions)

### PPO (Proximal Policy Optimization)

**核心思想**: 通过限制策略更新幅度，保证训练稳定性的同时提高采样效率。

**主要特点**:
- Actor-Critic架构
- Clipped surrogate objective
- 广义优势估计（GAE）
- 连续动作空间支持
- 观察和奖励归一化

**网络结构**:
- Actor: 2层全连接 (256, 256) + 均值/标准差输出
- Critic: 2层全连接 (256, 256) + 价值输出

## 实验结果

训练完成后，结果保存在 `results/` 目录下：
- `*_training.png`: 训练曲线（奖励和损失）
- `*_evaluation.png`: 评估结果
- `logs/`: 详细训练日志
- `videos/`: 评估视频（如果启用）

## 性能基准

### Atari游戏（DQN）
- Breakout: 预期分数 > 300
- Pong: 预期分数 > 18
- Boxing: 预期分数 > 70

### MuJoCo（PPO）
- Hopper-v4: 预期奖励 > 2000
- HalfCheetah-v4: 预期奖励 > 4000
- Ant-v4: 预期奖励 > 3000

## 参考文献

1. Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. Nature.
2. Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. arXiv.
3. Silver, D., et al. (2016). Mastering the game of Go with deep neural networks.

## 作者信息

- 学号: 523030910233
- 姓名: HongliangLu
- 课程: AI3601 强化学习

## 许可证

本项目仅用于学习和研究目的。

