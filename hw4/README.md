# DQN vs Double DQN on MountainCar Environment

## 项目概述

本项目实现了标准DQN和改进版Double DQN算法，并在OpenAI Gym的MountainCar-v0环境中进行性能对比。

## 实现内容

### 1. 标准DQN (Deep Q-Network)
- 使用经验回放缓冲区 (Experience Replay Buffer)
- 目标网络 (Target Network) 定期更新
- ε-greedy探索策略
- PyTorch实现的神经网络

### 2. Double DQN (改进版DQN)
- 解决标准DQN的过估计问题
- 使用在线网络选择动作，目标网络评估动作值
- 其他组件与标准DQN相同

### 3. 关键特性
- **经验回放**: 打破数据相关性，提高样本效率
- **目标网络**: 稳定训练过程
- **神经网络结构**: 2层隐藏层（128个神经元）
- **性能对比**: 训练曲线、评估指标、可视化结果

## 环境要求

```bash
pip install gymnasium torch numpy matplotlib tqdm
```

或者使用提供的requirements.txt：

```bash
pip install -r requirements.txt
```

## 使用方法

直接运行主程序：

```bash
python hw4.py
```

## 训练过程

程序会依次：
1. 训练标准DQN (500个episodes)
2. 训练Double DQN (500个episodes)
3. 评估两个算法的性能（100个episodes）
4. 生成对比图表并保存为 `training_comparison.png`

## 超参数设置

- **学习率**: 0.001
- **折扣因子γ**: 0.99
- **初始ε**: 1.0
- **最终ε**: 0.01
- **ε衰减率**: 0.995
- **经验回放缓冲区大小**: 10000
- **批量大小**: 64
- **目标网络更新频率**: 每10步

## 评估指标

- **平均奖励**: 每个episode的平均累积奖励
- **平均episode长度**: 完成任务所需的平均步数
- **成功率**: 成功到达目标的比例

## 可视化结果

生成的图表包含4个子图：
1. **Episode Rewards**: 每个episode的奖励（平滑处理）
2. **Episode Lengths**: 每个episode的长度（平滑处理）
3. **Training Loss**: 训练过程中的损失值（平滑处理）
4. **Cumulative Rewards**: 累积奖励曲线

## MountainCar环境说明

- **状态空间**: 2维连续 (位置, 速度)
  - 位置: [-1.2, 0.6]
  - 速度: [-0.07, 0.07]
- **动作空间**: 3个离散动作
  - 0: 向左推
  - 1: 不推
  - 2: 向右推
- **目标**: 让小车到达右侧山顶 (位置 ≥ 0.5)
- **奖励**: 每步 -1，直到达到目标

## Double DQN的改进原理

标准DQN使用同一个网络来选择和评估动作，可能导致Q值过估计：

```python
# 标准DQN
Q_target = r + γ * max_a' Q_target(s', a')
```

Double DQN分离了动作选择和评估：

```python
# Double DQN
a* = argmax_a' Q_online(s', a')  # 用在线网络选择动作
Q_target = r + γ * Q_target(s', a*)  # 用目标网络评估该动作
```

这种改进减少了过估计偏差，通常能获得更稳定和更好的性能。

## 预期结果

在MountainCar环境中，Double DQN通常表现出：
- 更稳定的训练过程
- 更高的成功率
- 更短的episode长度（更快到达目标）
- 减少Q值过估计

## 代码结构

```
hw4/
├── hw4.py                    # 主程序文件
├── requirements.txt          # 依赖包列表
├── README.md                 # 项目说明文档
└── training_comparison.png   # 生成的对比图表（运行后）
```

## 参考资料

1. [MountainCar Environment](https://www.gymlibrary.dev/environments/classic_control/mountain_car/)
2. [DQN Paper](https://arxiv.org/abs/1312.5602)
3. [Double DQN Paper](https://arxiv.org/abs/1509.06461)
4. [OpenAI Gymnasium](https://gymnasium.farama.org/)

## 注意事项

- 训练可能需要一些时间，每个算法约需5-10分钟（取决于硬件）
- 如果有CUDA可用，程序会自动使用GPU加速
- 可以通过修改 `num_episodes` 参数来调整训练时长
- 随机种子已设置为42以确保结果可复现
