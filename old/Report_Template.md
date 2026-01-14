# 强化学习期末项目报告

**学号**: 523030910233  
**姓名**: HongliangLu  
**日期**: 2025年12月

---

## 1. 项目简介

本项目实现并比较了两种无模型强化学习方法：
- **Value-based RL**: Deep Q-Network (DQN) 用于Atari游戏环境
- **Policy-based RL**: Proximal Policy Optimization (PPO) 用于MuJoCo连续控制环境

### 1.1 实验环境

#### Atari游戏环境
- **环境名称**: BreakoutNoFrameskip-v4 (或其他选择的环境)
- **状态空间**: 84×84×4 (堆叠4帧灰度图像)
- **动作空间**: 离散动作空间
- **目标**: 最大化游戏得分

#### MuJoCo连续控制环境
- **环境名称**: Hopper-v4 (或其他选择的环境)
- **状态空间**: 连续状态向量
- **动作空间**: 连续动作向量
- **目标**: 最大化累积奖励（平衡和前进）

---

## 2. 算法描述

### 2.1 DQN (Deep Q-Network)

#### 2.1.1 算法原理

DQN是一种value-based强化学习算法，通过深度神经网络近似动作价值函数Q(s,a)。核心创新点包括：

1. **经验回放 (Experience Replay)**
   - 将经验存储在回放缓冲区中
   - 随机采样batch进行训练
   - 打破样本间的时间相关性
   - 提高数据利用效率

2. **目标网络 (Target Network)**
   - 使用独立的目标网络计算TD目标
   - 定期从Q网络复制参数
   - 稳定训练过程，减少震荡

3. **损失函数**
   ```
   L(θ) = E[(r + γ max_a' Q(s', a'; θ^-) - Q(s, a; θ))²]
   ```
   其中θ^-是目标网络参数

#### 2.1.2 网络结构

```
输入: 84×84×4 图像
├── Conv1: 32 filters, 8×8, stride=4, ReLU
├── Conv2: 64 filters, 4×4, stride=2, ReLU
├── Conv3: 64 filters, 3×3, stride=1, ReLU
├── Flatten
├── FC1: 512, ReLU
└── FC2: n_actions (输出Q值)
```

#### 2.1.3 关键超参数

| 参数 | 值 | 说明 |
|------|-----|------|
| Learning Rate | 1e-4 | Adam优化器学习率 |
| Batch Size | 32 | 每次更新的样本数 |
| Gamma | 0.99 | 折扣因子 |
| Buffer Size | 100000 | 经验回放缓冲区大小 |
| Target Update Freq | 1000 | 目标网络更新频率 |
| Epsilon Start | 1.0 | 初始探索率 |
| Epsilon Min | 0.01 | 最小探索率 |
| Epsilon Decay | 0.9999 | 探索率衰减 |

#### 2.1.4 环境预处理

- **NoopReset**: 重置时执行随机数量的无操作
- **MaxAndSkip**: 跳帧（每4帧选择一个动作）
- **WarpFrame**: 转换为84×84灰度图像
- **FrameStack**: 堆叠4帧历史
- **ClipReward**: 奖励裁剪到{-1, 0, 1}
- **ScaledFloat**: 归一化到[0, 1]

### 2.2 PPO (Proximal Policy Optimization)

#### 2.2.1 算法原理

PPO是一种policy-based强化学习算法，属于Actor-Critic架构。核心思想是限制策略更新幅度，保证训练稳定性。

1. **Clipped Surrogate Objective**
   ```
   L^CLIP(θ) = E[min(r_t(θ)·Â_t, clip(r_t(θ), 1-ε, 1+ε)·Â_t)]
   ```
   其中：
   - r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t) 是重要性采样比率
   - Â_t 是优势函数估计
   - ε 是裁剪参数（通常为0.2）

2. **广义优势估计 (GAE)**
   ```
   Â_t = Σ_(l=0)^∞ (γλ)^l δ_(t+l)
   δ_t = r_t + γV(s_(t+1)) - V(s_t)
   ```

3. **多轮更新**
   - 收集一批经验后进行多轮mini-batch更新
   - 提高样本利用效率

#### 2.2.2 网络结构

**Actor网络**:
```
输入: 状态向量
├── FC1: 256, Tanh
├── FC2: 256, Tanh
├── Mean: action_dim (动作均值)
└── LogStd: action_dim (动作标准差的对数)
```

**Critic网络**:
```
输入: 状态向量
├── FC1: 256, Tanh
├── FC2: 256, Tanh
└── Value: 1 (状态价值)
```

#### 2.2.3 关键超参数

| 参数 | 值 | 说明 |
|------|-----|------|
| Learning Rate | 3e-4 | Adam优化器学习率 |
| Batch Size | 64 | Mini-batch大小 |
| Gamma | 0.99 | 折扣因子 |
| GAE Lambda | 0.95 | GAE参数 |
| Clip Epsilon | 0.2 | PPO裁剪参数 |
| PPO Epochs | 10 | 每次更新的轮数 |
| Update Frequency | 2048 | 收集多少步后更新 |
| Entropy Coef | 0.01 | 熵正则化系数 |
| Value Coef | 0.5 | 价值损失系数 |

#### 2.2.4 环境预处理

- **ClipAction**: 裁剪动作到有效范围
- **NormalizeObservation**: 在线归一化观察
- **NormalizeReward**: 在线归一化奖励

---

## 3. 实验结果

### 3.1 DQN在Atari游戏上的表现

#### 3.1.1 训练曲线

[插入训练曲线图: DQN_XXX_training.png]

**观察**:
- 初期（0-1000 episodes）: 智能体处于探索阶段，奖励较低且波动大
- 中期（1000-5000 episodes）: 开始学习有效策略，奖励逐渐上升
- 后期（5000+ episodes）: 策略趋于稳定，接近最优性能

#### 3.1.2 性能指标

| 指标 | 值 |
|------|-----|
| 平均奖励（最后100 episodes） | XXX.XX |
| 最高奖励 | XXX.XX |
| 收敛时间（episodes） | XXXX |
| 训练总时间 | XX 小时 |

#### 3.1.3 学习到的策略

[插入策略可视化或示例游戏截图]

智能体学会了以下策略：
- 策略1描述
- 策略2描述
- 策略3描述

### 3.2 PPO在MuJoCo上的表现

#### 3.2.1 训练曲线

[插入训练曲线图: PPO_XXX_training.png]

**观察**:
- 初期（0-200 episodes）: 智能体学习基本平衡和移动
- 中期（200-1000 episodes）: 性能快速提升
- 后期（1000+ episodes）: 性能稳定，达到较高水平

#### 3.2.2 性能指标

| 指标 | 值 |
|------|-----|
| 平均奖励（最后100 episodes） | XXXX.XX |
| 最高奖励 | XXXX.XX |
| 收敛时间（episodes） | XXX |
| 训练总时间 | XX 小时 |

#### 3.2.3 学习到的策略

[插入策略可视化或运动轨迹]

智能体学会了：
- 保持平衡
- 高效前进
- 能量优化

---

## 4. 算法分析

### 4.1 DQN的优势与局限

#### 优势
1. **Off-policy学习**: 可以重用历史经验，样本效率高
2. **稳定性**: 经验回放和目标网络提高训练稳定性
3. **适合离散动作**: 通过max操作容易找到最优动作
4. **可解释性**: Q值直观反映动作好坏

#### 局限
1. **不适合连续动作**: 需要离散化，导致维度爆炸
2. **过估计**: Q值倾向于高估，可能导致次优策略
3. **探索困难**: ε-greedy可能在复杂环境中探索不充分
4. **超参数敏感**: 性能对超参数选择敏感

### 4.2 PPO的优势与局限

#### 优势
1. **连续动作支持**: 自然处理连续动作空间
2. **训练稳定**: Clipped objective防止策略更新过大
3. **样本利用**: 多轮更新提高样本效率
4. **实现简单**: 相比TRPO等算法更容易实现

#### 局限
1. **On-policy**: 需要当前策略采样，样本效率相对较低
2. **计算开销**: Actor-Critic需要维护两个网络
3. **超参数调整**: GAE、clip等参数需要仔细调整
4. **局部最优**: 可能陷入局部最优策略

### 4.3 Value-based vs Policy-based

| 方面 | Value-based (DQN) | Policy-based (PPO) |
|------|-------------------|-------------------|
| 动作空间 | 离散动作 | 连续/离散均可 |
| 学习模式 | Off-policy | On-policy |
| 样本效率 | 高（经验回放） | 中等 |
| 收敛稳定性 | 需要技巧（目标网络） | 较好（Clipped objective） |
| 随机策略 | 不直接支持 | 自然支持 |
| 最优保证 | 理论上收敛到最优 | 局部最优 |

---

## 5. 改进与扩展

### 5.1 已实现的改进

1. **环境预处理优化**
   - Atari: 帧堆叠、奖励裁剪
   - MuJoCo: 观察和奖励归一化

2. **训练技巧**
   - 梯度裁剪防止梯度爆炸
   - 学习率调度
   - 定期评估和保存最佳模型

3. **可视化和日志**
   - 实时训练曲线
   - 详细日志记录
   - 评估视频保存

### 5.2 可能的改进方向

1. **DQN改进**
   - Double DQN: 减少Q值过估计
   - Dueling DQN: 分离状态价值和优势函数
   - Prioritized Experience Replay: 优先采样重要经验
   - Rainbow DQN: 结合多种改进

2. **PPO改进**
   - 自适应裁剪参数
   - 分层策略学习
   - 课程学习
   - Curiosity-driven exploration

3. **通用改进**
   - 分布式训练加速
   - 模型压缩和蒸馏
   - 迁移学习
   - 多任务学习

---

## 6. 结论

本项目成功实现并评估了DQN和PPO两种强化学习算法：

1. **DQN在Atari游戏上的表现**
   - 成功学习到有效的游戏策略
   - 达到或超过基准性能
   - 验证了value-based方法在离散动作空间的有效性

2. **PPO在MuJoCo上的表现**
   - 在连续控制任务中表现出色
   - 训练过程稳定，收敛较快
   - 展示了policy-based方法的优势

3. **算法对比**
   - Value-based方法适合离散动作、样本效率高
   - Policy-based方法适合连续动作、训练稳定
   - 两者各有优劣，应根据任务特点选择

### 6.1 收获与体会

1. 深入理解了value-based和policy-based强化学习的原理和实现
2. 掌握了深度强化学习中的关键技巧（经验回放、目标网络、GAE等）
3. 积累了调试和优化强化学习算法的经验
4. 认识到环境预处理和超参数调整的重要性

### 6.2 未来工作

1. 在更多环境上测试算法的泛化能力
2. 实现并比较更多先进算法（SAC, TD3等）
3. 探索模型压缩和边缘部署
4. 研究迁移学习和元学习方法

---

## 7. 参考文献

1. Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518(7540), 529-533.

2. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. *arXiv preprint arXiv:1707.06347*.

3. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press.

4. Silver, D., Huang, A., Maddison, C. J., et al. (2016). Mastering the game of Go with deep neural networks and tree search. *Nature*, 529(7587), 484-489.

5. Lillicrap, T. P., Hunt, J. J., Pritzel, A., et al. (2015). Continuous control with deep reinforcement learning. *arXiv preprint arXiv:1509.02971*.

6. Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018). Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor. *arXiv preprint arXiv:1801.01290*.

---

## 附录

### A. 代码结构

[项目代码结构说明]

### B. 运行说明

[详细的运行步骤和命令]

### C. 完整超参数表

[所有超参数的详细列表]

### D. 训练日志示例

[训练过程的日志输出示例]

