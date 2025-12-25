# Actor-Critic Methods Implementation (HW5)

## 项目简介

本项目实现了两种改进的Actor-Critic算法：
- **A3C (Asynchronous Advantage Actor-Critic)**: 异步优势Actor-Critic算法
- **PPO (Proximal Policy Optimization)**: 近端策略优化算法

两种算法均在Pendulum连续控制环境中进行训练和测试。

## 环境要求

```bash
pip install gymnasium torch matplotlib seaborn tqdm numpy pillow
```

## 文件说明

- `Code_523030910233_HongliangLu.py`: 主程序文件，包含A3C和PPO的完整实现
- `results/`: 训练结果和可视化图表保存目录

## 使用方法

直接运行主程序：

```bash
python Code_523030910233_HongliangLu.py
```

程序将：
1. 训练A3C算法（1000个episode）
2. 训练PPO算法（1000个episode）
3. 测试两种算法（各10个episode）
4. 生成丰富的可视化图表
5. 保存环境可视化动图（GIF格式）

## 算法特点

### A3C
- 使用n-step回报减少方差
- 异步更新机制（本实现为简化单线程版本）
- 适合并行训练

### PPO
- 使用GAE（广义优势估计）计算优势函数
- 使用clip机制限制策略更新幅度，提高稳定性
- 支持多轮更新，提高样本效率

## 可视化输出

程序会生成以下可视化图表（保存在`results/`目录）：

1. **training_curves.png**: 训练曲线对比
   - 原始奖励曲线
   - 移动平均曲线
   - 累积平均奖励
   - 奖励分布

2. **performance_comparison.png**: 性能对比分析
   - 最终性能对比
   - 收敛速度对比
   - 训练稳定性分析
   - 性能提升趋势

3. **a3c_policy_visualization.png**: A3C策略可视化
   - 动作值热力图
   - 值函数热力图
   - 动作分布
   - 值函数分布

4. **ppo_policy_visualization.png**: PPO策略可视化
   - 动作值热力图
   - 值函数热力图
   - 动作分布
   - 值函数分布

5. **comprehensive_comparison.png**: 综合对比图
   - 奖励分布箱线图
   - 学习效率对比（含标准差）
   - 测试性能对比

6. **A3CAgent_animation_*.gif**: A3C智能体的环境可视化动图
   - 保存训练后智能体在Pendulum环境中的表现
   - 每个episode保存为一个GIF文件
   - 文件名包含SUCCESS/FAILED标识

7. **PPOAgent_animation_*.gif**: PPO智能体的环境可视化动图
   - 保存训练后智能体在Pendulum环境中的表现
   - 每个episode保存为一个GIF文件
   - 文件名包含SUCCESS/FAILED标识

## 网络结构

### Actor网络
- 输入：状态（3维：cos(θ), sin(θ), θ_dot）
- 输出：动作的均值和标准差
- 使用tanh将动作限制在[-2, 2]范围内

### Critic网络
- 输入：状态（3维）
- 输出：状态值函数V(s)

## 超参数

### A3C
- 学习率（Actor）: 3e-4
- 学习率（Critic）: 3e-4
- 折扣因子: 0.99
- n-step: 20

### PPO
- 学习率（Actor）: 3e-4
- 学习率（Critic）: 3e-4
- 折扣因子: 0.99
- GAE lambda: 0.95
- Clip epsilon: 0.2
- 更新轮数: 10
- 批次大小: 64
- 更新频率: 2048步

## 注意事项

1. 训练时间取决于硬件配置，建议使用GPU加速
2. 随机种子已设置为42，确保结果可复现
3. Pendulum环境的最大步数为200步
4. 所有可视化图表会自动保存到`results/`目录

## 作者

523030910233 卢洪亮

