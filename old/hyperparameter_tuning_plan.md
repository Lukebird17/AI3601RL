# 🔬 超参数调优实验方案

## 📋 实验目标

为报告中的超参数调优声明提供实验证据，通过系统化的实验展示不同超参数对训练效果的影响。

## 🎮 环境选择

### DQN环境（快速验证）
1. **Pong-v4** - 训练最快，容易收敛（~500-1000 episodes）
2. **Breakout-v4** - 中等难度，能展示参数敏感性（~2000-3000 episodes）

### PPO环境（相对快速）
1. **Hopper-v4** - 简单，快速收敛（~5000-10000 episodes）
2. **HalfCheetah-v4** - 中等难度，训练较快（~5000-15000 episodes）

## 🎛️ 调优参数设计

### DQN关键参数（每个环境测试）

#### 1. **Learning Rate** (固定其他参数)
- Values: [1e-3, 5e-4, 1e-4, 5e-5]
- 影响: 收敛速度和稳定性

#### 2. **Batch Size** (固定其他参数)
- Values: [16, 32, 64, 128]
- 影响: 梯度稳定性和更新频率

#### 3. **Epsilon Decay** (固定其他参数)
- Values: [0.999, 0.9995, 0.9999]
- 影响: 探索-利用平衡

#### 4. **Target Update Frequency** (固定其他参数)
- Values: [500, 1000, 2000]
- 影响: 训练稳定性

**总计**: 4 + 4 + 3 + 3 = 14 runs per environment × 2 = **28 DQN runs**

### PPO关键参数（每个环境测试）

#### 1. **Learning Rate** (固定其他参数)
- Values: [1e-3, 5e-4, 3e-4, 1e-4]
- 影响: 策略更新速度

#### 2. **Batch Size** (固定其他参数)
- Values: [32, 64, 128, 256]
- 影响: 每epoch更新次数

#### 3. **Entropy Coefficient** (固定其他参数)
- Values: [0.0, 0.01, 0.03, 0.05]
- 影响: 探索程度

#### 4. **Clip Range** (固定其他参数)
- Values: [0.1, 0.2, 0.3]
- 影响: 策略更新幅度限制

**总计**: 4 + 4 + 4 + 3 = 15 runs per environment × 2 = **30 PPO runs**

## 📊 预期输出

### 1. 训练曲线对比
- 每个参数的不同值在同一图上对比
- X轴: Episodes/Steps
- Y轴: Average Reward
- 多条曲线: 不同参数值

### 2. 收敛速度分析
- 达到阈值reward所需episodes数
- 柱状图对比不同参数设置

### 3. 最终性能对比
- 训练结束时的平均reward
- 箱线图展示稳定性

### 4. 参数敏感性热力图
- 2D热力图: 两个参数的组合效果
- 例如: learning_rate × batch_size

### 5. 综合排名表
- 根据多个指标综合评分
- 包括: 最终性能、收敛速度、稳定性

## ⏱️ 时间估算

### DQN
- Pong: ~500 eps × 14 configs = 7000 eps ≈ 3-4小时
- Breakout: ~2000 eps × 14 configs = 28000 eps ≈ 12-15小时

### PPO
- Hopper: ~10000 eps × 15 configs = 150000 eps ≈ 20-24小时
- HalfCheetah: ~15000 eps × 15 configs = 225000 eps ≈ 30-36小时

**总时间**: 约 65-80小时

## 🚀 加速策略

1. **并行训练**: 多个GPU/进程同时运行
2. **Early Stopping**: 性能明显不佳的配置提前终止
3. **减少Episodes**: Pong用500, Breakout用1500, Hopper用5000, HalfCheetah用10000
4. **减少参数值**: 每个参数只测3个值

**优化后总时间**: 约 20-30小时

## 📁 输出文件结构

```
outputs/
  hyperparameter_tuning/
    dqn/
      pong/
        learning_rate/
          lr_1e-3/
            training_log.csv
            config.json
          lr_5e-4/
          lr_1e-4/
        batch_size/
          bs_16/
          bs_32/
          bs_64/
        epsilon_decay/
        target_update_freq/
      breakout/
        ...
    ppo/
      hopper/
        learning_rate/
        batch_size/
        entropy_coef/
        clip_range/
      halfcheetah/
        ...
    visualizations/
      dqn_pong_learning_rate.png
      dqn_pong_batch_size.png
      ...
      ppo_hopper_learning_rate.png
      ...
      summary_heatmap.png
      comprehensive_comparison.png
    reports/
      tuning_report.json
      best_configs.json
```

## 📈 可视化设计

### 1. 单参数影响图（每个参数一张）
- 4-6条曲线对比
- 使用不同颜色和线型
- 显著标注最佳配置
- 包含置信区间

### 2. 收敛速度柱状图
- 横向对比不同参数值
- 标注数值
- 用颜色表示优劣

### 3. 最终性能箱线图
- 展示分布和离群点
- 标注均值和中位数

### 4. 2D参数热力图
- 选择2个最重要参数
- 网格搜索结果可视化
- 颜色深度表示性能

### 5. 综合对比雷达图
- 多维度评估
- 包括: 最终性能、收敛速度、稳定性、样本效率

### 6. 时间序列对比
- 所有配置在一张图
- 突出最佳和最差
- 显示方差带

## 🔍 分析指标

1. **最终性能**: 最后100 episodes的平均reward
2. **收敛速度**: 达到阈值（如Pong 18+, Hopper 800+）的episode数
3. **训练稳定性**: reward的标准差
4. **样本效率**: 单位时间/episode的性能提升
5. **成功率**: 是否成功学到有效策略

## 📝 报告内容

实验完成后将在报告中添加新章节：

### 章节: Hyperparameter Sensitivity Analysis

1. **Introduction**: 调参的重要性
2. **Methodology**: 实验设计和参数选择
3. **Results**:
   - DQN参数敏感性分析
   - PPO参数敏感性分析
   - 关键发现和最佳配置
4. **Visualizations**: 所有可视化图表
5. **Discussion**: 
   - 参数间交互作用
   - 环境特定的最优配置
   - 通用的调参建议
6. **Conclusion**: 调参经验总结

估计新增内容: 8-10页
