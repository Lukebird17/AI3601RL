# 评估结果记录说明

## 更新内容

评估脚本现在会详细记录每个环境所有测评的结果！

## 生成的报告文件

运行评估后会生成两个报告文件：

### 1. JSON报告 (evaluation_report_YYYYMMDD_HHMMSS.json)

完整的评估数据，包含每次测评的详细奖励：

```json
{
  "timestamp": "20250102_235959",
  "datetime": "2025-01-02T23:59:59",
  "total_envs": 12,
  "success_count": 10,
  "fail_count": 2,
  "num_episodes_per_env": 20,
  "results": [
    {
      "env_name": "Hopper-v4",
      "normalized_name": "Hopper-v4",
      "algo": "PPO",
      "model_path": "outputs/models/PPO_Hopper-v4/PPO_Hopper-v4_best.pth",
      "status": "success",
      "num_episodes": 20,
      "episode_rewards": [
        3245.67,
        3189.23,
        3301.45,
        3156.78,
        3278.90,
        3234.12,
        3267.89,
        3198.45,
        3289.01,
        3212.34,
        3256.78,
        3201.56,
        3287.12,
        3245.90,
        3269.34,
        3223.67,
        3291.23,
        3207.89,
        3274.56,
        3238.12
      ],
      "mean_reward": 3245.50,
      "std_reward": 42.30,
      "min_reward": 3156.78,
      "max_reward": 3301.45
    },
    ...
  ]
}
```

### 2. CSV详细报告 (detailed_results_YYYYMMDD_HHMMSS.csv)

表格格式，每次评估的奖励都有单独的列：

| Environment | Algorithm | Mean_Reward | Std_Reward | Min_Reward | Max_Reward | Num_Episodes | Episode_1 | Episode_2 | Episode_3 | ... | Episode_20 |
|------------|-----------|-------------|------------|------------|------------|--------------|-----------|-----------|-----------|-----|------------|
| Hopper-v4 | PPO | 3245.5000 | 42.3000 | 3156.78 | 3301.45 | 20 | 3245.67 | 3189.23 | 3301.45 | ... | 3238.12 |
| Pong-v5 | DQN | 18.5000 | 2.3000 | 14.00 | 21.00 | 20 | 19.00 | 18.00 | 21.00 | ... | 17.00 |
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |

**优势**:
- 可以用Excel打开
- 方便统计分析
- 可以画箱线图、折线图等
- 直接看到每次评估的波动

## 使用方法

### 运行评估（20次测评）

```bash
cd /home/honglianglu/hdd/AI3601RL/Proj

# 评估所有环境，每个环境20次
python eval_all_best_models.py --num_episodes 20

# 仅评估MuJoCo环境，每个20次
python eval_all_best_models.py --mujoco_only --num_episodes 20

# 评估所有环境，每个20次，并保存视频
python eval_all_best_models.py --num_episodes 20 --save_video
```

### 输出示例

```
====================================================
🎯 自动评估所有环境
====================================================
评估环境数量: 12
每个环境评估: 20 episodes
保存视频: 否
====================================================

【评估】Hopper-v4
模型: outputs/models/PPO_Hopper-v4/PPO_Hopper-v4_best.pth
评估次数: 20 episodes

✅ Hopper-v4: 3245.50 ± 42.30
   范围: [3156.78, 3301.45]
   每次结果: ['3245.7', '3189.2', '3301.5', '3156.8', '3278.9']...

====================================================
📊 评估总结
====================================================
总环境数: 12
成功评估: 10
失败/跳过: 2
====================================================

详细结果
====================================================
环境                            算法      平均奖励         标准差      状态
------------------------------------------------------------
Hopper-v4                     PPO      3245.50        42.30      ✅
Pong-v5                       DQN      18.50          2.30       ✅
...
====================================================

📊 详细CSV报告已保存到: outputs/evaluation_reports/detailed_results_20250102_235959.csv

生成的报告文件:
  1. JSON报告: outputs/evaluation_reports/evaluation_report_20250102_235959.json
  2. CSV详细报告: outputs/evaluation_reports/detailed_results_20250102_235959.csv

CSV报告包含每个环境20次评估的详细结果！
====================================================
```

## 报告文件位置

```
outputs/
└── evaluation_reports/
    ├── evaluation_report_20250102_235959.json      # JSON格式
    ├── detailed_results_20250102_235959.csv        # CSV格式（详细）
    ├── evaluation_report_20250103_101234.json
    └── detailed_results_20250103_101234.csv
```

## CSV文件用途

### 1. 用Excel分析

打开CSV文件后可以：
- 计算每个环境的统计数据
- 画图表（柱状图、箱线图、折线图）
- 对比不同环境的稳定性

### 2. 用Python分析

```python
import pandas as pd
import matplotlib.pyplot as plt

# 读取CSV
df = pd.read_csv('outputs/evaluation_reports/detailed_results_20250102_235959.csv')

# 查看Hopper的20次结果
hopper = df[df['Environment'] == 'Hopper-v4']
episode_cols = [f'Episode_{i+1}' for i in range(20)]
hopper_rewards = hopper[episode_cols].values[0]

# 画图
plt.figure(figsize=(10, 6))
plt.plot(range(1, 21), hopper_rewards, marker='o')
plt.title('Hopper-v4: 20 Episodes Evaluation')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.grid(True)
plt.savefig('hopper_20_episodes.png')
```

### 3. 统计分析

```python
# 计算变异系数（CV），衡量稳定性
df['CV'] = df['Std_Reward'] / df['Mean_Reward'] * 100

# 找出最稳定的环境
print("最稳定的环境（CV最小）:")
print(df.nsmallest(3, 'CV')[['Environment', 'Mean_Reward', 'Std_Reward', 'CV']])

# 找出性能最好的环境
print("\n性能最好的环境:")
print(df.nlargest(3, 'Mean_Reward')[['Environment', 'Mean_Reward', 'Std_Reward']])
```

## 数据字段说明

### JSON报告字段

- `timestamp`: 时间戳
- `total_envs`: 总环境数
- `success_count`: 成功评估的环境数
- `num_episodes_per_env`: 每个环境评估的次数
- `results`: 每个环境的详细结果
  - `env_name`: 环境名称
  - `algo`: 算法名称
  - `episode_rewards`: **每次评估的详细奖励列表**
  - `mean_reward`: 平均奖励
  - `std_reward`: 标准差
  - `min_reward`: 最小奖励
  - `max_reward`: 最大奖励

### CSV报告列

- `Environment`: 环境名称
- `Algorithm`: 算法（DQN或PPO）
- `Mean_Reward`: 平均奖励
- `Std_Reward`: 标准差
- `Min_Reward`: 最小奖励
- `Max_Reward`: 最大奖励
- `Num_Episodes`: 评估次数
- `Episode_1` ~ `Episode_20`: **每次评估的详细奖励**

## 典型应用

### 1. 性能评估报告

```bash
# 评估20次，生成详细报告
python eval_all_best_models.py --num_episodes 20

# 用生成的CSV做分析
# - 平均性能
# - 稳定性（标准差）
# - 最佳/最差表现
# - 性能波动趋势
```

### 2. 论文实验数据

CSV格式直接用于：
- 实验结果表格
- 误差棒图表
- 统计显著性检验
- 多次运行对比

### 3. 模型对比

```bash
# 训练前评估
python eval_all_best_models.py --num_episodes 20
# 保存为: detailed_results_20250102_120000.csv

# 训练后评估
python eval_all_best_models.py --num_episodes 20
# 保存为: detailed_results_20250102_180000.csv

# 对比两个CSV文件，看性能提升
```

## 示例CSV内容

```csv
Environment,Algorithm,Mean_Reward,Std_Reward,Min_Reward,Max_Reward,Num_Episodes,Episode_1,Episode_2,Episode_3,...,Episode_20
Hopper-v4,PPO,3245.5000,42.3000,3156.78,3301.45,20,3245.67,3189.23,3301.45,...,3238.12
HalfCheetah-v4,PPO,4521.3000,67.8000,4389.23,4645.12,20,4521.34,4567.89,4489.12,...,4534.67
Ant-v4,PPO,3876.2000,123.4000,3645.67,4089.23,20,3876.45,3923.12,3789.45,...,3901.23
Humanoid-v4,PPO,5234.6000,234.5000,4823.45,5678.90,20,5234.78,5345.67,5123.45,...,5267.89
Pong-v5,DQN,18.5000,2.3000,14.00,21.00,20,19.00,18.00,21.00,...,17.00
Breakout-v5,DQN,342.6000,45.2000,267.00,412.00,20,342.00,367.00,389.00,...,356.00
```

## 注意事项

1. **文件命名**: 每次运行都会生成新的带时间戳的文件，不会覆盖
2. **CSV编码**: 使用UTF-8编码，Excel可能需要指定编码打开
3. **数据精度**: 奖励值保留4位小数
4. **缺失数据**: 如果某个环境失败，该行不会出现在CSV中

## 总结

✅ **JSON报告**: 完整的机器可读数据，包含每次评估的详细结果
✅ **CSV报告**: 人类可读的表格格式，方便用Excel/Python分析
✅ **每次都记录**: 所有20次（或指定次数）的评估结果都被保存
✅ **易于分析**: 可以直接计算统计量、画图、做对比

**推荐用法**:
```bash
# 运行20次详细评估
python eval_all_best_models.py --num_episodes 20

# 用Excel打开CSV文件进行分析
# 或用Python/pandas做更复杂的统计分析
```









