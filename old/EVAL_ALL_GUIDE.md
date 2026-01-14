# 自动评估所有环境脚本使用说明

## 脚本简介

提供了两个脚本用于自动评估所有环境的best model：
1. **Python版本** (`eval_all_best_models.py`) - 功能更强大，生成JSON报告
2. **Bash版本** (`eval_all_best_models.sh`) - 简单易用，快速评估

## 快速开始

### 方法1: Bash脚本（推荐，简单）

```bash
cd /home/honglianglu/hdd/AI3601RL/Proj

# 基础评估（每个环境10 episodes）
./eval_all_best_models.sh

# 带视频保存
./eval_all_best_models.sh --save_video

# 每个环境评估20 episodes
./eval_all_best_models.sh --num_episodes 20

# 评估20 episodes + 保存视频
./eval_all_best_models.sh --num_episodes 20 --save_video
```

### 方法2: Python脚本（功能强大）

```bash
# 基础评估
python eval_all_best_models.py

# 每个环境评估20 episodes
python eval_all_best_models.py --num_episodes 20

# 保存视频
python eval_all_best_models.py --save_video

# 仅评估Atari环境
python eval_all_best_models.py --atari_only

# 仅评估MuJoCo环境
python eval_all_best_models.py --mujoco_only

# 仅评估v4环境
python eval_all_best_models.py --v4_only

# 仅评估v5环境
python eval_all_best_models.py --v5_only

# 组合使用：仅评估Atari v5环境，每个20 episodes，保存视频
python eval_all_best_models.py --atari_only --v5_only --num_episodes 20 --save_video
```

## 评估的环境列表

### Atari (DQN)
- **v4版本:**
  - BreakoutNoFrameskip-v4
  - PongNoFrameskip-v4
  - BoxingNoFrameskip-v4
  - VideoPinballNoFrameskip-v4

- **v5版本:**
  - ALE/Breakout-v5
  - ALE/Pong-v5
  - ALE/Boxing-v5
  - ALE/VideoPinball-v5

### MuJoCo (PPO)
- Hopper-v4
- HalfCheetah-v4
- Ant-v4
- Humanoid-v4

**总计: 12个环境**

## 脚本功能

### 自动查找模型
脚本会自动查找每个环境的best model：
```
outputs/models/DQN_Pong-v5/DQN_Pong-v5_best.pth
outputs/models/PPO_Hopper-v4/PPO_Hopper-v4_best.pth
...
```

### 智能跳过
- 如果某个环境没有训练过（没有best model），自动跳过
- 继续评估其他环境

### 生成报告

#### Bash脚本输出
```
====================================================
📊 评估总结
====================================================
总环境数: 12
成功评估: 10
失败/跳过: 2
成功率: 83.3%
====================================================
```

#### Python脚本输出
1. **终端输出**：详细结果表格
```
详细结果
====================================================
环境                            算法      平均奖励         标准差      状态
------------------------------------------------------------
PongNoFrameskip-v4            DQN      18.50          2.30       ✅
Hopper-v4                     PPO      3200.45        150.20     ✅
...
```

2. **JSON报告**：保存到 `outputs/evaluation_reports/`
```json
{
  "timestamp": "20250102_143520",
  "total_envs": 12,
  "success_count": 10,
  "fail_count": 2,
  "results": [
    {
      "env_name": "PongNoFrameskip-v4",
      "algo": "DQN",
      "mean_reward": 18.5,
      "std_reward": 2.3,
      "status": "success"
    },
    ...
  ]
}
```

3. **评估结果图**：每个环境一张图
```
outputs/evaluation/DQN_Pong-v5/evaluation_results.png
outputs/evaluation/PPO_Hopper-v4/evaluation_results.png
...
```

4. **评估视频**（如果启用）
```
outputs/videos/DQN_Pong-v5/episode_1.gif
outputs/videos/PPO_Hopper-v4/episode_1.gif
...
```

## 参数说明

### Python脚本参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--num_episodes` | 每个环境评估的episode数 | 10 |
| `--save_video` | 是否保存评估视频 | False |
| `--atari_only` | 仅评估Atari环境 | False |
| `--mujoco_only` | 仅评估MuJoCo环境 | False |
| `--v4_only` | 仅评估v4环境 | False |
| `--v5_only` | 仅评估v5环境 | False |

### Bash脚本参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--num_episodes N` | 每个环境评估的episode数 | 10 |
| `--save_video` | 是否保存评估视频 | 否 |

## 使用场景

### 场景1: 快速评估所有模型

```bash
# 最快速的方式，每个环境10 episodes
./eval_all_best_models.sh
```

**耗时**: 约5-10分钟（取决于有多少环境训练好了）

### 场景2: 详细评估 + 生成报告

```bash
# 每个环境20 episodes，生成JSON报告
python eval_all_best_models.py --num_episodes 20
```

**输出**: 
- 终端表格
- JSON报告文件
- 每个环境的评估图

### 场景3: 为演示生成视频

```bash
# 评估并保存视频
./eval_all_best_models.sh --num_episodes 5 --save_video
```

**输出**: 每个环境5个episode的GIF视频

### 场景4: 仅评估特定类型

```bash
# 仅评估MuJoCo环境
python eval_all_best_models.py --mujoco_only --num_episodes 20

# 仅评估Atari v5环境
python eval_all_best_models.py --atari_only --v5_only
```

### 场景5: 实验报告用

```bash
# 完整评估，生成所有材料
python eval_all_best_models.py --num_episodes 20 --save_video
```

**输出**: 
- 详细的JSON报告
- 所有环境的评估图
- 所有环境的视频样例

## 输出目录结构

```
outputs/
├── evaluation/
│   ├── DQN_PongNoFrameskip-v4/
│   │   └── evaluation_results.png
│   ├── DQN_Pong-v5/
│   │   └── evaluation_results.png
│   ├── PPO_Hopper-v4/
│   │   └── evaluation_results.png
│   └── ...
├── evaluation_reports/
│   ├── evaluation_report_20250102_143520.json
│   └── ...
└── videos/
    ├── DQN_Pong-v5/
    │   ├── episode_1.gif
    │   ├── episode_2.gif
    │   └── ...
    ├── PPO_Hopper-v4/
    │   ├── episode_1.gif
    │   └── ...
    └── ...
```

## 注意事项

1. **模型路径**
   - 脚本会自动在 `outputs/models/` 目录下查找best model
   - 确保你的模型已训练并保存在正确位置

2. **环境依赖**
   - Atari: 需要安装 `ale-py`
   - MuJoCo: 需要安装 `mujoco` 和配置好环境

3. **评估时间**
   - 每个环境10 episodes约需要1-2分钟
   - 12个环境总共约15-30分钟（取决于环境复杂度）

4. **视频大小**
   - 启用 `--save_video` 会占用较多磁盘空间
   - Atari视频较大，MuJoCo较小
   - 建议仅在需要时启用

## 常见问题

### Q: 某个环境显示"未找到模型"？
**A**: 说明该环境还没有训练过，或best model不存在。可以先训练该环境。

### Q: 评估很慢怎么办？
**A**: 
- 减少 `--num_episodes` 参数（如设为5）
- 使用bash脚本而不是Python脚本（稍快一点）
- 使用 `--mujoco_only` 或 `--atari_only` 只评估部分环境

### Q: 如何只评估已训练的环境？
**A**: 脚本会自动跳过未训练的环境，无需手动筛选。

### Q: JSON报告在哪里？
**A**: `outputs/evaluation_reports/evaluation_report_<timestamp>.json`

### Q: 如何查看历史评估记录？
**A**: 所有JSON报告都保存在 `outputs/evaluation_reports/` 目录，按时间戳命名。

## 最佳实践

### 1. 定期评估
训练一段时间后，运行完整评估检查进度：
```bash
python eval_all_best_models.py --num_episodes 20
```

### 2. 快速检查
想快速看看哪些模型可用：
```bash
./eval_all_best_models.sh --num_episodes 5
```

### 3. 准备演示
需要视频和完整报告：
```bash
python eval_all_best_models.py --num_episodes 10 --save_video
```

### 4. 对比实验
评估不同版本的模型效果，保留JSON报告进行对比。

## 示例输出

### 成功评估示例
```
====================================================
🎯 自动评估所有环境的Best Model
====================================================

【评估】Hopper-v4
模型: outputs/models/PPO_Hopper-v4/PPO_Hopper-v4_best.pth
✅ Hopper-v4 评估完成

平均奖励: 3250.45 ± 180.23

====================================================
📊 评估总结
====================================================
总环境数: 12
成功评估: 10
失败/跳过: 2
成功率: 83.3%
====================================================
```

## 总结

- ✅ **两个脚本任选**：Bash简单，Python功能强
- ✅ **自动查找模型**：无需手动指定路径
- ✅ **智能跳过**：未训练的环境自动跳过
- ✅ **完整报告**：表格、JSON、图表、视频
- ✅ **灵活配置**：可选环境类型、episode数、是否保存视频

**推荐用法**：
```bash
# 日常快速检查
./eval_all_best_models.sh

# 详细评估生成报告
python eval_all_best_models.py --num_episodes 20
```










