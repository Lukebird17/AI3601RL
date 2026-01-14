# DQN训练快速开始指南

## ✅ **环境已配置完成！**

所有4个Atari v5环境已测试通过，可以立即开始训练：
- ✅ ALE/Pong-v5
- ✅ ALE/Breakout-v5  
- ✅ ALE/Boxing-v5
- ✅ ALE/VideoPinball-v5

---

## 🚀 **立即开始训练**

### 方法1: 一键启动所有4个环境（推荐）

```bash
cd /home/honglianglu/hdd/AI3601RL/Proj
./train_dqn_v5.sh
```

### 方法2: 单独训练某个环境

```bash
# 训练Pong（最简单，4-6小时）
python run.py --env_name ALE/Pong-v5 --mode train

# 训练Breakout（中等，10-15小时）
python run.py --env_name ALE/Breakout-v5 --mode train

# 训练Boxing（对抗，6-10小时）
python run.py --env_name ALE/Boxing-v5 --mode train

# 训练VideoPinball（复杂，15-20小时）
python run.py --env_name ALE/VideoPinball-v5 --mode train
```

### 方法3: 后台训练（长时间训练推荐）

```bash
# 后台训练Pong
nohup python run.py --env_name ALE/Pong-v5 --mode train > logs/pong.log 2>&1 &

# 查看实时日志
tail -f logs/pong.log
```

---

## 📊 **训练配置总结**

| 环境 | Episodes | 学习率 | 预计时间 | 目标分数 |
|------|---------|--------|---------|---------|
| Pong | 2,000 | 2.5e-4 | 4-6小时 | 18-21 |
| Breakout | 5,000 | 1e-4 | 10-15小时 | 300-400 |
| Boxing | 3,000 | 1e-4 | 6-10小时 | 70-90 |
| VideoPinball | 8,000 | 1e-4 | 15-20小时 | 20,000+ |

**总计训练时间**: 约35-50小时（如果并行训练）

---

## 💡 **训练建议**

### 推荐顺序：
1. **先训练Pong** - 最简单，快速验证配置
2. **再训练Boxing和Breakout** - 中等难度
3. **最后训练VideoPinball** - 最复杂，需要最长时间

### 并行训练：
如果你的机器有足够资源（CPU/GPU），可以同时训练多个环境：
```bash
./train_dqn_v5.sh  # 一次性启动全部4个
```

---

## 📈 **监控训练**

### 实时查看日志
```bash
# Pong
tail -f logs/pong_v5_training.log

# Breakout
tail -f logs/breakout_v5_training.log
```

### 检查训练进度
```bash
# 查看最近20个episode
tail -20 logs/pong_v5_training.log

# 搜索评估结果
grep "评估" logs/pong_v5_training.log
```

### 检查进程状态
```bash
# 查看所有训练进程
ps aux | grep 'run.py'

# 停止特定训练
kill <PID>
```

---

## 🎯 **预期学习曲线**

### Pong-v5（最快收敛）
```
Episode 0-500:    -21 → -10  (学习接球)
Episode 500-1000: -10 → 0    (能接到球了)
Episode 1000-1500: 0 → 10   (开始得分)
Episode 1500-2000: 10 → 18+ (接近完美)
```

### Breakout-v5（稳步提升）
```
Episode 0-1000:    0-5分     (随机探索)
Episode 1000-2000: 5-50分    (学会击球)
Episode 2000-3000: 50-150分  (稳定击球)
Episode 3000-5000: 150-300分+(打穿砖块)
```

### Boxing-v5（对抗学习）
```
Episode 0-500:     负分      (被打)
Episode 500-1500:  0-30分    (学会防守)
Episode 1500-2500: 30-60分   (攻防平衡)
Episode 2500-3000: 60-80分+  (掌握策略)
```

### VideoPinball-v5（缓慢进步）
```
Episode 0-2000:    0-5000分   (探索)
Episode 2000-4000: 5000-10000 (基本控制)
Episode 4000-6000: 10000-15000 (稳定得分)
Episode 6000-8000: 15000-20000+(熟练)
```

---

## 📂 **文件结构**

训练完成后的文件结构：
```
outputs/
├── models/
│   ├── DQN_ALE_Pong-v5_<timestamp>/
│   │   ├── DQN_ALE_Pong-v5_best.pth      ← 最佳模型
│   │   ├── DQN_ALE_Pong-v5_ep500.pth
│   │   └── DQN_ALE_Pong-v5_final.pth
│   ├── DQN_ALE_Breakout-v5_<timestamp>/
│   ├── DQN_ALE_Boxing-v5_<timestamp>/
│   └── DQN_ALE_VideoPinball-v5_<timestamp>/
├── results/
│   └── logs/
│       ├── DQN_ALE_Pong-v5_<timestamp>/
│       │   ├── training.csv
│       │   └── training.log
│       └── ...
└── videos/ (如果启用--save_video)
```

---

## 🎬 **评估模型**

训练完成后，评估模型性能：

```bash
# 评估Pong最佳模型
python run.py --env_name ALE/Pong-v5 --mode eval \
  --model_path outputs/models/DQN_ALE_Pong-v5_<timestamp>/DQN_ALE_Pong-v5_best.pth \
  --num_eval_episodes 10 --save_video

# 评估Breakout
python run.py --env_name ALE/Breakout-v5 --mode eval \
  --model_path outputs/models/DQN_ALE_Breakout-v5_<timestamp>/DQN_ALE_Breakout-v5_best.pth \
  --save_video
```

---

## ⚠️ **注意事项**

1. **训练时间**: 总计需要35-50小时，请确保有足够时间
2. **磁盘空间**: 确保至少有10GB可用空间
3. **后台运行**: 建议使用`nohup`或`screen`在后台运行
4. **定期检查**: 每隔几小时检查一次训练进度
5. **保存模型**: 模型会自动保存，无需手动操作

---

## 📚 **详细文档**

- **完整配置**: 查看 `DQN_V5_CONFIG.md`
- **问题排查**: 参考 `DQN_V5_CONFIG.md` 的故障排查章节
- **DQN原理**: 参考README.md中的算法说明

---

## ✨ **准备好了吗？**

所有配置已完成，环境已测试通过！

现在就可以开始训练：

```bash
cd /home/honglianglu/hdd/AI3601RL/Proj
./train_dqn_v5.sh
```

祝训练顺利！🎮





















