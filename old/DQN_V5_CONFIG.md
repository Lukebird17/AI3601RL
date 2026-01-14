# DQN Atari v5 训练配置说明

## 🎮 **4个Atari v5环境配置**

### 环境列表
1. **ALE/Pong-v5** - 乒乓球（最简单）
2. **ALE/Breakout-v5** - 打砖块（中等）
3. **ALE/Boxing-v5** - 拳击（对抗）
4. **ALE/VideoPinball-v5** - 弹球（复杂）

---

## 📊 **优化后的DQN配置**

### 通用DQN参数（所有环境）
```python
buffer_size = 100,000         # 经验回放缓冲区
batch_size = 32               # 批量大小
gamma = 0.99                  # 折扣因子
epsilon_start = 1.0           # 初始探索率
epsilon_min = 0.01            # 最小探索率
epsilon_decay = 0.9999        # 探索率衰减
learning_starts = 10,000      # 开始学习前的步数
```

### 环境特定配置

#### 1. **Pong-v5** 🏓
```python
episodes = 2,000              # 训练轮数
learning_rate = 2.5e-4        # 学习率（较高）
target_update_freq = 1000     # 目标网络更新频率
预计时间 = 4-6小时
目标分数 = 18-21

特点:
- 最简单的Atari游戏
- 收敛快，约1000 episodes可见效果
- 使用稍高学习率加速训练
```

#### 2. **Breakout-v5** 🧱
```python
episodes = 5,000              # 训练轮数
learning_rate = 1e-4          # 学习率
target_update_freq = 1000     # 目标网络更新频率
预计时间 = 10-15小时
目标分数 = 300-400

特点:
- 中等难度
- 需要学习控制板移动和击球策略
- 可能在2000-3000 episodes后开始打穿砖块
```

#### 3. **Boxing-v5** 🥊
```python
episodes = 3,000              # 训练轮数
learning_rate = 1e-4          # 学习率
target_update_freq = 1000     # 目标网络更新频率
预计时间 = 6-10小时
目标分数 = 70-90

特点:
- 对抗类游戏
- 需要学习进攻和防守
- 比Pong复杂但比Breakout简单
```

#### 4. **VideoPinball-v5** 🎯
```python
episodes = 8,000              # 训练轮数
learning_rate = 1e-4          # 学习率
target_update_freq = 1000     # 目标网络更新频率
预计时间 = 15-20小时
目标分数 = 20,000+

特点:
- 最复杂的环境
- 需要精确控制和长期规划
- 可能需要5000+ episodes才能看到显著提升
```

---

## 🆚 **v5 vs v4 区别**

### Atari v5新特性
1. **环境名称变化**:
   - v4: `BreakoutNoFrameskip-v4`
   - v5: `ALE/Breakout-v5`

2. **默认参数**:
   - `frameskip=4` (内置帧跳跃)
   - `repeat_action_probability=0.25` (动作重复概率)
   - 更好的随机性，提高训练鲁棒性

3. **兼容性**:
   - v5需要 `gymnasium >= 0.28.0` 和 `ale-py >= 0.8.0`
   - 自动注册ALE环境

---

## 🚀 **训练方法**

### 方法1: 一键启动所有环境（推荐）
```bash
cd /home/honglianglu/hdd/AI3601RL/Proj
chmod +x train_dqn_v5.sh
./train_dqn_v5.sh
```

### 方法2: 单独训练某个环境
```bash
# 训练Pong
python run.py --env_name ALE/Pong-v5 --mode train

# 训练Breakout
python run.py --env_name ALE/Breakout-v5 --mode train

# 训练Boxing
python run.py --env_name ALE/Boxing-v5 --mode train

# 训练VideoPinball
python run.py --env_name ALE/VideoPinball-v5 --mode train
```

### 方法3: 后台训练（推荐用于长时间训练）
```bash
# 在后台训练Breakout
nohup python run.py --env_name ALE/Breakout-v5 --mode train > logs/breakout.log 2>&1 &

# 查看日志
tail -f logs/breakout.log
```

---

## 📈 **监控训练进度**

### 查看实时日志
```bash
# Pong
tail -f logs/pong_v5_training.log

# Breakout
tail -f logs/breakout_v5_training.log

# 查看最近20行
tail -20 logs/pong_v5_training.log
```

### 检查训练进度
```bash
# 查看最近的episode奖励
grep "Episode.*Reward" logs/pong_v5_training.log | tail -20

# 查看评估结果
grep "评估" logs/pong_v5_training.log
```

### 检查进程状态
```bash
# 查看所有训练进程
ps aux | grep 'run.py'

# 停止某个训练
kill <PID>

# 停止所有DQN训练
pkill -f "run.py.*ALE"
```

---

## 🎯 **性能基准**

### 预期学习曲线

#### Pong-v5
```
Episode 0-500:    -21 到 -10  (开始学习)
Episode 500-1000: -10 到 0    (能接到球)
Episode 1000-1500: 0 到 10   (开始得分)
Episode 1500-2000: 10 到 18+ (接近最优)
```

#### Breakout-v5
```
Episode 0-1000:   0-5分       (随机探索)
Episode 1000-2000: 5-50分     (学会击球)
Episode 2000-3000: 50-150分   (稳定击球)
Episode 3000-5000: 150-300分+ (开始打穿)
```

#### Boxing-v5
```
Episode 0-500:    负分        (被打)
Episode 500-1500: 0-30分      (学会防守)
Episode 1500-2500: 30-60分    (攻防平衡)
Episode 2500-3000: 60-80分+   (掌握策略)
```

#### VideoPinball-v5
```
Episode 0-2000:   0-5000分    (探索)
Episode 2000-4000: 5000-10000 (基本控制)
Episode 4000-6000: 10000-15000 (稳定得分)
Episode 6000-8000: 15000-20000+ (熟练)
```

---

## 🔧 **故障排查**

### 问题1: 环境找不到
```
错误: gymnasium.error.NameNotFound: Environment ALE/Pong-v5 doesn't exist
解决: pip install ale-py gymnasium[atari]
```

### 问题2: 训练不收敛
```
症状: 奖励长时间不提升
可能原因:
1. 学习率太高 → 降低到5e-5
2. epsilon衰减太快 → 增加训练episodes
3. 经验池太小 → 增加buffer_size

解决: 调整超参数或增加训练时间
```

### 问题3: 显存不足
```
错误: CUDA out of memory
解决:
1. 减小batch_size (32 → 16)
2. 使用CPU训练 (删除.cuda()调用)
3. 减小buffer_size
```

---

## 💾 **模型保存和评估**

### 模型保存位置
```
outputs/models/DQN_<env_name>_<timestamp>/
├── DQN_<env_name>_best.pth      # 最佳模型
├── DQN_<env_name>_ep500.pth     # 检查点
├── DQN_<env_name>_ep1000.pth
└── DQN_<env_name>_final.pth     # 最终模型
```

### 评估模型
```bash
# 评估最佳模型
python run.py --env_name ALE/Pong-v5 --mode eval \
  --model_path outputs/models/DQN_ALE_Pong-v5_<timestamp>/DQN_ALE_Pong-v5_best.pth \
  --save_video

# 评估并保存10个episode
python run.py --env_name ALE/Breakout-v5 --mode eval \
  --model_path outputs/models/DQN_ALE_Breakout-v5_<timestamp>/DQN_ALE_Breakout-v5_best.pth \
  --num_eval_episodes 10 --save_video
```

---

## 📚 **参考资料**

1. **DQN原论文**: Mnih et al. (2015) - Human-level control through deep reinforcement learning
2. **Gymnasium文档**: https://gymnasium.farama.org/
3. **ALE文档**: https://github.com/mgbellemare/Arcade-Learning-Environment

---

## ✅ **快速检查清单**

开始训练前检查:
- [ ] 已安装必要依赖 (`pip install ale-py gymnasium[atari]`)
- [ ] 已创建logs目录 (`mkdir -p logs`)
- [ ] 已给脚本执行权限 (`chmod +x train_dqn_v5.sh`)
- [ ] 确认有足够磁盘空间（至少10GB）
- [ ] 确认训练时间安排（总计40-50小时）

训练中检查:
- [ ] 定期查看日志确认训练正常
- [ ] 监控奖励是否有提升趋势
- [ ] 检查进程是否仍在运行
- [ ] 关注磁盘空间使用

训练后:
- [ ] 评估所有保存的模型
- [ ] 保存训练曲线和视频
- [ ] 记录最佳性能
- [ ] 备份最佳模型





















