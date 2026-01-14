#!/bin/bash
# DQN训练脚本 - 4个Atari v5环境
# 优化配置用于ALE/Gymnasium v5版本

echo "=========================================="
echo "🎮 开始训练DQN - Atari v5环境"
echo "=========================================="
echo ""

# 项目根目录
cd /home/honglianglu/hdd/AI3601RL/Proj

# 训练配置说明
echo "📋 DQN训练配置（Atari v5）:"
echo ""
echo "  🏓 Pong-v5:"
echo "     episodes=2000, lr=2.5e-4"
echo "     预计时间: 4-6小时"
echo "     目标分数: 18-21"
echo ""
echo "  🧱 Breakout-v5:"
echo "     episodes=5000, lr=1e-4"
echo "     预计时间: 10-15小时"
echo "     目标分数: 300-400"
echo ""
echo "  🥊 Boxing-v5:"
echo "     episodes=3000, lr=1e-4"
echo "     预计时间: 6-10小时"
echo "     目标分数: 70-90"
echo ""
echo "  🎯 VideoPinball-v5:"
echo "     episodes=8000, lr=1e-4"
echo "     预计时间: 15-20小时"
echo "     目标分数: 20000+"
echo ""
echo "=========================================="
echo ""
echo "💡 v5版本特点:"
echo "  - frameskip=4 (内置)"
echo "  - repeat_action_probability=0.25"
echo "  - 更好的随机性和鲁棒性"
echo ""
echo "=========================================="
echo ""

# 创建日志目录
mkdir -p logs

# 等待用户确认
sleep 2

# 1. 训练 Pong-v5 (最简单，先训练)
echo "🏓 [1/4] 开始训练 ALE/Pong-v5..."
nohup python run.py --env_name ALE/Pong-v5 --mode train > logs/pong_v5_training.log 2>&1 &
PONG_PID=$!
echo "  ✓ Pong训练已启动 (PID: $PONG_PID)"
sleep 5

# 2. 训练 Breakout-v5 (中等难度)
echo "🧱 [2/4] 开始训练 ALE/Breakout-v5..."
nohup python run.py --env_name ALE/Breakout-v5 --mode train > logs/breakout_v5_training.log 2>&1 &
BREAKOUT_PID=$!
echo "  ✓ Breakout训练已启动 (PID: $BREAKOUT_PID)"
sleep 5

# 3. 训练 Boxing-v5 (对抗游戏)
echo "🥊 [3/4] 开始训练 ALE/Boxing-v5..."
nohup python run.py --env_name ALE/Boxing-v5 --mode train > logs/boxing_v5_training.log 2>&1 &
BOXING_PID=$!
echo "  ✓ Boxing训练已启动 (PID: $BOXING_PID)"
sleep 5

# 4. 训练 VideoPinball-v5 (复杂游戏)
echo "🎯 [4/4] 开始训练 ALE/VideoPinball-v5..."
nohup python run.py --env_name ALE/VideoPinball-v5 --mode train > logs/videopinball_v5_training.log 2>&1 &
PINBALL_PID=$!
echo "  ✓ VideoPinball训练已启动 (PID: $PINBALL_PID)"

echo ""
echo "=========================================="
echo "✅ 所有DQN训练任务已启动！"
echo "=========================================="
echo ""
echo "📊 进程信息:"
echo "  Pong:        PID $PONG_PID"
echo "  Breakout:    PID $BREAKOUT_PID"
echo "  Boxing:      PID $BOXING_PID"
echo "  VideoPinball:PID $PINBALL_PID"
echo ""
echo "📝 日志文件:"
echo "  logs/pong_v5_training.log"
echo "  logs/breakout_v5_training.log"
echo "  logs/boxing_v5_training.log"
echo "  logs/videopinball_v5_training.log"
echo ""
echo "💡 监控命令:"
echo "  tail -f logs/pong_v5_training.log"
echo "  tail -f logs/breakout_v5_training.log"
echo "  tail -f logs/boxing_v5_training.log"
echo "  tail -f logs/videopinball_v5_training.log"
echo ""
echo "🔍 检查进程状态:"
echo "  ps aux | grep 'run.py'"
echo ""
echo "📈 监控训练进度:"
echo "  watch -n 60 'tail -20 logs/pong_v5_training.log'"
echo ""
echo "⏹️  停止所有训练:"
echo "  kill $PONG_PID $BREAKOUT_PID $BOXING_PID $PINBALL_PID"
echo ""
echo "=========================================="

# 保存PID到文件
echo "$PONG_PID" > logs/pong_v5_pid.txt
echo "$BREAKOUT_PID" > logs/breakout_v5_pid.txt
echo "$BOXING_PID" > logs/boxing_v5_pid.txt
echo "$PINBALL_PID" > logs/pinball_v5_pid.txt

echo "✓ PIDs已保存到 logs/*_v5_pid.txt"
echo ""
echo "🎯 预期性能目标:"
echo "  Pong:        18-21分"
echo "  Breakout:    300-400分"
echo "  Boxing:      70-90分"
echo "  VideoPinball:20000+分"
echo ""





















