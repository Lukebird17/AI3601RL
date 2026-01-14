#!/bin/bash
# 优化配置的PPO训练脚本 - 四个MuJoCo环境
# 基于最佳实践和研究成果

echo "=========================================="
echo "🚀 开始训练所有PPO环境（优化版配置）"
echo "=========================================="
echo ""

# 项目根目录
cd /home/honglianglu/hdd/AI3601RL/Proj

# 训练配置说明
echo "📋 优化训练配置（基于问题分析）:"
echo ""
echo "  🏃 Hopper-v4:"
echo "     lr=1e-3, batch=2048, episodes=10000"
echo "     normalize_reward=True, entropy=0.01"
echo ""
echo "  🐆 HalfCheetah-v4:"
echo "     lr=1e-4, batch=1024, episodes=10000"
echo "     normalize_reward=True, entropy=0.02"
echo ""
echo "  🐜 Ant-v4 (重点优化):"
echo "     lr=1e-4, batch=2048, episodes=20000"
echo "     ⚠️  normalize_reward=FALSE (禁用归一化)"
echo "     entropy=0.05 (5倍探索增强)"
echo ""
echo "  🤖 Humanoid-v4 (重点优化):"
echo "     lr=1e-4, batch=4096, episodes=30000"
echo "     ⚠️  normalize_reward=FALSE (禁用归一化)"
echo "     entropy=0.05 (5倍探索增强)"
echo ""
echo "预计训练时间: Hopper/HalfCheetah 6-8h, Ant 10-12h, Humanoid 15-20h"
echo "=========================================="
echo ""

# 等待用户确认
sleep 2

# 1. 训练 Hopper-v4 (相对简单，先训练)
echo "🏃 [1/4] 开始训练 Hopper-v4..."
python run.py --env_name Hopper-v4 --mode train > logs/hopper_training_optimized.log 2>&1 &
HOPPER_PID=$!
echo "  ✓ Hopper训练已启动 (PID: $HOPPER_PID)"
sleep 5

# 2. 训练 HalfCheetah-v4 (中等难度)
echo "🐆 [2/4] 开始训练 HalfCheetah-v4..."
python run.py --env_name HalfCheetah-v4 --mode train > logs/halfcheetah_training_optimized.log 2>&1 &
CHEETAH_PID=$!
echo "  ✓ HalfCheetah训练已启动 (PID: $CHEETAH_PID)"
sleep 5

# 3. 训练 Ant-v4 (复杂环境)
echo "🐜 [3/4] 开始训练 Ant-v4..."
python run.py --env_name Ant-v4 --mode train > logs/ant_training_optimized.log 2>&1 &
ANT_PID=$!
echo "  ✓ Ant训练已启动 (PID: $ANT_PID)"
sleep 5

# 4. 训练 Humanoid-v4 (最复杂)
echo "🤖 [4/4] 开始训练 Humanoid-v4..."
python run.py --env_name Humanoid-v4 --mode train > logs/humanoid_training_optimized.log 2>&1 &
HUMANOID_PID=$!
echo "  ✓ Humanoid训练已启动 (PID: $HUMANOID_PID)"

echo ""
echo "=========================================="
echo "✅ 所有训练任务已启动！"
echo "=========================================="
echo ""
echo "📊 进程信息:"
echo "  Hopper:      PID $HOPPER_PID"
echo "  HalfCheetah: PID $CHEETAH_PID"
echo "  Ant:         PID $ANT_PID"
echo "  Humanoid:    PID $HUMANOID_PID"
echo ""
echo "📝 日志文件:"
echo "  logs/hopper_training_optimized.log"
echo "  logs/halfcheetah_training_optimized.log"
echo "  logs/ant_training_optimized.log"
echo "  logs/humanoid_training_optimized.log"
echo ""
echo "💡 监控命令:"
echo "  tail -f logs/hopper_training_optimized.log"
echo "  tail -f logs/halfcheetah_training_optimized.log"
echo "  tail -f logs/ant_training_optimized.log"
echo "  tail -f logs/humanoid_training_optimized.log"
echo ""
echo "🔍 检查进程状态:"
echo "  ps aux | grep 'run.py'"
echo ""
echo "⏹️  停止所有训练:"
echo "  kill $HOPPER_PID $CHEETAH_PID $ANT_PID $HUMANOID_PID"
echo ""
echo "=========================================="

# 保存PID到文件
mkdir -p logs
echo "$HOPPER_PID" > logs/hopper_pid.txt
echo "$CHEETAH_PID" > logs/cheetah_pid.txt
echo "$ANT_PID" > logs/ant_pid.txt
echo "$HUMANOID_PID" > logs/humanoid_pid.txt

echo "✓ PIDs已保存到 logs/*_pid.txt"
echo ""

