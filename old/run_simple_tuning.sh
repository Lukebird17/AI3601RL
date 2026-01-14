#!/bin/bash
# 简化版超参数调优脚本 - 使用run.py直接训练

set -e  # 遇到错误立即退出

echo "========================================="
echo "🎯 简化版超参数调优实验"
echo "========================================="
echo ""
echo "实验设计:"
echo "- DQN on Pong: Learning Rate (3 values) + Batch Size (3 values)"
echo "- PPO on Hopper: Learning Rate (3 values) + Batch Size (3 values)"
echo "- 总计: 12个实验"
echo "- 预计时间: 8-11小时"
echo ""

# 创建输出目录
TUNING_DIR="outputs/hyperparameter_tuning"
mkdir -p "$TUNING_DIR"

# ============================================
# Part 1: DQN on Pong - Learning Rate
# ============================================
echo "========================================="
echo "📊 Part 1/4: DQN Learning Rate on Pong"
echo "========================================="
echo ""

DQN_LR_DIR="$TUNING_DIR/dqn/pong/learning_rate"
mkdir -p "$DQN_LR_DIR"

# LR = 1e-3
echo "[1/3] Training with LR=1e-3..."
python run.py \
    --env_name PongNoFrameskip-v4 \
    --num_episodes 500 \
    --learning_rate 0.001 \
    --batch_size 32 \
    | tee "$DQN_LR_DIR/lr_1e-3.log"

# LR = 1e-4 (baseline)
echo "[2/3] Training with LR=1e-4 (baseline)..."
python run.py \
    --env_name PongNoFrameskip-v4 \
    --num_episodes 500 \
    --learning_rate 0.0001 \
    --batch_size 32 \
    | tee "$DQN_LR_DIR/lr_1e-4.log"

# LR = 1e-5
echo "[3/3] Training with LR=1e-5..."
python run.py \
    --env_name PongNoFrameskip-v4 \
    --num_episodes 500 \
    --learning_rate 0.00001 \
    --batch_size 32 \
    | tee "$DQN_LR_DIR/lr_1e-5.log"

echo "✅ Part 1 完成！"
echo ""

# ============================================
# Part 2: DQN on Pong - Batch Size
# ============================================
echo "========================================="
echo "📊 Part 2/4: DQN Batch Size on Pong"
echo "========================================="
echo ""

DQN_BS_DIR="$TUNING_DIR/dqn/pong/batch_size"
mkdir -p "$DQN_BS_DIR"

# BS = 16
echo "[1/3] Training with Batch Size=16..."
python run.py \
    --env_name PongNoFrameskip-v4 \
    --num_episodes 500 \
    --learning_rate 0.0001 \
    --batch_size 16 \
    | tee "$DQN_BS_DIR/bs_16.log"

# BS = 32 (baseline)
echo "[2/3] Training with Batch Size=32 (baseline)..."
python run.py \
    --env_name PongNoFrameskip-v4 \
    --num_episodes 500 \
    --learning_rate 0.0001 \
    --batch_size 32 \
    | tee "$DQN_BS_DIR/bs_32.log"

# BS = 64
echo "[3/3] Training with Batch Size=64..."
python run.py \
    --env_name PongNoFrameskip-v4 \
    --num_episodes 500 \
    --learning_rate 0.0001 \
    --batch_size 64 \
    | tee "$DQN_BS_DIR/bs_64.log"

echo "✅ Part 2 完成！"
echo ""

# ============================================
# Part 3: PPO on Hopper - Learning Rate
# ============================================
echo "========================================="
echo "📊 Part 3/4: PPO Learning Rate on Hopper"
echo "========================================="
echo ""

PPO_LR_DIR="$TUNING_DIR/ppo/hopper/learning_rate"
mkdir -p "$PPO_LR_DIR"

# LR = 1e-3
echo "[1/3] Training with LR=1e-3..."
python run.py \
    --env_name Hopper-v4 \
    --num_episodes 5000 \
    --learning_rate 0.001 \
    --batch_size 64 \
    | tee "$PPO_LR_DIR/lr_1e-3.log"

# LR = 3e-4 (baseline)
echo "[2/3] Training with LR=3e-4 (baseline)..."
python run.py \
    --env_name Hopper-v4 \
    --num_episodes 5000 \
    --learning_rate 0.0003 \
    --batch_size 64 \
    | tee "$PPO_LR_DIR/lr_3e-4.log"

# LR = 1e-4
echo "[3/3] Training with LR=1e-4..."
python run.py \
    --env_name Hopper-v4 \
    --num_episodes 5000 \
    --learning_rate 0.0001 \
    --batch_size 64 \
    | tee "$PPO_LR_DIR/lr_1e-4.log"

echo "✅ Part 3 完成！"
echo ""

# ============================================
# Part 4: PPO on Hopper - Batch Size
# ============================================
echo "========================================="
echo "📊 Part 4/4: PPO Batch Size on Hopper"
echo "========================================="
echo ""

PPO_BS_DIR="$TUNING_DIR/ppo/hopper/batch_size"
mkdir -p "$PPO_BS_DIR"

# BS = 32
echo "[1/3] Training with Batch Size=32..."
python run.py \
    --env_name Hopper-v4 \
    --num_episodes 5000 \
    --learning_rate 0.0003 \
    --batch_size 32 \
    | tee "$PPO_BS_DIR/bs_32.log"

# BS = 64 (baseline)
echo "[2/3] Training with Batch Size=64 (baseline)..."
python run.py \
    --env_name Hopper-v4 \
    --num_episodes 5000 \
    --learning_rate 0.0003 \
    --batch_size 64 \
    | tee "$PPO_BS_DIR/bs_64.log"

# BS = 128
echo "[3/3] Training with Batch Size=128..."
python run.py \
    --env_name Hopper-v4 \
    --num_episodes 5000 \
    --learning_rate 0.0003 \
    --batch_size 128 \
    | tee "$PPO_BS_DIR/bs_128.log"

echo "✅ Part 4 完成！"
echo ""

# ============================================
# 总结
# ============================================
echo "========================================="
echo "🎉 所有调优实验完成！"
echo "========================================="
echo ""
echo "实验结果保存在: $TUNING_DIR"
echo ""
echo "下一步:"
echo "1. 检查训练日志和模型"
echo "2. 运行可视化脚本分析结果"
echo "3. 将结果添加到报告中"
echo ""
echo "💡 运行可视化:"
echo "   python visualize_tuning_results.py --algo dqn --env PongNoFrameskip-v4"
echo "   python visualize_tuning_results.py --algo ppo --env Hopper-v4"
echo ""
