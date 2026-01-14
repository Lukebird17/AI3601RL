#!/bin/bash
# 自动评估所有环境的best model脚本

echo "======================================================"
echo "🎯 自动评估所有环境的Best Model"
echo "======================================================"
echo ""

# 设置参数
NUM_EPISODES=10
SAVE_VIDEO=""

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --num_episodes)
            NUM_EPISODES="$2"
            shift 2
            ;;
        --save_video)
            SAVE_VIDEO="--save_video"
            shift
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

echo "评估配置:"
echo "  每个环境评估: $NUM_EPISODES episodes"
echo "  保存视频: $([ -n "$SAVE_VIDEO" ] && echo "是" || echo "否")"
echo ""
echo "======================================================"
echo ""

# 统计变量
TOTAL=0
SUCCESS=0
FAILED=0

# 定义评估函数
evaluate_env() {
    local ENV_NAME=$1
    local ALGO=$2
    
    # 标准化环境名称（移除ALE/）
    local NORMALIZED_NAME=${ENV_NAME#ALE/}
    
    # 查找best model（尝试多个可能的路径）
    local MODEL_PATH=""
    
    # 格式1：新格式，带算法前缀
    if [ -f "outputs/models/${ALGO}_${NORMALIZED_NAME}/${ALGO}_${NORMALIZED_NAME}_best.pth" ]; then
        MODEL_PATH="outputs/models/${ALGO}_${NORMALIZED_NAME}/${ALGO}_${NORMALIZED_NAME}_best.pth"
    # 格式2：旧格式，不带算法前缀
    elif [ -f "outputs/models/${NORMALIZED_NAME}/${NORMALIZED_NAME}_best.pth" ]; then
        MODEL_PATH="outputs/models/${NORMALIZED_NAME}/${NORMALIZED_NAME}_best.pth"
    # 格式3：带时间戳的目录（如 DQN_Pong-v5_20251228_172326）
    else
        # 查找匹配的目录
        for dir in outputs/models/${ALGO}_${NORMALIZED_NAME}*; do
            if [ -d "$dir" ] && [ -f "$dir/${ALGO}_${NORMALIZED_NAME}_best.pth" ]; then
                MODEL_PATH="$dir/${ALGO}_${NORMALIZED_NAME}_best.pth"
                break
            fi
        done
    fi
    
    if [ -z "$MODEL_PATH" ]; then
        echo "⚠️  跳过 $ENV_NAME: 未找到模型"
        ((FAILED++))
        return 1
    fi
    
    echo ""
    echo "【评估】$ENV_NAME"
    echo "模型: $MODEL_PATH"
    
    # 运行评估
    python run.py --env_name "$ENV_NAME" --mode eval \
        --model_path "$MODEL_PATH" \
        --num_eval_episodes $NUM_EPISODES \
        $SAVE_VIDEO
    
    if [ $? -eq 0 ]; then
        echo "✅ $ENV_NAME 评估完成"
        ((SUCCESS++))
        return 0
    else
        echo "❌ $ENV_NAME 评估失败"
        ((FAILED++))
        return 1
    fi
}

# Atari v4环境（DQN）
echo "======================================================"
echo "📍 评估 Atari v4 环境 (DQN)"
echo "======================================================"

ATARI_V4_ENVS=(
    "BreakoutNoFrameskip-v4"
    "PongNoFrameskip-v4"
    "BoxingNoFrameskip-v4"
    "VideoPinballNoFrameskip-v4"
)

for env in "${ATARI_V4_ENVS[@]}"; do
    ((TOTAL++))
    evaluate_env "$env" "DQN"
done

# Atari v5环境（DQN）
echo ""
echo "======================================================"
echo "📍 评估 Atari v5 环境 (DQN)"
echo "======================================================"

ATARI_V5_ENVS=(
    "ALE/Breakout-v5"
    "ALE/Pong-v5"
    "ALE/Boxing-v5"
    "ALE/VideoPinball-v5"
)

for env in "${ATARI_V5_ENVS[@]}"; do
    ((TOTAL++))
    evaluate_env "$env" "DQN"
done

# MuJoCo环境（PPO）
echo ""
echo "======================================================"
echo "📍 评估 MuJoCo 环境 (PPO)"
echo "======================================================"

MUJOCO_ENVS=(
    "Hopper-v4"
    "HalfCheetah-v4"
    "Ant-v4"
    "Humanoid-v4"
)

for env in "${MUJOCO_ENVS[@]}"; do
    ((TOTAL++))
    evaluate_env "$env" "PPO"
done

# 打印总结
echo ""
echo "======================================================"
echo "📊 评估总结"
echo "======================================================"
echo "总环境数: $TOTAL"
echo "成功评估: $SUCCESS"
echo "失败/跳过: $FAILED"
echo "成功率: $(echo "scale=1; $SUCCESS * 100 / $TOTAL" | bc)%"
echo "======================================================"
echo ""
echo "✨ 所有评估完成！"
echo ""
echo "评估结果保存在:"
echo "  - outputs/evaluation/DQN_*/evaluation_results.png"
echo "  - outputs/evaluation/PPO_*/evaluation_results.png"
if [ -n "$SAVE_VIDEO" ]; then
    echo "  - outputs/videos/DQN_*/"
    echo "  - outputs/videos/PPO_*/"
fi
echo "======================================================"

