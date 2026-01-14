#!/bin/bash
# 监控PPO训练进度 - 特别关注episode长度的增长

echo "=========================================="
echo "📊 PPO训练进度监控"
echo "=========================================="
echo ""

# 检查Ant训练进度
if [ -f "outputs/results/logs/PPO_Ant-v4_*/PPO_Ant-v4_*_training.csv" ]; then
    ANT_LOG=$(ls -t outputs/results/logs/PPO_Ant-v4_*/PPO_Ant-v4_*_training.csv 2>/dev/null | head -1)
    if [ -f "$ANT_LOG" ]; then
        echo "🐜 Ant-v4 进度:"
        echo "----------------------------------------"
        
        # 最近100个episodes的统计
        tail -100 "$ANT_LOG" | awk -F',' '
        NR>1 {
            ep=$1; reward=$2; length=$3
            sum_reward+=$2; sum_length+=$3; count++
        }
        END {
            if(count>0) {
                printf "  最近100个episodes:\n"
                printf "    平均奖励: %.2f\n", sum_reward/count
                printf "    平均长度: %.0f 步\n", sum_length/count
                printf "    总episodes: %d\n", ep
            }
        }'
        
        # 显示episode长度趋势
        echo ""
        echo "  Episode长度趋势（最近20个）:"
        tail -20 "$ANT_LOG" | awk -F',' 'NR>1 {printf "    Ep %s: %s步 (奖励: %.2f)\n", $1, $3, $2}'
        echo ""
    fi
fi

# 检查Humanoid训练进度
if [ -f "outputs/results/logs/PPO_Humanoid-v4_*/PPO_Humanoid-v4_*_training.csv" ]; then
    HUMANOID_LOG=$(ls -t outputs/results/logs/PPO_Humanoid-v4_*/PPO_Humanoid-v4_*_training.csv 2>/dev/null | head -1)
    if [ -f "$HUMANOID_LOG" ]; then
        echo "🤖 Humanoid-v4 进度:"
        echo "----------------------------------------"
        
        # 最近100个episodes的统计
        tail -100 "$HUMANOID_LOG" | awk -F',' '
        NR>1 {
            ep=$1; reward=$2; length=$3
            sum_reward+=$2; sum_length+=$3; count++
        }
        END {
            if(count>0) {
                printf "  最近100个episodes:\n"
                printf "    平均奖励: %.2f\n", sum_reward/count
                printf "    平均长度: %.0f 步\n", sum_length/count
                printf "    总episodes: %d\n", ep
            }
        }'
        
        # 显示episode长度趋势
        echo ""
        echo "  Episode长度趋势（最近20个）:"
        tail -20 "$HUMANOID_LOG" | awk -F',' 'NR>1 {printf "    Ep %s: %s步 (奖励: %.2f)\n", $1, $3, $2}'
        echo ""
    fi
fi

# 检查Hopper训练进度
if [ -f "outputs/results/logs/PPO_Hopper-v4_*/PPO_Hopper-v4_*_training.csv" ]; then
    HOPPER_LOG=$(ls -t outputs/results/logs/PPO_Hopper-v4_*/PPO_Hopper-v4_*_training.csv 2>/dev/null | head -1)
    if [ -f "$HOPPER_LOG" ]; then
        echo "🏃 Hopper-v4 进度:"
        echo "----------------------------------------"
        tail -100 "$HOPPER_LOG" | awk -F',' '
        NR>1 {sum_reward+=$2; count++; ep=$1}
        END {
            if(count>0) {
                printf "  最近100个episodes平均奖励: %.2f\n", sum_reward/count
                printf "  总episodes: %d\n", ep
            }
        }'
        echo ""
    fi
fi

# 检查HalfCheetah训练进度
if [ -f "outputs/results/logs/PPO_HalfCheetah-v4_*/PPO_HalfCheetah-v4_*_training.csv" ]; then
    CHEETAH_LOG=$(ls -t outputs/results/logs/PPO_HalfCheetah-v4_*/PPO_HalfCheetah-v4_*_training.csv 2>/dev/null | head -1)
    if [ -f "$CHEETAH_LOG" ]; then
        echo "🐆 HalfCheetah-v4 进度:"
        echo "----------------------------------------"
        tail -100 "$CHEETAH_LOG" | awk -F',' '
        NR>1 {sum_reward+=$2; count++; ep=$1}
        END {
            if(count>0) {
                printf "  最近100个episodes平均奖励: %.2f\n", sum_reward/count
                printf "  总episodes: %d\n", ep
            }
        }'
        echo ""
    fi
fi

echo "=========================================="
echo ""
echo "💡 判断标准:"
echo "  ✓ Ant episode长度增加 (8步 → 50步 → 200步 → 500步+)"
echo "  ✓ Humanoid episode长度增加 (80步 → 200步 → 500步+)"
echo "  ✓ 奖励逐渐提升（可能初期是负值，但绝对值变小也是进步）"
echo ""
echo "⚠️  如果训练1000+ episodes后episode长度仍未增加："
echo "     可能需要进一步调整配置"
echo ""





















