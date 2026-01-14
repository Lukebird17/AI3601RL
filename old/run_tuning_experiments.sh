#!/bin/bash
# 超参数调优完整流程脚本

echo "================================"
echo "🎯 开始超参数调优实验"
echo "================================"
echo ""

# 检查Python环境
if ! command -v python &> /dev/null; then
    echo "❌ 错误: 未找到Python"
    exit 1
fi

# 设置默认参数
MODE=${1:-"dry-run"}  # dry-run 或 run
ALGO=${2:-"all"}      # dqn, ppo, 或 all

echo "模式: $MODE"
echo "算法: $ALGO"
echo ""

# ============================================
# 第1步: DQN调优 (如果需要)
# ============================================
if [ "$ALGO" == "dqn" ] || [ "$ALGO" == "all" ]; then
    echo "================================"
    echo "📊 DQN超参数调优"
    echo "================================"
    echo ""
    
    if [ "$MODE" == "dry-run" ]; then
        echo "🔍 Dry run - 显示DQN实验计划"
        python tune_dqn_hyperparams.py --param all --dry-run
    else
        echo "🚀 开始DQN调优实验..."
        
        # 先测试learning_rate (最重要的参数)
        echo ""
        echo "1/4: 测试 Learning Rate..."
        python tune_dqn_hyperparams.py --param learning_rate
        
        echo ""
        echo "2/4: 测试 Batch Size..."
        python tune_dqn_hyperparams.py --param batch_size
        
        echo ""
        echo "3/4: 测试 Epsilon Decay..."
        python tune_dqn_hyperparams.py --param epsilon_decay
        
        echo ""
        echo "4/4: 测试 Target Update Frequency..."
        python tune_dqn_hyperparams.py --param target_update_freq
        
        echo ""
        echo "✅ DQN调优完成！"
        
        # 生成可视化
        echo ""
        echo "📈 生成DQN可视化..."
        python visualize_tuning_results.py --algo dqn --env PongNoFrameskip-v4
        python visualize_tuning_results.py --algo dqn --env BreakoutNoFrameskip-v4
    fi
    echo ""
fi

# ============================================
# 第2步: PPO调优 (如果需要)
# ============================================
if [ "$ALGO" == "ppo" ] || [ "$ALGO" == "all" ]; then
    echo "================================"
    echo "📊 PPO超参数调优"
    echo "================================"
    echo ""
    
    if [ "$MODE" == "dry-run" ]; then
        echo "🔍 Dry run - 显示PPO实验计划"
        python tune_ppo_hyperparams.py --param all --dry-run
    else
        echo "🚀 开始PPO调优实验..."
        
        # 先测试learning_rate (最重要的参数)
        echo ""
        echo "1/4: 测试 Learning Rate..."
        python tune_ppo_hyperparams.py --param learning_rate
        
        echo ""
        echo "2/4: 测试 Batch Size..."
        python tune_ppo_hyperparams.py --param batch_size
        
        echo ""
        echo "3/4: 测试 Entropy Coefficient..."
        python tune_ppo_hyperparams.py --param entropy_coef
        
        echo ""
        echo "4/4: 测试 Clip Range..."
        python tune_ppo_hyperparams.py --param clip_epsilon
        
        echo ""
        echo "✅ PPO调优完成！"
        
        # 生成可视化
        echo ""
        echo "📈 生成PPO可视化..."
        python visualize_tuning_results.py --algo ppo --env Hopper-v4
        python visualize_tuning_results.py --algo ppo --env HalfCheetah-v4
    fi
    echo ""
fi

# ============================================
# 总结
# ============================================
echo ""
echo "================================"
echo "🎉 超参数调优流程完成！"
echo "================================"
echo ""

if [ "$MODE" == "dry-run" ]; then
    echo "💡 提示: 使用以下命令开始实际训练:"
    echo ""
    echo "  # 运行DQN调优:"
    echo "  ./run_tuning_experiments.sh run dqn"
    echo ""
    echo "  # 运行PPO调优:"
    echo "  ./run_tuning_experiments.sh run ppo"
    echo ""
    echo "  # 运行完整调优:"
    echo "  ./run_tuning_experiments.sh run all"
    echo ""
else
    echo "📊 实验结果保存在:"
    echo "   outputs/hyperparameter_tuning/"
    echo ""
    echo "📈 可视化结果保存在:"
    echo "   outputs/hyperparameter_tuning/dqn/visualizations/"
    echo "   outputs/hyperparameter_tuning/ppo/visualizations/"
    echo ""
    echo "💡 下一步: 将结果添加到报告中"
fi
