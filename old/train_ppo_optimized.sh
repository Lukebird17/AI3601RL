#!/bin/bash
# PPO优化训练脚本 - 修复Hopper和Humanoid不动的问题

echo "======================================================"
echo "PPO优化训练 - 解决智能体不动问题"
echo "======================================================"
echo ""
echo "优化措施："
echo "1. 使用标准PPO学习率 3e-4"
echo "2. 降低batch size到256-512，增加更新频率"
echo "3. 禁用奖励归一化，避免信号扭曲"
echo "4. 改进网络初始化（正交初始化）"
echo "5. 优化动作标准差初始化"
echo "6. 合适的熵系数保证探索"
echo ""
echo "======================================================"

# Hopper - 快速测试（100 episodes看效果）
echo ""
echo "【测试1】Hopper-v4 快速测试 (100 episodes)"
echo "预期：奖励应该快速增长，智能体应该向前跳跃"
python run.py --env_name Hopper-v4 --mode train --num_episodes 100

# 如果Hopper测试成功，继续训练
echo ""
read -p "Hopper测试是否成功？(y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo ""
    echo "【训练1】Hopper-v4 完整训练 (5000 episodes)"
    python run.py --env_name Hopper-v4 --mode train --num_episodes 5000
    
    echo ""
    echo "【训练2】HalfCheetah-v4 (3000 episodes)"
    python run.py --env_name HalfCheetah-v4 --mode train --num_episodes 3000
    
    echo ""
    echo "【训练3】Ant-v4 (5000 episodes)"
    python run.py --env_name Ant-v4 --mode train --num_episodes 5000
    
    echo ""
    echo "【训练4】Humanoid-v4 (20000 episodes, 可能需要很长时间)"
    python run.py --env_name Humanoid-v4 --mode train --num_episodes 20000
else
    echo "测试未通过，请检查配置"
fi

echo ""
echo "======================================================"
echo "训练完成！"
echo "======================================================"














