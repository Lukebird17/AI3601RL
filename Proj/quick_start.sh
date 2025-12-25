#!/bin/bash

# 强化学习项目 - 快速开始脚本

echo "=========================================="
echo "强化学习项目 - 快速开始"
echo "=========================================="

# 检查Python版本
echo -e "\n检查Python版本..."
python --version

# 创建必要的目录
echo -e "\n创建必要的目录..."
mkdir -p Proj/models
mkdir -p Proj/results/logs
mkdir -p Proj/results/videos

# 安装依赖（如果需要）
echo -e "\n是否需要安装依赖? (y/n)"
read -r install_deps

if [ "$install_deps" = "y" ]; then
    echo "安装依赖包..."
    pip install -r requirements.txt
fi

# 测试安装
echo -e "\n测试环境配置..."
python test_installation.py

# 询问用户想要运行什么
echo -e "\n=========================================="
echo "请选择要运行的实验:"
echo "1. 训练DQN (Breakout)"
echo "2. 训练PPO (Hopper)"
echo "3. 对比实验"
echo "4. 仅测试环境"
echo "=========================================="
read -r choice

case $choice in
    1)
        echo -e "\n开始训练DQN on Breakout..."
        echo "这可能需要几个小时。训练将在后台运行。"
        echo "日志保存在: Proj/results/logs/"
        nohup python run.py --env_name BreakoutNoFrameskip-v4 --mode train --num_episodes 1000 > dqn_train.log 2>&1 &
        echo "训练已在后台启动！"
        echo "使用 'tail -f dqn_train.log' 查看训练进度"
        ;;
    2)
        echo -e "\n开始训练PPO on Hopper..."
        echo "这可能需要一段时间。训练将在后台运行。"
        echo "日志保存在: Proj/results/logs/"
        nohup python run.py --env_name Hopper-v4 --mode train --num_episodes 500 > ppo_train.log 2>&1 &
        echo "训练已在后台启动！"
        echo "使用 'tail -f ppo_train.log' 查看训练进度"
        ;;
    3)
        echo -e "\n开始对比实验..."
        echo "这将运行DQN和PPO的对比实验"
        nohup python compare_algorithms.py --dqn_episodes 1000 --ppo_episodes 500 > comparison.log 2>&1 &
        echo "对比实验已在后台启动！"
        echo "使用 'tail -f comparison.log' 查看进度"
        ;;
    4)
        echo -e "\n仅运行测试..."
        python test_installation.py
        ;;
    *)
        echo "无效的选择"
        ;;
esac

echo -e "\n=========================================="
echo "快速开始脚本执行完成"
echo "=========================================="

