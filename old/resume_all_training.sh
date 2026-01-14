#!/bin/bash
#
# 批量续训脚本 - 从最佳模型继续训练所有环境
#
# 使用方法:
#   bash resume_all_training.sh
#

echo "=========================================="
echo "🔄 批量续训脚本"
echo "=========================================="
echo ""

# 项目目录
PROJECT_DIR="/data/14thdd/users/honglianglu/AI3601RL/Proj"
cd "$PROJECT_DIR"

# 定义环境和对应的模型
declare -A ENVS=(
    ["Hopper-v4"]="PPO_Hopper-v4_best.pth"
    ["HalfCheetah-v4"]="PPO_HalfCheetah-v4_best.pth"
    ["Ant-v4"]="PPO_Ant-v4_best.pth"
    ["Humanoid-v4"]="PPO_Humanoid-v4_best.pth"
    ["BreakoutNoFrameskip-v4"]="DQN_BreakoutNoFrameskip-v4_best.pth"
)

# 检查现有模型并提供续训命令
echo "📊 检查现有模型..."
echo ""

for env_name in "${!ENVS[@]}"; do
    model_file="${ENVS[$env_name]}"
    model_path="Proj/models/$model_file"
    
    if [ -f "$model_path" ]; then
        echo "✓ 发现模型: $env_name"
        echo "  文件: $model_path"
        
        # 显示模型信息（如果有check_model_progress.py）
        if [ -f "check_model_progress.py" ]; then
            python check_model_progress.py "$model_path" 2>/dev/null | grep -E "(Episodes|Steps|奖励)" | sed 's/^/  /'
        fi
        
        echo ""
    else
        echo "✗ 未找到模型: $env_name"
        echo "  期望路径: $model_path"
        echo ""
    fi
done

echo "=========================================="
echo "💡 续训命令示例"
echo "=========================================="
echo ""

# 为每个环境生成续训命令
for env_name in "${!ENVS[@]}"; do
    model_file="${ENVS[$env_name]}"
    model_path="Proj/models/$model_file"
    
    if [ -f "$model_path" ]; then
        screen_name=$(echo "$env_name" | tr '[:upper:]' '[:lower:]' | sed 's/-v[0-9]//g')
        
        echo "# $env_name"
        echo "screen -dmS ${screen_name}_resume bash -c 'cd $PROJECT_DIR && python run.py --env_name $env_name --mode train --resume ./$model_path; exec bash'"
        echo ""
    fi
done

echo "=========================================="
echo "🚀 一键启动所有续训（后台运行）"
echo "=========================================="
echo ""
echo "运行以下命令启动所有环境的续训："
echo ""

# 生成一键启动脚本
cat > /tmp/start_all_resume.sh << 'EOF'
#!/bin/bash
PROJECT_DIR="/data/14thdd/users/honglianglu/AI3601RL/Proj"
cd "$PROJECT_DIR"

# Hopper
if [ -f "Proj/models/PPO_Hopper-v4_best.pth" ]; then
    echo "启动 Hopper-v4 续训..."
    screen -dmS hopper_resume bash -c "cd $PROJECT_DIR && python run.py --env_name Hopper-v4 --mode train --resume ./Proj/models/PPO_Hopper-v4_best.pth; exec bash"
fi

# HalfCheetah
if [ -f "Proj/models/PPO_HalfCheetah-v4_best.pth" ]; then
    echo "启动 HalfCheetah-v4 续训..."
    screen -dmS cheetah_resume bash -c "cd $PROJECT_DIR && python run.py --env_name HalfCheetah-v4 --mode train --resume ./Proj/models/PPO_HalfCheetah-v4_best.pth; exec bash"
fi

# Ant
if [ -f "Proj/models/PPO_Ant-v4_best.pth" ]; then
    echo "启动 Ant-v4 续训..."
    screen -dmS ant_resume bash -c "cd $PROJECT_DIR && python run.py --env_name Ant-v4 --mode train --resume ./Proj/models/PPO_Ant-v4_best.pth; exec bash"
fi

# Humanoid
if [ -f "Proj/models/PPO_Humanoid-v4_best.pth" ]; then
    echo "启动 Humanoid-v4 续训..."
    screen -dmS humanoid_resume bash -c "cd $PROJECT_DIR && python run.py --env_name Humanoid-v4 --mode train --resume ./Proj/models/PPO_Humanoid-v4_best.pth; exec bash"
fi

# Breakout
if [ -f "Proj/models/DQN_BreakoutNoFrameskip-v4_best.pth" ]; then
    echo "启动 BreakoutNoFrameskip-v4 续训..."
    screen -dmS breakout_resume bash -c "cd $PROJECT_DIR && python run.py --env_name BreakoutNoFrameskip-v4 --mode train --resume ./Proj/models/DQN_BreakoutNoFrameskip-v4_best.pth; exec bash"
fi

echo ""
echo "✓ 所有续训任务已启动！"
echo ""
echo "查看运行中的训练："
echo "  screen -ls"
echo ""
echo "进入某个训练会话："
echo "  screen -r hopper_resume"
echo "  screen -r cheetah_resume"
echo "  screen -r ant_resume"
echo "  screen -r humanoid_resume"
echo "  screen -r breakout_resume"
EOF

chmod +x /tmp/start_all_resume.sh

echo "bash /tmp/start_all_resume.sh"
echo ""
echo "或者执行:"
echo "  bash $0 --start"
echo ""

# 如果带--start参数，直接启动
if [ "$1" == "--start" ]; then
    echo "=========================================="
    echo "🚀 正在启动所有续训任务..."
    echo "=========================================="
    echo ""
    bash /tmp/start_all_resume.sh
fi






















