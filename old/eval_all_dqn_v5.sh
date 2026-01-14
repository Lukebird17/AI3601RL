#!/bin/bash
# 评估所有DQN v5模型

echo "=========================================="
echo "🎮 评估所有DQN v5模型"
echo "=========================================="
echo ""

cd /home/honglianglu/hdd/AI3601RL/Proj

# 1. 评估Pong
echo "🏓 [1/4] 评估 Pong-v5..."
python run.py --env_name ALE/Pong-v5 --mode eval \
  --model_path outputs/models/DQN_ALE/Pong-v5/DQN_ALE/Pong-v5_best.pth \
  --num_eval_episodes 10 --save_video

echo ""
echo "✓ Pong评估完成"
echo ""

# 2. 评估Breakout
echo "🧱 [2/4] 评估 Breakout-v5..."
python run.py --env_name ALE/Breakout-v5 --mode eval \
  --model_path outputs/models/DQN_ALE/Breakout-v5/DQN_ALE/Breakout-v5_best.pth \
  --num_eval_episodes 10 --save_video

echo ""
echo "✓ Breakout评估完成"
echo ""

# 3. 评估Boxing
echo "🥊 [3/4] 评估 Boxing-v5..."
python run.py --env_name ALE/Boxing-v5 --mode eval \
  --model_path outputs/models/DQN_ALE/Boxing-v5/DQN_ALE/Boxing-v5_best.pth \
  --num_eval_episodes 10 --save_video

echo ""
echo "✓ Boxing评估完成"
echo ""

# 4. 评估VideoPinball
echo "🎯 [4/4] 评估 VideoPinball-v5..."
python run.py --env_name ALE/VideoPinball-v5 --mode eval \
  --model_path outputs/models/DQN_ALE/VideoPinball-v5/DQN_ALE/VideoPinball-v5_best.pth \
  --num_eval_episodes 10 --save_video

echo ""
echo "✓ VideoPinball评估完成"
echo ""

echo "=========================================="
echo "✅ 所有模型评估完成！"
echo "=========================================="
echo ""
echo "📹 视频保存位置:"
echo "  outputs/videos/DQN_ALE_Pong-v5/"
echo "  outputs/videos/DQN_ALE_Breakout-v5/"
echo "  outputs/videos/DQN_ALE_Boxing-v5/"
echo "  outputs/videos/DQN_ALE_VideoPinball-v5/"
echo ""
echo "📊 评估结果保存在:"
echo "  outputs/evaluation/DQN_ALE_Pong-v5/evaluation_results.png"
echo "  outputs/evaluation/DQN_ALE_Breakout-v5/evaluation_results.png"
echo "  outputs/evaluation/DQN_ALE_Boxing-v5/evaluation_results.png"
echo "  outputs/evaluation/DQN_ALE_VideoPinball-v5/evaluation_results.png"
echo ""















