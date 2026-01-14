#!/usr/bin/env python3
"""
快速查看模型的训练进度信息
"""
import torch
import sys
import os

def check_model(model_path):
    """查看模型的训练状态"""
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        return
    
    try:
        # 加载模型（使用weights_only=False以兼容旧版本）
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        
        print(f"\n{'='*60}")
        print(f"📊 模型信息: {os.path.basename(model_path)}")
        print(f"{'='*60}")
        
        # 基本训练信息
        if 'episode' in checkpoint:
            print(f"  📝 已训练Episodes: {checkpoint['episode']:,}")
        
        if 'total_steps' in checkpoint:
            print(f"  👣 总训练Steps: {checkpoint['total_steps']:,}")
        
        if 'best_reward' in checkpoint:
            print(f"  🏆 历史最佳奖励: {checkpoint['best_reward']:.2f}")
        
        # DQN特有信息
        if 'epsilon' in checkpoint:
            print(f"  🎲 当前Epsilon: {checkpoint['epsilon']:.4f}")
            print(f"  📚 算法类型: DQN")
        elif 'actor_state_dict' in checkpoint:
            print(f"  📚 算法类型: PPO")
        
        # 网络参数数量
        if 'actor_state_dict' in checkpoint:
            actor_params = sum(p.numel() for p in checkpoint['actor_state_dict'].values())
            critic_params = sum(p.numel() for p in checkpoint['critic_state_dict'].values())
            print(f"  🧠 网络参数: Actor={actor_params:,}, Critic={critic_params:,}")
        elif 'q_network_state_dict' in checkpoint:
            q_params = sum(p.numel() for p in checkpoint['q_network_state_dict'].values())
            print(f"  🧠 网络参数: Q-Network={q_params:,}")
        
        # 优化器状态
        has_optimizer = False
        if 'actor_optimizer_state_dict' in checkpoint or 'optimizer_state_dict' in checkpoint:
            has_optimizer = True
        print(f"  💾 优化器状态: {'✓ 已保存' if has_optimizer else '✗ 未保存'}")
        
        print(f"{'='*60}\n")
        
        # 续训建议
        if 'episode' in checkpoint and 'best_reward' in checkpoint:
            print("💡 续训命令示例:")
            env_name = os.path.basename(model_path).split('_')[1].rsplit('_', 1)[0]
            print(f"   python run.py --env_name {env_name} --mode train \\")
            print(f"     --resume {model_path}")
            print()
        
    except Exception as e:
        print(f"❌ 读取模型失败: {e}")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("使用方法:")
        print(f"  python {sys.argv[0]} <model_path>")
        print()
        print("示例:")
        print(f"  python {sys.argv[0]} Proj/models/PPO_Humanoid-v4_best.pth")
        print(f"  python {sys.argv[0]} Proj/models/DQN_BreakoutNoFrameskip-v4_best.pth")
        print()
        
        # 列出所有可用模型
        models_dir = "Proj/models"
        if os.path.exists(models_dir):
            models = [f for f in os.listdir(models_dir) if f.endswith('.pth')]
            if models:
                print(f"📁 发现 {len(models)} 个模型文件:")
                for model in sorted(models)[:10]:  # 只显示前10个
                    print(f"   - {model}")
                if len(models) > 10:
                    print(f"   ... 还有 {len(models)-10} 个模型")
        sys.exit(1)
    
    model_path = sys.argv[1]
    check_model(model_path)






















