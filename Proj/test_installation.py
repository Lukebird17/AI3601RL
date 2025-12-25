"""
测试安装和环境配置
"""
import sys


def test_imports():
    """测试所有必需的包是否正确安装"""
    print("测试依赖包...")
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  CUDA version: {torch.version.cuda}")
    except ImportError as e:
        print(f"✗ PyTorch: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy {np.__version__}")
    except ImportError as e:
        print(f"✗ NumPy: {e}")
        return False
    
    try:
        import gymnasium as gym
        print(f"✓ Gymnasium {gym.__version__}")
    except ImportError as e:
        print(f"✗ Gymnasium: {e}")
        return False
    
    try:
        import cv2
        print(f"✓ OpenCV {cv2.__version__}")
    except ImportError as e:
        print(f"✗ OpenCV: {e}")
        return False
    
    try:
        import matplotlib
        print(f"✓ Matplotlib {matplotlib.__version__}")
    except ImportError as e:
        print(f"✗ Matplotlib: {e}")
        return False
    
    try:
        import imageio
        print(f"✓ ImageIO {imageio.__version__}")
    except ImportError as e:
        print(f"✗ ImageIO: {e}")
        return False
    
    print("\n所有依赖包已正确安装！")
    return True


def test_atari():
    """测试Atari环境"""
    print("\n测试Atari环境...")
    
    try:
        import gymnasium as gym
        import ale_py
        
        # 注册ALE环境
        gym.register_envs(ale_py)
        
        env = gym.make('BreakoutNoFrameskip-v4')
        obs, info = env.reset()
        print(f"✓ Atari环境创建成功")
        print(f"  观察空间: {env.observation_space.shape}")
        print(f"  动作空间: {env.action_space.n}")
        env.close()
        return True
    except Exception as e:
        print(f"✗ Atari环境: {e}")
        print("  提示: 运行 'pip install gymnasium[atari] ale-py'")
        return False


def test_mujoco():
    """测试MuJoCo环境"""
    print("\n测试MuJoCo环境...")
    
    try:
        import gymnasium as gym
        
        env = gym.make('Hopper-v4')
        obs, info = env.reset()
        print(f"✓ MuJoCo环境创建成功")
        print(f"  观察空间: {env.observation_space.shape}")
        print(f"  动作空间: {env.action_space.shape}")
        env.close()
        return True
    except Exception as e:
        print(f"✗ MuJoCo环境: {e}")
        print("  提示: 运行 'pip install gymnasium[mujoco]'")
        print("  MuJoCo可能需要额外的系统依赖")
        return False


def test_agents():
    """测试智能体模块"""
    print("\n测试智能体模块...")
    
    try:
        from agents import DQNAgent, PPOAgent
        print("✓ DQN智能体导入成功")
        print("✓ PPO智能体导入成功")
        return True
    except Exception as e:
        print(f"✗ 智能体模块: {e}")
        return False


def test_envs():
    """测试环境包装器"""
    print("\n测试环境包装器...")
    
    try:
        from envs import make_atari_env, make_mujoco_env
        print("✓ 环境包装器导入成功")
        return True
    except Exception as e:
        print(f"✗ 环境包装器: {e}")
        return False


def test_utils():
    """测试工具模块"""
    print("\n测试工具模块...")
    
    try:
        from utils import Logger, plot_training_curve
        print("✓ 工具模块导入成功")
        return True
    except Exception as e:
        print(f"✗ 工具模块: {e}")
        return False


def main():
    print("="*60)
    print("强化学习项目 - 环境测试")
    print("="*60)
    
    results = []
    
    # 测试导入
    results.append(("依赖包", test_imports()))
    
    # 测试环境
    results.append(("Atari环境", test_atari()))
    results.append(("MuJoCo环境", test_mujoco()))
    
    # 测试模块
    results.append(("智能体模块", test_agents()))
    results.append(("环境包装器", test_envs()))
    results.append(("工具模块", test_utils()))
    
    # 总结
    print("\n" + "="*60)
    print("测试总结:")
    print("="*60)
    
    for name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{name}: {status}")
    
    all_passed = all(result for _, result in results)
    
    if all_passed:
        print("\n🎉 所有测试通过！可以开始训练了。")
        print("\n快速开始:")
        print("  训练DQN: python run.py --env_name BreakoutNoFrameskip-v4 --mode train")
        print("  训练PPO: python run.py --env_name Hopper-v4 --mode train")
    else:
        print("\n⚠️  部分测试失败，请检查上面的错误信息。")
        print("运行以下命令安装依赖:")
        print("  pip install -r requirements.txt")
    
    print("="*60)


if __name__ == '__main__':
    main()

