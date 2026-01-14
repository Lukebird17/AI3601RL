"""
快速演示脚本 - 用于测试代码是否正常工作
运行少量episodes来验证实现正确性
"""
import torch
import numpy as np
from agents import DQNAgent, PPOAgent
from envs import make_atari_env, make_mujoco_env


def test_dqn():
    """测试DQN智能体"""
    print("="*60)
    print("测试DQN智能体")
    print("="*60)
    
    try:
        # 创建环境
        env = make_atari_env('BreakoutNoFrameskip-v4')
        obs_shape = env.observation_space.shape
        n_actions = env.action_space.n
        input_shape = (obs_shape[2], obs_shape[0], obs_shape[1])
        
        print(f"环境: BreakoutNoFrameskip-v4")
        print(f"观察空间: {obs_shape} -> {input_shape}")
        print(f"动作空间: {n_actions}")
        
        # 创建智能体
        config = {
            'learning_rate': 1e-4,
            'batch_size': 32,
            'gamma': 0.99,
            'buffer_size': 1000,
            'epsilon_start': 1.0,
            'epsilon_min': 0.1,
            'epsilon_decay': 0.99,
            'target_update_freq': 100,
            'learning_starts': 100
        }
        
        agent = DQNAgent(input_shape, n_actions, config)
        print(f"智能体已创建，使用设备: {agent.device}")
        
        # 运行几个episodes
        print("\n运行3个测试episodes...")
        for ep in range(3):
            obs, _ = env.reset()
            obs = np.transpose(obs, (2, 0, 1))
            episode_reward = 0
            steps = 0
            done = False
            
            while not done and steps < 100:  # 限制步数
                action = agent.select_action(obs)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                next_obs = np.transpose(next_obs, (2, 0, 1))
                done = terminated or truncated
                
                agent.store_transition(obs, action, reward, next_obs, done)
                loss = agent.update()
                
                obs = next_obs
                episode_reward += reward
                steps += 1
            
            print(f"Episode {ep+1}: Reward={episode_reward:.2f}, Steps={steps}, "
                  f"Buffer Size={len(agent.memory)}, Epsilon={agent.epsilon:.3f}")
        
        env.close()
        print("\n✓ DQN测试通过！")
        return True
        
    except Exception as e:
        print(f"\n✗ DQN测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_ppo():
    """测试PPO智能体"""
    print("\n" + "="*60)
    print("测试PPO智能体")
    print("="*60)
    
    try:
        # 创建环境
        env = make_mujoco_env('Hopper-v4')
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        
        print(f"环境: Hopper-v4")
        print(f"状态维度: {state_dim}")
        print(f"动作维度: {action_dim}")
        
        # 创建智能体
        config = {
            'learning_rate': 3e-4,
            'batch_size': 32,
            'gamma': 0.99,
            'gae_lambda': 0.95,
            'clip_epsilon': 0.2,
            'ppo_epochs': 3,
            'hidden_dim': 64,
            'entropy_coef': 0.01,
            'value_coef': 0.5,
            'max_grad_norm': 0.5
        }
        
        agent = PPOAgent(state_dim, action_dim, config)
        print(f"智能体已创建，使用设备: {agent.device}")
        
        # 运行几个episodes
        print("\n运行3个测试episodes...")
        for ep in range(3):
            state, _ = env.reset()
            episode_reward = 0
            steps = 0
            done = False
            
            while not done and steps < 100:  # 限制步数
                action, value, log_prob = agent.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                
                agent.store_transition(state, action, reward, value, log_prob, done)
                
                state = next_state
                episode_reward += reward
                steps += 1
            
            # 更新策略
            if len(agent.memory.states) > 0:
                loss = agent.update(state)
                print(f"Episode {ep+1}: Reward={episode_reward:.2f}, Steps={steps}, "
                      f"Memory Size={len(agent.memory.states)}, Loss={loss:.4f}")
            else:
                print(f"Episode {ep+1}: Reward={episode_reward:.2f}, Steps={steps}")
        
        env.close()
        print("\n✓ PPO测试通过！")
        return True
        
    except Exception as e:
        print(f"\n✗ PPO测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("\n" + "="*60)
    print("快速演示 - 测试DQN和PPO实现")
    print("="*60)
    print("\n本脚本将运行少量episodes来验证代码正确性")
    print("不涉及完整训练，仅用于快速测试\n")
    
    # 设置随机种子
    np.random.seed(42)
    torch.manual_seed(42)
    
    results = []
    
    # 测试DQN
    results.append(("DQN", test_dqn()))
    
    # 测试PPO
    results.append(("PPO", test_ppo()))
    
    # 总结
    print("\n" + "="*60)
    print("测试总结")
    print("="*60)
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"{name}: {status}")
    
    if all(passed for _, passed in results):
        print("\n🎉 所有测试通过！代码实现正确。")
        print("\n下一步:")
        print("1. 运行完整训练: python run.py --env_name BreakoutNoFrameskip-v4 --mode train")
        print("2. 查看README.md了解更多使用方法")
    else:
        print("\n⚠️ 部分测试失败，请检查错误信息")
    
    print("="*60)


if __name__ == '__main__':
    main()

