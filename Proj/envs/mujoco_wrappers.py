"""
MuJoCo环境包装器
用于预处理MuJoCo连续控制环境
"""
import numpy as np
import gymnasium as gym
from gymnasium.spaces import Box


class NormalizeObservation(gym.ObservationWrapper):
    """归一化观察"""
    def __init__(self, env, epsilon=1e-8):
        super().__init__(env)
        self.obs_rms = RunningMeanStd(shape=env.observation_space.shape)
        self.epsilon = epsilon
    
    def observation(self, obs):
        self.obs_rms.update(obs)
        return (obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.epsilon)


class NormalizeReward(gym.Wrapper):
    """归一化奖励"""
    def __init__(self, env, gamma=0.99, epsilon=1e-8):
        super().__init__(env)
        self.return_rms = RunningMeanStd(shape=())
        self.returns = 0
        self.gamma = gamma
        self.epsilon = epsilon
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.returns = reward + self.gamma * self.returns
        self.return_rms.update(np.array([self.returns]))
        normalized_reward = reward / np.sqrt(self.return_rms.var + self.epsilon)
        
        if terminated or truncated:
            self.returns = 0
        
        return obs, normalized_reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        self.returns = 0
        return self.env.reset(**kwargs)


class RunningMeanStd:
    """在线计算均值和标准差"""
    def __init__(self, epsilon=1e-4, shape=()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon
    
    def update(self, x):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0] if len(x.shape) > 0 else 1
        self.update_from_moments(batch_mean, batch_var, batch_count)
    
    def update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = M2 / tot_count
        
        self.mean = new_mean
        self.var = new_var
        self.count = tot_count


class ClipAction(gym.ActionWrapper):
    """裁剪动作到有效范围"""
    def __init__(self, env):
        super().__init__(env)
        self.low = env.action_space.low
        self.high = env.action_space.high
    
    def action(self, action):
        return np.clip(action, self.low, self.high)


def make_mujoco_env(env_name, normalize_obs=True, normalize_reward=True, render_mode=None):
    """创建包装好的MuJoCo环境"""
    env = gym.make(env_name, render_mode=render_mode)
    env = ClipAction(env)
    
    if normalize_obs:
        env = NormalizeObservation(env)
    if normalize_reward:
        env = NormalizeReward(env)
    
    return env

