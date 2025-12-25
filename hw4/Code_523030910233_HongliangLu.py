import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from collections import deque
import random
from tqdm import tqdm

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards), 
                np.array(next_states), np.array(dones))
    
    def __len__(self):
        return len(self.buffer)

class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class DQNAgent:
    def __init__(self, state_dim, action_dim, learning_rate=0.001, 
                 gamma=0.99, epsilon_start=1.0, epsilon_end=0.01, 
                 epsilon_decay=0.995, buffer_size=10000, batch_size=64,
                 target_update_freq=10):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q_network = QNetwork(state_dim, action_dim).to(self.device)
        self.target_network = QNetwork(state_dim, action_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        self.update_count = 0
    
    def select_action(self, state, training=True):
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        else:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_network(state_tensor)
                return q_values.argmax().item()
    
    def update(self):
        if len(self.replay_buffer) < self.batch_size:
            return 0
        
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        loss = nn.MSELoss()(current_q_values, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.update_count += 1
        if self.update_count % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        return loss.item()
    
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

class DoubleDQNAgent(DQNAgent):
    def __init__(self, state_dim, action_dim, learning_rate=0.001, 
                 gamma=0.99, epsilon_start=1.0, epsilon_end=0.01, 
                 epsilon_decay=0.995, buffer_size=10000, batch_size=64,
                 target_update_freq=10):
        super().__init__(state_dim, action_dim, learning_rate, gamma, 
                        epsilon_start, epsilon_end, epsilon_decay, 
                        buffer_size, batch_size, target_update_freq)
    
    def update(self):
        if len(self.replay_buffer) < self.batch_size:
            return 0
        
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        with torch.no_grad():
            next_actions = self.q_network(next_states).argmax(1)
            next_q_values = self.target_network(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        loss = nn.MSELoss()(current_q_values, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.update_count += 1
        if self.update_count % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        return loss.item()

def train(agent, env, num_episodes=500, max_steps=200):
    episode_rewards = []
    episode_lengths = []
    losses = []
    
    for episode in tqdm(range(num_episodes), desc=f"Training {agent.__class__.__name__}"):
        state, _ = env.reset()
        episode_reward = 0
        episode_loss = 0
        step_count = 0
        
        for step in range(max_steps):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.replay_buffer.push(state, action, reward, next_state, done)
            
            loss = agent.update()
            episode_loss += loss
            
            episode_reward += reward
            state = next_state
            step_count += 1
            
            if done:
                break
        
        agent.decay_epsilon()
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(step_count)
        losses.append(episode_loss / step_count if step_count > 0 else 0)
    
    return episode_rewards, episode_lengths, losses


def evaluate(agent, env, num_episodes=100, max_steps=200):
    episode_rewards = []
    episode_lengths = []
    success_count = 0
    max_positions = []  
    max_velocities = []  
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        step_count = 0
        max_position = state[0]
        max_velocity = abs(state[1])
        
        for step in range(max_steps):
            action = agent.select_action(state, training=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            max_position = max(max_position, next_state[0])
            max_velocity = max(max_velocity, abs(next_state[1]))
            
            episode_reward += reward
            state = next_state
            step_count += 1
            
            if done:
                if terminated:  
                    success_count += 1
                break
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(step_count)
        max_positions.append(max_position)
        max_velocities.append(max_velocity)
    
    avg_reward = np.mean(episode_rewards)
    avg_length = np.mean(episode_lengths)
    success_rate = success_count / num_episodes
    avg_max_position = np.mean(max_positions)
    avg_max_velocity = np.mean(max_velocities)
    
    return avg_reward, avg_length, success_rate, episode_rewards, avg_max_position, avg_max_velocity


def plot_results(dqn_rewards, ddqn_rewards, dqn_lengths, ddqn_lengths, 
                 dqn_losses, ddqn_losses, window=10):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    def smooth(data, window):
        if len(data) < window:
            return data
        return np.convolve(data, np.ones(window)/window, mode='valid')
    
    axes[0, 0].plot(smooth(dqn_rewards, window), label='DQN', alpha=0.8)
    axes[0, 0].plot(smooth(ddqn_rewards, window), label='Double DQN', alpha=0.8)
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].set_title('Episode Rewards (Smoothed)')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    axes[0, 1].plot(smooth(dqn_lengths, window), label='DQN', alpha=0.8)
    axes[0, 1].plot(smooth(ddqn_lengths, window), label='Double DQN', alpha=0.8)
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Episode Length')
    axes[0, 1].set_title('Episode Lengths (Smoothed)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    axes[1, 0].plot(smooth(dqn_losses, window), label='DQN', alpha=0.8)
    axes[1, 0].plot(smooth(ddqn_losses, window), label='Double DQN', alpha=0.8)
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].set_title('Training Loss (Smoothed)')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    dqn_cumsum = np.cumsum(dqn_rewards)
    ddqn_cumsum = np.cumsum(ddqn_rewards)
    axes[1, 1].plot(dqn_cumsum, label='DQN', alpha=0.8)
    axes[1, 1].plot(ddqn_cumsum, label='Double DQN', alpha=0.8)
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Cumulative Reward')
    axes[1, 1].set_title('Cumulative Rewards')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('/Users/leon/Project/AI3601RL/hw4/training_comparison.png', dpi=300)
    plt.show()
    
    print("\nPlot saved to 'training_comparison.png'")


def visualize_agent(agent, env, num_episodes=3, max_steps=200, save_path='/Users/leon/Project/AI3601RL/hw4'):
    import matplotlib.animation as animation
    from matplotlib.patches import Rectangle
    
    for ep in range(num_episodes):
        state, _ = env.reset()
        states_history = [state.copy()]
        actions_history = []
        rewards_history = []
        
        for step in range(max_steps):
            action = agent.select_action(state, training=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            states_history.append(next_state.copy())
            actions_history.append(action)
            rewards_history.append(reward)
            
            state = next_state
            if done:
                break
        
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        
        states_array = np.array(states_history)
        positions = states_array[:, 0]
        velocities = states_array[:, 1]
        
        ax1 = axes[0]
        scatter = ax1.scatter(positions, velocities, c=range(len(positions)), 
                             cmap='viridis', s=20, alpha=0.6)
        ax1.plot(positions, velocities, 'b-', alpha=0.3, linewidth=1)
        ax1.scatter(positions[0], velocities[0], c='green', s=200, marker='o', 
                   edgecolors='black', linewidths=2, label='Start', zorder=5)
        ax1.scatter(positions[-1], velocities[-1], c='red', s=200, marker='*', 
                   edgecolors='black', linewidths=2, label='End', zorder=5)
        ax1.axvline(x=0.5, color='r', linestyle='--', label='Goal', alpha=0.5)
        ax1.set_xlabel('Position', fontsize=12)
        ax1.set_ylabel('Velocity', fontsize=12)
        ax1.set_title(f'{agent.__class__.__name__} - Episode {ep+1}: Position-Velocity Trajectory', 
                     fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax1, label='Time Step')
        
        ax2 = axes[1]
        ax2.plot(positions, 'b-', linewidth=2, label='Position')
        ax2.axhline(y=0.5, color='r', linestyle='--', label='Goal Position', alpha=0.5)
        ax2.axhline(y=-1.2, color='gray', linestyle=':', label='Left Bound', alpha=0.5)
        ax2.axhline(y=0.6, color='gray', linestyle=':', label='Right Bound', alpha=0.5)
        ax2.fill_between(range(len(positions)), -1.2, 0.5, alpha=0.1, color='blue')
        ax2.fill_between(range(len(positions)), 0.5, 0.6, alpha=0.2, color='green')
        ax2.set_xlabel('Time Step', fontsize=12)
        ax2.set_ylabel('Position', fontsize=12)
        ax2.set_title('Position over Time', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        ax3 = axes[2]
        ax3_twin = ax3.twinx()
        
        action_colors = ['red', 'gray', 'green']
        action_labels = ['Push Left', 'No Push', 'Push Right']
        for i, action in enumerate(actions_history):
            ax3.axvspan(i, i+1, alpha=0.3, color=action_colors[action])
        
        ax3_twin.plot(velocities, 'purple', linewidth=2, label='Velocity')
        ax3_twin.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        ax3.set_xlabel('Time Step', fontsize=12)
        ax3.set_ylabel('Action', fontsize=12)
        ax3_twin.set_ylabel('Velocity', fontsize=12, color='purple')
        ax3.set_title('Actions and Velocity over Time', fontsize=14, fontweight='bold')
        ax3.set_ylim(-0.5, 2.5)
        ax3.set_yticks([0, 1, 2])
        ax3.set_yticklabels(action_labels)
        ax3_twin.tick_params(axis='y', labelcolor='purple')
        ax3.grid(True, alpha=0.3, axis='x')
        
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='red', alpha=0.3, label='Push Left'),
                          Patch(facecolor='gray', alpha=0.3, label='No Push'),
                          Patch(facecolor='green', alpha=0.3, label='Push Right')]
        ax3.legend(handles=legend_elements, loc='upper left')
        ax3_twin.legend(loc='upper right')
        
        plt.tight_layout()
        
        success_str = "SUCCESS" if terminated else "FAILED"
        filename = f'{save_path}/{agent.__class__.__name__}_episode_{ep+1}_{success_str}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved visualization: {filename}")
        plt.close()


def save_agent_animation(agent, env_name='MountainCar-v0', num_episodes=2, max_steps=200, 
                         save_path='/Users/leon/Project/AI3601RL/hw4', save_format='gif'):
    from PIL import Image
    
    print(f"\n{'保存动画 - ' + agent.__class__.__name__:=^60}")
    
    for episode in range(num_episodes):
        env = gym.make(env_name, render_mode='rgb_array')
        state, _ = env.reset()
        
        frames = []
        episode_reward = 0
        step_count = 0
        
        print(f"Recording Episode {episode + 1}/{num_episodes}...", end=' ')
        
        for step in range(max_steps):
            frame = env.render()
            frames.append(frame)
            
            action = agent.select_action(state, training=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            state = next_state
            step_count += 1
            
            if done:
                for _ in range(10):
                    frames.append(frame)
                break
        
        env.close()
        
        success_str = "SUCCESS" if terminated else "FAILED"
        filename = f'{save_path}/{agent.__class__.__name__}_animation_{episode+1}_{success_str}.gif'
        
        images = [Image.fromarray(frame) for frame in frames]
        images[0].save(
            filename,
            save_all=True,
            append_images=images[1:],
            duration=50,  
            loop=0,
            optimize=False
        )
        
        print(f"✓ Saved as GIF ({step_count} steps, reward: {episode_reward:.1f})")
    
    print(f"{'动画保存完成':=^60}\n")


def main():
    set_seed(42)
    
    env = gym.make('MountainCar-v0')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"Environment: MountainCar-v0")
    print(f"State dimension: {state_dim}")
    print(f"Action dimension: {action_dim}")
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    
    num_episodes = 500
    learning_rate = 0.001
    gamma = 0.99
    epsilon_start = 1.0
    epsilon_end = 0.01
    epsilon_decay = 0.995
    buffer_size = 10000
    batch_size = 64
    target_update_freq = 10
    
    print("\n" + "="*50)
    print("Training Standard DQN")
    print("="*50)
    dqn_agent = DQNAgent(
        state_dim, action_dim, learning_rate, gamma,
        epsilon_start, epsilon_end, epsilon_decay,
        buffer_size, batch_size, target_update_freq
    )
    dqn_rewards, dqn_lengths, dqn_losses = train(dqn_agent, env, num_episodes)
    
    print("\n" + "="*50)
    print("Training Double DQN")
    print("="*50)
    ddqn_agent = DoubleDQNAgent(
        state_dim, action_dim, learning_rate, gamma,
        epsilon_start, epsilon_end, epsilon_decay,
        buffer_size, batch_size, target_update_freq
    )
    ddqn_rewards, ddqn_lengths, ddqn_losses = train(ddqn_agent, env, num_episodes)
    
    print("\n" + "="*50)
    print("Detailed Evaluation Results")
    print("="*50)
    
    print(f"\n{'Performance Comparison':=^60}")
    print(f"  Reward Improvement: {((ddqn_metrics['avg_reward'] - dqn_metrics['avg_reward']) / abs(dqn_metrics['avg_reward']) * 100):.2f}%")
    print(f"  Success Rate Improvement: {(ddqn_metrics['success_rate'] - dqn_metrics['success_rate']) * 100:.2f}%")
    print(f"  Length Reduction: {((dqn_metrics['avg_length'] - ddqn_metrics['avg_length']) / dqn_metrics['avg_length'] * 100):.2f}%")
    
    print("\n" + "="*50)
    print("Generating Comparison Plots")
    print("="*50)
    plot_results(dqn_rewards, ddqn_rewards, dqn_lengths, ddqn_lengths, 
                 dqn_losses, ddqn_losses)
    
    print("\n" + "="*50)
    print("Generating Agent Visualizations")
    print("="*50)
    print("Visualizing DQN agent...")
    visualize_agent(dqn_agent, env, num_episodes=3)
    print("\nVisualizing Double DQN agent...")
    visualize_agent(ddqn_agent, env, num_episodes=3)
    
    print("\n" + "="*50)
    print("Saving Agent Animations as GIF")
    print("="*50)
    print("正在录制并保存小车运动动画...")
    print("提示: 将保存为GIF动图，方便查看和分享\n")
    
    save_agent_animation(dqn_agent, num_episodes=2, save_format='gif')
    save_agent_animation(ddqn_agent, num_episodes=2, save_format='gif')
    
    env.close()
    
    print("\n" + "="*50)
    print("Training and Evaluation Complete!")
    print("="*50)


if __name__ == "__main__":
    main()
