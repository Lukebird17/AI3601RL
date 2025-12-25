import numpy as np
import random
import matplotlib.pyplot as plt
import seaborn as sns
import time

class CliffWalkingEnv:
    def __init__(self, rows=4, cols=12, reward=-1, cliff_reward=-100):
        self.rows = rows
        self.cols = cols
        self.start = (3, 0)  
        self.goal = (3, 11)  
        self.reward = reward
        self.cliff_reward = cliff_reward
        self.actions = ['n', 's', 'e', 'w'] 
        self.action_dict = {'n': (-1, 0), 's': (1, 0), 'e': (0, 1), 'w': (0, -1)}
        
        self.cliff_states = [(3, c) for c in range(1, 11)]   

    def reset(self):
        self.state = self.start  
        return self.state
    
    def is_cliff(self, state):
        return state in self.cliff_states

    def step(self, action):
        if action not in self.action_dict:
            raise ValueError("Invalid action")
        if self.state == self.goal:
            return self.state, 0
        delta = self.action_dict[action]
        next_state = (self.state[0] + delta[0], self.state[1] + delta[1])
        next_state = (max(0, min(self.rows - 1, next_state[0])), 
                      max(0, min(self.cols - 1, next_state[1])))
        
        if self.is_cliff(next_state):
            reward = self.cliff_reward
            self.state = self.start  
            return self.state, reward
        
        if next_state == self.goal:
            reward = 0
            self.state = next_state
            return self.state, reward
        
        reward = self.reward
        self.state = next_state
        return self.state, reward

def generate_random_policy(env):
    policy = {}
    for r in range(env.rows):
        for c in range(env.cols):
            if (r, c) != env.goal:
                policy[(r, c)] = {a: 1.0 / len(env.actions) for a in env.actions}
    return policy

def greedy_policy(Q, state, actions):
    q_values = [Q.get((state, a), 0) for a in actions]
    max_q = max(q_values)
    max_actions = [actions[i] for i, q in enumerate(q_values) if q == max_q]
    return random.choice(max_actions)

# Q-learning
def q_learning(env, episodes=1000, alpha=0.1, gamma=0.9, epsilon=0.1, track_convergence=True):
    Q = {}
    for r in range(env.rows):
        for c in range(env.cols):
            for action in env.actions:
                Q[(r, c), action] = 0  
    
    rewards = []
    Q_history = []  
    snapshot_interval = max(1, episodes // 20)  
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        
        while state != env.goal:
            if random.uniform(0, 1) < epsilon:
                action = random.choice(env.actions)  
            else:
                action = greedy_policy(Q, state, env.actions)  
            
            next_state, reward = env.step(action)
            total_reward += reward
            Q[(state, action)] = Q[(state, action)] + alpha * (reward + gamma * max([Q.get((next_state, a), 0) for a in env.actions]) - Q[(state, action)])
            state = next_state
        
        rewards.append(total_reward)
        
        if track_convergence and (episode % snapshot_interval == 0 or episode == episodes - 1):
            Q_history.append(Q.copy())
    
    return Q, rewards, Q_history

# Sarsa
def sarsa(env, episodes=1000, alpha=0.1, gamma=0.9, epsilon=0.1, track_convergence=True):
    Q = {}
    for r in range(env.rows):
        for c in range(env.cols):
            for action in env.actions:
                Q[(r, c), action] = 0  
    
    rewards = []
    Q_history = []  
    snapshot_interval = max(1, episodes // 20)  
    
    for episode in range(episodes):
        state = env.reset()
        if random.uniform(0, 1) < epsilon:
            action = random.choice(env.actions)  
        else:
            action = greedy_policy(Q, state, env.actions)  
        
        total_reward = 0
        while state != env.goal:
            next_state, reward = env.step(action)
            total_reward += reward
            if random.uniform(0, 1) < epsilon:
                next_action = random.choice(env.actions)  
            else:
                next_action = greedy_policy(Q, next_state, env.actions)  
            
            Q[(state, action)] = Q[(state, action)] + alpha * (reward + gamma * Q[(next_state, next_action)] - Q[(state, action)])
            state, action = next_state, next_action
        
        rewards.append(total_reward)
        
        if track_convergence and (episode % snapshot_interval == 0 or episode == episodes - 1):
            Q_history.append(Q.copy())
    
    return Q, rewards, Q_history


def plot_rewards(rewards_qlearning, rewards_sarsa):
    plt.figure(figsize=(10, 7))
    plt.plot(rewards_qlearning, label="Q-Learning", color='blue')
    plt.plot(rewards_sarsa, label="Sarsa", color='red')
    plt.xlabel('Episodes', fontsize=12)
    plt.ylabel('Total Reward', fontsize=12)
    plt.title('Q-Learning vs Sarsa: Reward Comparison', fontsize=14, fontweight='bold', pad=15)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
def plot_q_values(Q, env):
    q_values = np.zeros((env.rows, env.cols, len(env.actions)))
    
    for r in range(env.rows):
        for c in range(env.cols):
            for i, action in enumerate(env.actions):
                q_values[r, c, i] = Q.get(((r, c), action), 0)
    
    fig, axes = plt.subplots(1, len(env.actions), figsize=(20, 5))
    fig.suptitle('Q-values Heatmap by Action', fontsize=16, fontweight='bold', y=0.98)
    
    for i, action in enumerate(env.actions):
        ax = axes[i]
        im = ax.imshow(q_values[:, :, i], cmap='coolwarm', interpolation='nearest')
        ax.set_title(f"Q-values for action: {action}", fontsize=12)
        ax.set_xticks(np.arange(env.cols))
        ax.set_yticks(np.arange(env.rows))
        ax.set_xticklabels(np.arange(env.cols))
        ax.set_yticklabels(np.arange(env.rows))
        
        for r in range(env.rows):
            for c in range(env.cols):
                if (r, c) == env.start:
                    ax.add_patch(plt.Rectangle((c-0.5, r-0.5), 1, 1, fill=False, edgecolor='green', linewidth=3))
                elif (r, c) == env.goal:
                    ax.add_patch(plt.Rectangle((c-0.5, r-0.5), 1, 1, fill=False, edgecolor='blue', linewidth=3))
                elif env.is_cliff((r, c)):
                    ax.add_patch(plt.Rectangle((c-0.5, r-0.5), 1, 1, fill=False, edgecolor='red', linewidth=2))
        
        plt.colorbar(im, ax=ax)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
def plot_policy(Q, env, title='Optimal Policy'):
    policy = {}
    for r in range(env.rows):
        for c in range(env.cols):
            state = (r, c)
            if state == env.goal or env.is_cliff(state):
                policy[state] = None  
            else:
                actions_q = {action: Q.get((state, action), 0) for action in env.actions}
                best_action = max(actions_q, key=actions_q.get)
                policy[state] = best_action
    
    fig, ax = plt.subplots(figsize=(15, 5))
    
    for r in range(env.rows + 1):
        ax.plot([0, env.cols], [r, r], 'k-', linewidth=0.5)
    for c in range(env.cols + 1):
        ax.plot([c, c], [0, env.rows], 'k-', linewidth=0.5)
    
    move_vec = {'n': (0, -1), 's': (0, 1), 'e': (1, 0), 'w': (-1, 0)}
    
    for r in range(env.rows):
        for c in range(env.cols):
            state = (r, c)
            
            if state == env.goal:
                ax.add_patch(plt.Rectangle((c, r), 1, 1, fill=True, facecolor='lightblue', edgecolor='blue', linewidth=2))
                ax.text(c + 0.5, r + 0.5, 'G', ha='center', va='center', color='darkblue', fontsize=14, fontweight='bold')
            elif env.is_cliff(state):
                ax.add_patch(plt.Rectangle((c, r), 1, 1, fill=True, facecolor='lightcoral', edgecolor='red', linewidth=2))
                ax.text(c + 0.5, r + 0.5, 'CLIFF', ha='center', va='center', color='darkred', fontsize=8, fontweight='bold')
            else:
                action = policy[state]
                if action in move_vec:
                    dx, dy = move_vec[action]
                    ax.arrow(c + 0.5, r + 0.5, dx * 0.3, dy * 0.3, 
                            head_width=0.15, head_length=0.15, fc='blue', ec='blue', linewidth=2)
            
            if state == env.start:
                ax.add_patch(plt.Rectangle((c, r), 1, 1, fill=False, edgecolor='green', linewidth=3))
                ax.text(c + 0.1, r + 0.1, 'S', ha='left', va='top', color='green', fontsize=10, fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='green', linewidth=2))

    ax.set_xlim(0, env.cols)
    ax.set_ylim(0, env.rows)
    ax.invert_yaxis()
    ax.set_aspect('equal', 'box')
    ax.set_xticks(np.arange(env.cols))
    ax.set_yticks(np.arange(env.rows))
    ax.set_xticklabels(np.arange(env.cols))
    ax.set_yticklabels(np.arange(env.rows))
    ax.set_title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()
def plot_q_convergence(Q_history, env, title="Q-value Convergence"):
    if not Q_history:
        print("No Q-value history to plot")
        return
    
    q_convergence = np.zeros((len(Q_history), env.rows, env.cols))
    
    for i, Q in enumerate(Q_history):
        for r in range(env.rows):
            for c in range(env.cols):
                q_convergence[i, r, c] = max([Q.get(((r, c), a), 0) for a in env.actions])
    
    plt.figure(figsize=(12, 6))
    plt.plot(np.arange(len(Q_history)), q_convergence[:, 3, 0], 
             label=f'Start State Q{env.start}', color='green', linewidth=2)
    plt.plot(np.arange(len(Q_history)), q_convergence[:, 3, 11], 
             label=f'Goal State Q{env.goal}', color='blue', linewidth=2)
    plt.plot(np.arange(len(Q_history)), q_convergence[:, 2, 6], 
             label='Q(2,6) - Middle Upper', color='orange', linewidth=2)
    plt.plot(np.arange(len(Q_history)), q_convergence[:, 3, 10], 
             label='Q(3,10) - Near Goal', color='red', linewidth=2)
    
    plt.xlabel('Snapshot Index (every 5% of episodes)', fontsize=12)
    plt.ylabel('Max Q-value', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_episode_length(rewards_list, labels, window_size=50):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Training Performance Analysis', fontsize=16, fontweight='bold', y=0.98)
    
    for rewards, label, color in zip(rewards_list, labels, ['blue', 'red']):
        if len(rewards) >= window_size:
            smoothed = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
            ax1.plot(smoothed, label=f'{label} (smoothed)', color=color, linewidth=2, alpha=0.8)
        ax1.plot(rewards, label=label, color=color, linewidth=0.5, alpha=0.3)
    
    ax1.set_xlabel('Episode', fontsize=12)
    ax1.set_ylabel('Total Reward', fontsize=12)
    ax1.set_title('Episode Rewards (with moving average)', fontsize=13, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    start_idx = len(rewards_list[0]) // 2
    for rewards, label, color in zip(rewards_list, labels, ['blue', 'red']):
        ax2.plot(range(start_idx, len(rewards)), rewards[start_idx:], 
                label=label, color=color, linewidth=1.5, alpha=0.7)
    
    ax2.set_xlabel('Episode', fontsize=12)
    ax2.set_ylabel('Total Reward', fontsize=12)
    ax2.set_title('Episode Rewards (Second Half - Converged)', fontsize=13, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

def compare_policies(Q_qlearning, Q_sarsa, env):
    fig, axes = plt.subplots(1, 2, figsize=(18, 5))
    fig.suptitle('Policy Comparison: Q-learning vs Sarsa', fontsize=16, fontweight='bold', y=0.98)
    
    move_vec = {'n': (0, -1), 's': (0, 1), 'e': (1, 0), 'w': (-1, 0)}
    titles = ['Q-learning Policy', 'Sarsa Policy']
    Q_list = [Q_qlearning, Q_sarsa]
    
    for ax, Q, title in zip(axes, Q_list, titles):
        for r in range(env.rows + 1):
            ax.plot([0, env.cols], [r, r], 'k-', linewidth=0.5)
        for c in range(env.cols + 1):
            ax.plot([c, c], [0, env.rows], 'k-', linewidth=0.5)
        
        for r in range(env.rows):
            for c in range(env.cols):
                state = (r, c)
                
                if state == env.goal:
                    ax.add_patch(plt.Rectangle((c, r), 1, 1, fill=True, facecolor='lightblue', edgecolor='blue', linewidth=2))
                    ax.text(c + 0.5, r + 0.5, 'G', ha='center', va='center', color='darkblue', fontsize=12, fontweight='bold')
                elif env.is_cliff(state):
                    ax.add_patch(plt.Rectangle((c, r), 1, 1, fill=True, facecolor='lightcoral', edgecolor='red', linewidth=2))
                    ax.text(c + 0.5, r + 0.5, 'CLIFF', ha='center', va='center', color='darkred', fontsize=7, fontweight='bold')
                else:
                    actions_q = {action: Q.get((state, action), 0) for action in env.actions}
                    best_action = max(actions_q, key=actions_q.get)
                    
                    if best_action in move_vec:
                        dx, dy = move_vec[best_action]
                        ax.arrow(c + 0.5, r + 0.5, dx * 0.3, dy * 0.3, 
                                head_width=0.15, head_length=0.15, fc='blue', ec='blue', linewidth=2)
                
                if state == env.start:
                    ax.add_patch(plt.Rectangle((c, r), 1, 1, fill=False, edgecolor='green', linewidth=3))
                    ax.text(c + 0.1, r + 0.1, 'S', ha='left', va='top', color='green', fontsize=9, fontweight='bold',
                           bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='green', linewidth=2))
        
        ax.set_xlim(0, env.cols)
        ax.set_ylim(0, env.rows)
        ax.invert_yaxis()
        ax.set_aspect('equal', 'box')
        ax.set_xticks(np.arange(env.cols))
        ax.set_yticks(np.arange(env.rows))
        ax.set_xticklabels(np.arange(env.cols))
        ax.set_yticklabels(np.arange(env.rows))
        ax.set_title(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

if __name__ == "__main__":
    env = CliffWalkingEnv(rows=4, cols=12)

    
    # Q-learning
    Q_qlearning, rewards_qlearning, Q_history_qlearning = q_learning(env, episodes=1500, alpha=0.5, gamma=1.0, epsilon=0.1)
    
    plot_q_values(Q_qlearning, env)
    
    plot_policy(Q_qlearning, env, title='Q-learning: Optimal Policy')
    
    plot_q_convergence(Q_history_qlearning, env, title="Q-learning: Q-value Convergence")

    # Sarsa
    Q_sarsa, rewards_sarsa, Q_history_sarsa = sarsa(env, episodes=1500, alpha=0.5, gamma=1.0, epsilon=0.1)
    
    plot_q_values(Q_sarsa, env)
    
    plot_policy(Q_sarsa, env, title='Sarsa: Optimal Policy')
    
    plot_q_convergence(Q_history_sarsa, env, title="Sarsa: Q-value Convergence")

    # 对比分析
    plot_episode_length([rewards_qlearning, rewards_sarsa], ['Q-learning', 'Sarsa'])
    
    plot_rewards(rewards_qlearning, rewards_sarsa)


