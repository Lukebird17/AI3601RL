import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

class MiniGrid:
    def __init__(self, grid_dim=6, discount_rate=0.9):
        self.grid_dim = grid_dim
        self.discount = discount_rate
        self.state_list = [(r, c) for r in range(grid_dim) for c in range(grid_dim)]
        self.actions = ['n', 'e', 's', 'w']
        self.final_states = [(0, 1), (5, 5)]  

    def _move_delta(self, act):
        if act == 'n': return (-1, 0)
        elif act == 'e': return (0, 1)
        elif act == 's': return (1, 0)
        elif act == 'w': return (0, -1)
        else: raise ValueError("Invalid action")

    def step(self, s_now, act):
        if s_now in self.final_states:
            return s_now, 0
        dr, dc = self._move_delta(act)
        nr = min(self.grid_dim - 1, max(0, s_now[0] + dr))
        nc = min(self.grid_dim - 1, max(0, s_now[1] + dc))
        return (nr, nc), -1


def make_uniform_policy(env):
    policy = {}
    for st in env.state_list:
        if st in env.final_states:
            policy[st] = {a: 0.0 for a in env.actions}
        else:
            policy[st] = {a: 1.0 / len(env.actions) for a in env.actions}
    return policy


# 生成一个 episode 
def generate_episode(env, policy_map, max_steps=10_000):
    non_terminals = [s for s in env.state_list if s not in env.final_states]
    s = non_terminals[np.random.randint(len(non_terminals))]
    states, actions, rewards = [s], [], []

    for _ in range(max_steps):
        if s in env.final_states:
            break

        acts, probs = zip(*policy_map[s].items())
        a = np.random.choice(acts, p=np.array(probs, dtype=float))
        s_next, r = env.step(s, a)

        states.append(s_next)
        actions.append(a)
        rewards.append(r)

        s = s_next
        if s in env.final_states:
            break

    return states, actions, rewards


# 贪心策略
def greedy_policy_from_V(env, V):
    pol = {}
    for st in env.state_list:
        if st in env.final_states:
            continue
        q_dict = {}
        for a in env.actions:
            nxt, rew = env.step(st, a)
            q_dict[a] = V[nxt]
        pol[st] = max(q_dict, key=q_dict.get)
    return pol


# First-Visit Monte Carlo
def mc_first_visit(env, policy_map=None, num_episodes=5000, snapshot_ep=None, 
                   convergence_threshold=5e-2, check_interval=100):
    """
    添加早停机制：当V值变化小于threshold时停止
    check_interval: 每隔多少episode检查一次收敛
    """
    start_t = time.perf_counter()

    if policy_map is None:
        policy_map = make_uniform_policy(env)
    if snapshot_ep is None:
        snapshot_ep = [1, 10, 50, 100, 500, 1000, 2500, 5000]

    V = np.zeros((env.grid_dim, env.grid_dim), dtype=float)
    returns_count = {s: 0 for s in env.state_list}
    value_evolution, policy_evolution, episode_markers = [], [], []
    
    V_prev = V.copy()
    converged = False

    for ep in range(1, num_episodes + 1):
        states, actions, rewards = generate_episode(env, policy_map)
        G = 0.0
        G_list = [0.0] * len(rewards)
        for t in reversed(range(len(rewards))):
            G = rewards[t] + env.discount * G
            G_list[t] = G

        visited = set()
        for t, s in enumerate(states[:-1]):  
            if s in env.final_states:
                continue
            if s not in visited:
                visited.add(s)
                returns_count[s] += 1
                V[s] += (G_list[t] - V[s]) / returns_count[s] #增量评估

        # 记录快照
        if ep in snapshot_ep:
            value_evolution.append(V.copy())
            policy_evolution.append(greedy_policy_from_V(env, V))
            episode_markers.append(ep)
        
        # 检查收敛
        if ep % check_interval == 0:
            delta = np.max(np.abs(V - V_prev))
            if delta < convergence_threshold:
                print(f"MC First-Visit converged at episode {ep}, delta={delta:.6f}")
                converged = True
                # 如果提前收敛，添加最终状态到快照（如果还没记录）
                if ep not in snapshot_ep:
                    value_evolution.append(V.copy())
                    policy_evolution.append(greedy_policy_from_V(env, V))
                    episode_markers.append(ep)
                break
            V_prev = V.copy()
    
    if not converged:
        print(f"MC First-Visit completed {num_episodes} episodes without convergence")
    
    elapsed = time.perf_counter() - start_t
    return V, value_evolution, policy_evolution, episode_markers, elapsed
# Every-Visit Monte Carlo 
def mc_every_visit(env, policy_map=None, num_episodes=5000, snapshot_ep=None,
                   convergence_threshold=5e-2, check_interval=100):
    """
    添加早停机制：当V值变化小于threshold时停止
    """
    start_t = time.perf_counter()
    if policy_map is None:
        policy_map = make_uniform_policy(env)
    if snapshot_ep is None:
        snapshot_ep = [1, 10, 50, 100, 500, 1000, 2500, 5000]

    V = np.zeros((env.grid_dim, env.grid_dim), dtype=float)
    returns_count = {s: 0 for s in env.state_list}
    value_evolution, policy_evolution, episode_markers = [], [], []
    
    V_prev = V.copy()
    converged = False

    for ep in range(1, num_episodes + 1):
        states, actions, rewards = generate_episode(env, policy_map)
        G = 0.0
        G_list = [0.0] * len(rewards)
        for t in reversed(range(len(rewards))):
            G = rewards[t] + env.discount * G
            G_list[t] = G

        for t, s in enumerate(states[:-1]):
            if s in env.final_states:
                continue
            returns_count[s] += 1
            V[s] += (G_list[t] - V[s]) / returns_count[s] #增量评估

        # 记录快照
        if ep in snapshot_ep:
            value_evolution.append(V.copy())
            policy_evolution.append(greedy_policy_from_V(env, V))
            episode_markers.append(ep)
        
        # 检查收敛
        if ep % check_interval == 0:
            delta = np.max(np.abs(V - V_prev))
            if delta < convergence_threshold:
                print(f"MC Every-Visit converged at episode {ep}, delta={delta:.6f}")
                converged = True
                if ep not in snapshot_ep:
                    value_evolution.append(V.copy())
                    policy_evolution.append(greedy_policy_from_V(env, V))
                    episode_markers.append(ep)
                break
            V_prev = V.copy()
    
    if not converged:
        print(f"MC Every-Visit completed {num_episodes} episodes without convergence")
    
    elapsed = time.perf_counter() - start_t
    return V, value_evolution, policy_evolution, episode_markers, elapsed


# TD(0) 
def td_zero(env, policy_map=None, num_episodes=5000, alpha=0.1, snapshot_ep=None,
            convergence_threshold=5e-2, check_interval=100):
    start_t = time.perf_counter()
    if policy_map is None:
        policy_map = make_uniform_policy(env)
    if snapshot_ep is None:
        snapshot_ep = [1, 10, 50, 100, 500, 1000, 2500, 5000]

    V = np.zeros((env.grid_dim, env.grid_dim), dtype=float)
    value_evolution, policy_evolution, episode_markers = [], [], []
    
    V_prev = V.copy()
    converged = False

    for ep in range(1, num_episodes + 1):
        non_terminals = [s for s in env.state_list if s not in env.final_states]
        s = non_terminals[np.random.randint(len(non_terminals))]
        for step in range(10000):  
            if s in env.final_states:
                break
            acts, probs = zip(*policy_map[s].items())
            a = np.random.choice(acts, p=np.array(probs, dtype=float))
            s_next, r = env.step(s, a)
            
            td_target = r + env.discount * (0.0 if s_next in env.final_states else V[s_next])
            V[s] += alpha * (td_target - V[s])
            s = s_next

        if ep in snapshot_ep:
            value_evolution.append(V.copy())
            policy_evolution.append(greedy_policy_from_V(env, V))
            episode_markers.append(ep)
        
        if ep % check_interval == 0:
            delta = np.max(np.abs(V - V_prev))
            if delta < convergence_threshold:
                print(f"TD(0) converged at episode {ep}, delta={delta:.6f}")
                converged = True
                if ep not in snapshot_ep:
                    value_evolution.append(V.copy())
                    policy_evolution.append(greedy_policy_from_V(env, V))
                    episode_markers.append(ep)
                break
            V_prev = V.copy()
    
    if not converged:
        print(f"TD(0) completed {num_episodes} episodes without convergence")
    
    elapsed = time.perf_counter() - start_t
    return V, value_evolution, policy_evolution, episode_markers, elapsed



def plot_policy_field(ax, policy, env, title_txt):
    n = env.grid_dim
    xs, ys = np.arange(n) + 0.5, np.arange(n) + 0.5
    XX, YY = np.meshgrid(xs, ys)
    U, V = np.zeros((n, n)), np.zeros((n, n))
    move_vec = {'n': (-1, 0), 's': (1, 0), 'e': (0, 1), 'w': (0, -1)}

    for i in range(n):
        for j in range(n):
            s = (i, j)
            if s in [(0, 1), (5, 5)]: continue
            dx, dy = move_vec[policy[s]]
            U[i, j], V[i, j] = dy, dx  

    ax.quiver(XX, YY, U, V, angles='xy', scale_units='xy', pivot='mid', width=0.010)
    ax.scatter([j + 0.5 for (_, j) in [(0, 1), (5, 5)]],
               [i + 0.5 for (i, _) in [(0, 1), (5, 5)]],
               s=120, facecolors='none', edgecolors='red', linewidths=2, label='Terminal')
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.invert_yaxis() 
    ax.set_aspect('equal', 'box')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title_txt, fontsize=9)

def show_value_heatmap(V, title_txt):
    dim = V.shape[0]
    plt.figure(figsize=(6, 5))
    ax = sns.heatmap(V, annot=True, fmt=".1f", cmap="coolwarm",
                     linewidths=0.5, linecolor='white', cbar=True)
    for (ri, cj) in [(0, 1), (5, 5)]:
        ax.add_patch(plt.Rectangle((cj, ri), 1, 1, fill=False, edgecolor='red', linewidth=2))
    ax.set_title(title_txt)
    ax.set_xlabel("Column (j)")
    ax.set_ylabel("Row (i)")
    ax.set_xticklabels(range(dim), rotation=0)
    ax.set_yticklabels(range(dim), rotation=0)
    plt.tight_layout()
    plt.show()

def plot_iteration_evolution(value_list, policy_list, episode_markers, env, method_name):
    n_iter = len(value_list)
    fig, axes = plt.subplots(n_iter, 2, figsize=(8, 3 * n_iter))

    if n_iter == 1:
        axes = np.array([[axes[0], axes[1]]])

    for i, (V, pol, ep_num) in enumerate(zip(value_list, policy_list, episode_markers)):
        ax_val = axes[i, 0]
        sns.heatmap(V, annot=True, fmt=".1f", cmap="coolwarm",
                    linewidths=0.4, linecolor='white', ax=ax_val, cbar=False)
        ax_val.set_title(f"{method_name} Value (Episode {ep_num})", fontsize=9)
        ax_val.set_xticks([])
        ax_val.set_yticks([])
        for (ri, cj) in env.final_states:
            ax_val.add_patch(plt.Rectangle((cj, ri), 1, 1, fill=False, edgecolor='red', linewidth=1.8))

        plot_policy_field(axes[i, 1], pol, env, f"{method_name} Policy (Episode {ep_num})")
    plt.tight_layout()
    plt.savefig(f"{method_name.lower().replace(' ', '_')}_evolution.png", dpi=300, bbox_inches='tight')
    plt.show()

def plot_final_result(V, policy, env, method_name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    ax_val = axes[0]
    sns.heatmap(V, annot=True, fmt=".1f", cmap="coolwarm",
                linewidths=0.5, linecolor='white', ax=ax_val, cbar=True)
    ax_val.set_title(f"{method_name} - Final Value Function", fontsize=12, fontweight='bold')
    ax_val.set_xlabel("Column (j)")
    ax_val.set_ylabel("Row (i)")
    for (ri, cj) in env.final_states:
        ax_val.add_patch(plt.Rectangle((cj, ri), 1, 1, fill=False, edgecolor='red', linewidth=2.5))
    
    plot_policy_field(axes[1], policy, env, f"{method_name} - Final Policy")
    
    plt.tight_layout()
    plt.savefig(f"{method_name.lower().replace(' ', '_')}_final.png", dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    env = MiniGrid()
    random_policy = make_uniform_policy(env)

    V_fv, V_evo_fv, P_evo_fv, ep_fv, t_fv = mc_first_visit(env, policy_map=random_policy, num_episodes=5000)
    plot_iteration_evolution(V_evo_fv, P_evo_fv, ep_fv, env, "MC First-Visit")
    final_policy_fv = greedy_policy_from_V(env, V_fv)
    plot_final_result(V_fv, final_policy_fv, env, "MC First-Visit")

    V_ev, V_evo_ev, P_evo_ev, ep_ev, t_ev = mc_every_visit(env, policy_map=random_policy, num_episodes=5000)
    plot_iteration_evolution(V_evo_ev, P_evo_ev, ep_ev, env, "MC Every-Visit")
    final_policy_ev = greedy_policy_from_V(env, V_ev)
    plot_final_result(V_ev, final_policy_ev, env, "MC Every-Visit")

    V_td, V_evo_td, P_evo_td, ep_td, t_td = td_zero(env, policy_map=random_policy, num_episodes=5000, alpha=0.1)
    plot_iteration_evolution(V_evo_td, P_evo_td, ep_td, env, "TD(0)")
    final_policy_td = greedy_policy_from_V(env, V_td)
    plot_final_result(V_td, final_policy_td, env, "TD(0)")

    names, times = ['First-Visit Monte Carlo', 'Every-visit Monte Carlo', 'TD(0)'], [t_fv, t_ev, t_td]
    plt.figure(figsize=(6, 4))
    plt.bar(names, times, color=['skyblue', 'salmon', 'lightgreen'])
    for i, t in enumerate(times):
        plt.text(i, t + 0.00005, f"{t:.5f}s", ha='center', va='bottom')
    plt.ylabel("Execution Time (seconds)")
    plt.title("Runtime Comparison")
    plt.tight_layout()
    plt.savefig("runtime_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()

