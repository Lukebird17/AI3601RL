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


def eval_policy(env, policy_map, eps=1e-4):
    v_mat = np.zeros((env.grid_dim, env.grid_dim))
    while True:
        delta = 0.0
        for st in env.state_list:
            if st in env.final_states:
                continue
            old_v = v_mat[st]
            new_val = 0.0
            for act, prob in policy_map[st].items():
                nxt, rew = env.step(st, act)
                new_val += prob * (rew + env.discount * v_mat[nxt])
            v_mat[st] = new_val
            delta = max(delta, abs(new_val - old_v))
        if delta < eps:
            break
    return v_mat


def policy_iter(env, eps=1e-4):
    policy = {}
    for st in env.state_list:
        if st in env.final_states:
            policy[st] = {a: 0.0 for a in env.actions}
        else:
            policy[st] = {a: 0.25 for a in env.actions}

    stable = False
    round_cnt = 0
    start_t = time.perf_counter()
    value_evolution, policy_evolution = [], []

    while not stable:
        round_cnt += 1
        V = eval_policy(env, policy, eps)
        stable = True

        greedy_policy = {}
        for s in env.state_list:
            if s in env.final_states: continue
            greedy_policy[s] = max(policy[s], key=policy[s].get)
        value_evolution.append(V.copy())
        policy_evolution.append(greedy_policy.copy())

        for st in env.state_list:
            if st in env.final_states:
                continue
            old_best = max(policy[st], key=policy[st].get)
            q_vals = {}
            for act in env.actions:
                nxt, rew = env.step(st, act)
                q_vals[act] = rew + env.discount * V[nxt]
            new_best = max(q_vals, key=q_vals.get)
            for act in env.actions:
                policy[st][act] = 1.0 if act == new_best else 0.0
            if new_best != old_best:
                stable = False

    elapsed = time.perf_counter() - start_t
    print(f"[Policy Iteration] {round_cnt} rounds done, time = {elapsed:.5f}s")
    return V, greedy_policy, elapsed, value_evolution, policy_evolution


def value_iter(env, eps=1e-4):
    V = np.zeros((env.grid_dim, env.grid_dim))
    diff_hist, step = [], 0
    start_t = time.perf_counter()
    value_evolution, policy_evolution = [], []

    while True:
        delta = 0.0
        step += 1
        for st in env.state_list:
            if st in env.final_states:
                continue
            old_v = V[st]
            q_vals = []
            for act in env.actions:
                nxt, rew = env.step(st, act)
                q_vals.append(rew + env.discount * V[nxt])
            V[st] = max(q_vals)
            delta = max(delta, abs(V[st] - old_v))
        diff_hist.append(delta)

        greedy_policy = {}
        for st in env.state_list:
            if st in env.final_states: continue
            q_dict = {}
            for act in env.actions:
                nxt, rew = env.step(st, act)
                q_dict[act] = rew + env.discount * V[nxt]
            greedy_policy[st] = max(q_dict, key=q_dict.get)
        value_evolution.append(V.copy())
        policy_evolution.append(greedy_policy.copy())

        if delta < eps:
            break

    elapsed = time.perf_counter() - start_t
    print(f"[Value Iteration] {step} iterations, time = {elapsed:.5f}s")
    return V, greedy_policy, diff_hist, elapsed, value_evolution, policy_evolution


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
            U[i, j], V[i, j] = dy, -dx  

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

def plot_iteration_evolution(value_list, policy_list, env, method_name):
    n_iter = len(value_list)
    fig, axes = plt.subplots(n_iter, 2, figsize=(8, 3 * n_iter))

    if n_iter == 1:
        axes = np.array([[axes[0], axes[1]]])

    for i, (V, pol) in enumerate(zip(value_list, policy_list)):
        ax_val = axes[i, 0]
        sns.heatmap(V, annot=True, fmt=".1f", cmap="coolwarm",
                    linewidths=0.4, linecolor='white', ax=ax_val, cbar=False)
        ax_val.set_title(f"{method_name} Value (Iter {i+1})", fontsize=9)
        ax_val.set_xticks([])
        ax_val.set_yticks([])
        for (ri, cj) in env.final_states:
            ax_val.add_patch(plt.Rectangle((cj, ri), 1, 1, fill=False, edgecolor='red', linewidth=1.8))

        plot_policy_field(axes[i, 1], pol, env, f"{method_name} Policy (Iter {i+1})")
    plt.tight_layout()
    plt.savefig(f"{method_name.lower().replace(' ', '_')}_evolution.png", dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    env = MiniGrid()

    V_pi, pi_opt, t_pi, V_evo_pi, P_evo_pi = policy_iter(env)
    plot_iteration_evolution(V_evo_pi, P_evo_pi, env, "Policy Iteration")

    V_vi, vi_opt, deltas, t_vi, V_evo_vi, P_evo_vi = value_iter(env)
    plot_iteration_evolution(V_evo_vi, P_evo_vi, env, "Value Iteration")

    plt.figure(figsize=(6, 4))
    plt.plot(deltas, marker='o')
    plt.title("Value Iteration Convergence (Δ per iteration)")
    plt.xlabel("Iteration")
    plt.ylabel("Δ (max change)")
    plt.grid(True)
    plt.savefig("value_iteration_convergence.png", dpi=300, bbox_inches='tight')
    plt.show()

    names, times = ['Policy Iteration', 'Value Iteration'], [t_pi, t_vi]
    plt.figure(figsize=(6, 4))
    plt.bar(names, times, color=['skyblue', 'salmon'])
    for i, t in enumerate(times):
        plt.text(i, t + 0.00005, f"{t:.5f}s", ha='center', va='bottom')
    plt.ylabel("Execution Time (seconds)")
    plt.title("Runtime Comparison")
    plt.tight_layout()
    plt.savefig("runtime_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()
