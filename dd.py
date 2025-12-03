# %%
import numpy as np
import random
import time
import gymnasium as gym

# ------------------------------
# 1) Create environment - EXCELLENT!
# ------------------------------
custom_map = [
    'FFFFFFFFF',
    'FFFFFFFFF',
    'SFFHHHFFG'
]

map_desc = custom_map
is_slippery_setting = False
env = gym.make(
    'FrozenLake-v1',
    is_slippery=is_slippery_setting,
    desc=map_desc,
    render_mode="rgb_array"
)

nS = env.observation_space.n
nA = env.action_space.n

episodes = 30000
alpha = 0.4
gamma = 0.98
eps_start = 1.0
eps_min = 0.1
eps_decay = 0.999

print(f"Environment: {nS} states, {nA} actions")
print(f"Map size: {len(custom_map)}x{len(custom_map[0])}")


# %%

# ------------------------------
# 2) Epsilon-greedy policy - EXCELLENT!
# ------------------------------
def epsilon_greedy(Q, s, epsilon):
    if random.random() < epsilon:
        return random.randrange(nA)
    return np.argmax(Q[s])


# %%

# ------------------------------
# 3) Q-LEARNING - VERSION AMÉLIORÉE
# ------------------------------
def q_learning(env, episodes=3000, alpha=0.1, gamma=0.99,
               eps_start=1.0, eps_min=0.05, eps_decay=0.995):
    Q = np.zeros((nS, nA))
    epsilon = eps_start
    rewards_history = []

    for ep in range(episodes):
        s, info = env.reset()
        done = False
        total_reward = 0

        while not done:
            a = epsilon_greedy(Q, s, epsilon)
            s2, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated

            # Q-learning update
            Q[s, a] += alpha * (r + gamma * np.max(Q[s2]) - Q[s, a])

            s = s2
            total_reward += r

        rewards_history.append(total_reward)
        epsilon = max(eps_min, epsilon * eps_decay)

        # Monitoring
        if ep % 5000 == 0:
            recent_avg = np.mean(rewards_history[-1000:]) if len(rewards_history) >= 1000 else np.mean(rewards_history)
            print(f"Q-Learning - Episode {ep}, ε: {epsilon:.3f}, Recent Avg: {recent_avg:.3f}")

    return Q, rewards_history


# %%

# ------------------------------
# 4) SARSA - VERSION AMÉLIORÉE
# ------------------------------
def sarsa(env, episodes=3000, alpha=0.1, gamma=0.99,
          eps_start=1.0, eps_min=0.05, eps_decay=0.999):
    Q = np.zeros((nS, nA))
    epsilon = eps_start
    rewards_history = []

    for ep in range(episodes):
        s, info = env.reset()
        a = epsilon_greedy(Q, s, epsilon)
        done = False
        total_reward = 0

        while not done:
            s2, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated

            a2 = epsilon_greedy(Q, s2, epsilon) if not done else 0

            # SARSA update
            Q[s, a] += alpha * (r + gamma * Q[s2, a2] - Q[s, a])

            s, a = s2, a2
            total_reward += r

        rewards_history.append(total_reward)
        epsilon = max(eps_min, epsilon * eps_decay)

        # Monitoring
        if ep % 5000 == 0:
            recent_avg = np.mean(rewards_history[-1000:]) if len(rewards_history) >= 1000 else np.mean(rewards_history)
            print(f"SARSA - Episode {ep}, ε: {epsilon:.3f}, Recent Avg: {recent_avg:.3f}")

    return Q, rewards_history


# %%

# ------------------------------
# 5) Entraînement COMPARATIF
# ------------------------------
print("🚀 Training Q-learning...")
Q_ql, rewards_ql = q_learning(env, episodes, alpha, gamma, eps_start, eps_min, eps_decay)

print("\n🚀 Training SARSA...")
Q_sarsa, rewards_sarsa = sarsa(env, episodes, alpha, gamma, eps_start, eps_min, eps_decay)

print("✅ Training complete!")


# %%

# ------------------------------
# 6) Visualisation - EXCELLENT!
# ------------------------------
def show_policy(Q, map_desc=map_desc, title="Policy"):
    arrow_map = {0: '←', 1: '↓', 2: '→', 3: '↑'}
    policy = np.argmax(Q, axis=1)
    arrows = [arrow_map[a] for a in policy]

    rows, cols = len(map_desc), len(map_desc[0])
    grid = np.array(arrows).reshape(rows, cols)

    print(f"\n{title}:")
    for r in range(rows):
        row_display = []
        for c in range(cols):
            cell = map_desc[r][c]
            if cell == 'S':
                row_display.append('S')
            elif cell == 'G':
                row_display.append('G')
            elif cell == 'H':
                row_display.append('H')  # Montrer les trous
            else:
                row_display.append(grid[r][c])
        print(" ".join(row_display))


show_policy(Q_ql, title="🎯 Q-Learning Optimal Policy")
show_policy(Q_sarsa, title="🎯 SARSA Optimal Policy")


# %%

# ------------------------------
# 7) Test des politiques
# ------------------------------
def run_agent(env, Q, delay=0.4, render=True):
    """Plays one episode using the greedy policy from Q-table."""
    if render:
        env_test = gym.make(
            'FrozenLake-v1',
            desc=map_desc,
            is_slippery=is_slippery_setting,
            render_mode="human"
        )
    else:
        env_test = env

    s, info = env_test.reset()
    done = False
    total_reward = 0
    steps = 0

    while not done and steps < 100:
        a = np.argmax(Q[s])
        s, r, terminated, truncated, info = env_test.step(a)
        done = terminated or truncated
        total_reward += r
        steps += 1
        if render:
            time.sleep(delay)

    if render:
        env_test.close()

    return total_reward


# Test avec rendu
print("\n🎬 Testing Q-Learning policy with rendering...")
reward_ql = run_agent(env, Q_ql, delay=0.3)
print(f"Q-Learning episode reward: {reward_ql}")

print("\n🎬 Testing SARSA policy with rendering...")
reward_sarsa = run_agent(env, Q_sarsa, delay=0.3)
print(f"SARSA episode reward: {reward_sarsa}")

# %%

# Test sans rendu pour statistiques
print("\n📊 Testing policies (multiple runs, no rendering)...")


def test_policy_multiple(env, Q, num_runs=20):
    successes = 0
    for i in range(num_runs):
        reward = run_agent(env, Q, delay=0, render=False)
        if reward > 0:
            successes += 1
    return successes / num_runs


ql_success = test_policy_multiple(env, Q_ql)
sarsa_success = test_policy_multiple(env, Q_sarsa)

print(f"Q-Learning success rate: {ql_success:.1%}")
print(f"SARSA success rate: {sarsa_success:.1%}")

# %%

# ------------------------------
# 8) Nettoyage final
# ------------------------------
env.close()
print("\n🎉 Script terminé avec succès!")