#%%
import numpy as np
import random
import time

try:
    import gymnasium as gym
except ImportError:
    import gym

# ------------------------------
# 1) Create environment
# ------------------------------
custom_map = [
    'FFFFFFFFFFFFF',
    'FFFFFFFFFFFFF',
    'FFFFFFFFFFFFF',
    'SFHHHHHHHHHFG'
]


map_desc = custom_map
# Create env with human rendering so a window appears when stepping
env = gym.make(
    'FrozenLake-v1',
    is_slippery=True,
    desc=map_desc,
    render_mode="rgb_array"   #
)
#env = gym.make("CliffWalking-v1", render_mode=None)   # Uncomment for Cliff

nS = env.observation_space.n
nA = env.action_space.n

#%%
# ------------------------------
# 2) Epsilon-greedy policy
# ------------------------------
def epsilon_greedy(Q, s, epsilon):
    if random.random() < epsilon:
        return random.randrange(nA)
    return np.argmax(Q[s])


#%%
# ------------------------------
# 3) Q-LEARNING
# ------------------------------
def q_learning(env, episodes=10000, alpha=0.1, gamma=0.99,
               eps_start=1.0, eps_min=0.05, eps_decay=0.995):

    Q = np.zeros((nS, nA))
    epsilon = eps_start

    for ep in range(episodes):
        s, info = env.reset()
        done = False

        while not done:
            a = epsilon_greedy(Q, s, epsilon)
            s2, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated

            # Q-learning update
            Q[s, a] += alpha * (r + gamma * np.max(Q[s2]) - Q[s, a])

            s = s2

        epsilon = max(eps_min, epsilon * eps_decay)

    return Q


#%%
# ------------------------------
# 4) SARSA
# ------------------------------
def sarsa(env, episodes=10000, alpha=0.1, gamma=0.99,
          eps_start=1.0, eps_min=0.05, eps_decay=0.995):

    Q = np.zeros((nS, nA))
    epsilon = eps_start

    for ep in range(episodes):
        s, info = env.reset()
        a = epsilon_greedy(Q, s, epsilon)
        done = False

        while not done:
            s2, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated
            a2 = epsilon_greedy(Q, s2, epsilon) if not done else 0


            # SARSA update
            Q[s, a] += alpha * (r + gamma * Q[s2, a2] - Q[s, a])

            s, a = s2, a2

        epsilon = max(eps_min, epsilon * eps_decay)

    return Q


#%%
# ------------------------------
# 5) Choose which algorithm to train
# ------------------------------
method = "qlearning"  # change to "sarsa"

if method == "qlearning":
    print("Training Q-learning...")
    Q = q_learning(env)
else:
    print("Training SARSA...")
    Q = sarsa(env)

print("Training complete.")


#%%
# ------------------------------
# 6) Visualize the optimal policy
# ------------------------------


def show_policy(Q, map_desc=map_desc):
    arrow_map = {0: '←', 1: '↓', 2: '→', 3: '↑'}

    # Get the greedy policy from Q
    policy = np.argmax(Q, axis=1)
    arrows = [arrow_map[a] for a in policy]

    # Get map dimensions
    rows, cols = len(map_desc), len(map_desc[0])
    grid = np.array(arrows).reshape(rows, cols)

    print("\nOptimal Policy:")
    for r in range(rows):
        row_display = []
        for c in range(cols):
            if map_desc[r][c] == 'S':
                row_display.append('S')
            elif map_desc[r][c] == 'G':
                row_display.append('G')
            else:
                row_display.append(grid[r][c])
        print(" ".join(row_display))


show_policy(Q)


#%%
# ------------------------------
# 7) Run one episode with rendering
# ------------------------------
def run_agent(env, Q, delay=0.4):
    """Plays one episode using the greedy policy from Q-table."""

    # IMPORTANT: DO NOT use env.spec.id → use FrozenLake-v1 directly
    env2 = gym.make(
        "FrozenLake-v1",
        is_slippery=True,
        desc=map_desc,
        render_mode="human"
    )

    s, info = env2.reset()
    done = False
    total_reward = 0

    while not done:
        a = np.argmax(Q[s])
        s, r, terminated, truncated, info = env2.step(a)
        done = terminated or truncated
        total_reward += r
        time.sleep(delay)

    # keep window alive
    try:
        import pygame
        for _ in range(40):
            pygame.event.pump()
            time.sleep(0.03)
    except:
        pass

    env2.close()
    return total_reward



#%%
reward = run_agent(env, Q)
print("\nEpisode reward:", reward)
