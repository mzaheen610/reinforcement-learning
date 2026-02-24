import numpy as np
import matplotlib.pyplot as plt

# Cliff Walking environment
class CliffEnv:
    def __init__(self):
        self.rows, self.cols = 4, 12
        self.start = (3, 0)
        self.goal = (3, 11)
        self.cliff = [(3, i) for i in range(1, 11)]
        self.reset()
    
    def reset(self):
        self.state = self.start
        return self.state
    
    def step(self, action):
        r, c = self.state
        if action == 0:   # up
            r = max(0, r - 1)
        elif action == 1: # right
            c = min(self.cols - 1, c + 1)
        elif action == 2: # down
            r = min(self.rows - 1, r + 1)
        elif action == 3: # left
            c = max(0, c - 1)

        new_state = (r, c)
        reward = -1
        done = False

        if new_state in self.cliff:
            reward = -100
            new_state = self.start
        elif new_state == self.goal:
            done = True

        self.state = new_state
        return new_state, reward, done

# ε-greedy action selection
def epsilon_greedy(Q, state, epsilon):
    if np.random.rand() < epsilon:
        return np.random.randint(4)
    else:
        return np.argmax(Q[state])

# Run episodes for SARSA or Q-learning
def run(env, episodes=500, alpha=0.1, gamma=0.9, epsilon=0.1, method="sarsa"):
    Q = np.zeros((env.rows, env.cols, 4))
    rewards = []

    for _ in range(episodes):
        s = env.reset()
        a = epsilon_greedy(Q, s, epsilon)
        total_reward = 0

        while True:
            s_next, r, done = env.step(a)
            total_reward += r

            if method == "sarsa":
                a_next = epsilon_greedy(Q, s_next, epsilon)
                Q[s][a] += alpha * (r + gamma * Q[s_next][a_next] - Q[s][a])
                a = a_next
            else:  # Q-learning
                Q[s][a] += alpha * (r + gamma * np.max(Q[s_next]) - Q[s][a])
                a = epsilon_greedy(Q, s_next, epsilon)

            s = s_next
            if done:
                break

        rewards.append(total_reward)

    return rewards, Q

# Compare SARSA vs Q-learning
env = CliffEnv()
rewards_sarsa, _ = run(env, method="sarsa")
rewards_q, _ = run(env, method="qlearning")

plt.plot(np.convolve(rewards_sarsa, np.ones(10)/10, mode='valid'), label="SARSA")
plt.plot(np.convolve(rewards_q, np.ones(10)/10, mode='valid'), label="Q-learning")
plt.xlabel("Episodes")
plt.ylabel("Average Reward (last 10)")
plt.legend()
plt.title("Cliff Walking: SARSA vs Q-learning")
plt.show()