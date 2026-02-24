import gymnasium as gym

# Create our training environment (no on-screen rendering to avoid pygame issues)
# If you want frames programmatically, use render_mode="rgb_array" instead.
env = gym.make("Pendulum-v1", render_mode="human")

# Reset environment to start a new episode
observation, info = env.reset()
# observation: what the agent can "see" - pendulum angle and angular velocity (continuous)
# info: extra debugging information (usually not needed for basic learning)

print(f"Starting observation: {observation}")
# Example output: [ 0.01234567 -0.00987654]  # [cos(theta), sin(theta), theta_dot] for Pendulum-v1

episode_over = False
total_reward = 0

while not episode_over:
    # Choose an action: continuous torque (e.g. shape (1,), float in action_space.bounds)
    action = env.action_space.sample()  # Random action for now - real agents will be smarter!

    # Take the action and see what happens
    observation, reward, terminated, truncated, info = env.step(action)

    # reward: +1 for each step the pole stays upright
    # terminated: True if pole falls too far (agent failed)
    # truncated: True if we hit the time limit (500 steps)

    total_reward += reward
    episode_over = terminated or truncated

print(f"Episode finished! Total reward: {total_reward}")
env.close()