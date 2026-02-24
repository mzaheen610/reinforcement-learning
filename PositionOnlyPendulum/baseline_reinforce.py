"""Baseline REINFORCE for Position-Only Pendulum

This script implements the REINFORCE policy-gradient algorithm using a
simple feed-forward policy network that conditions only on the current
observation (position). It records episode returns to `returns.csv`.

Usage:
    python3 baseline_reinforce.py

Requirements: see `requirements.txt` in the project root.
"""
import os
import csv
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

try:
    import popgym
    from popgym.wrappers import PreviousAction, Antialias, Flatten
except Exception as e:
    raise RuntimeError("popgym is required. Install with `pip install popgym`.")


def make_env():
    env = popgym.envs.position_only_pendulum.PositionOnlyPendulum()
    env = PreviousAction(env)
    env = Antialias(env)
    env = Flatten(env)
    return env


class Policy(tf.keras.Model):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = tf.keras.Sequential([
            layers.Input(shape=(obs_dim,)),
            layers.Dense(32, activation='relu'),
            layers.Dense(32, activation='relu'),
            layers.Dense(act_dim, activation='tanh'),
        ])
        # Learnable log std (one per action dim)
        self.log_std = tf.Variable(initial_value=-1.0 * tf.ones(act_dim), trainable=True)

    def call(self, x):
        return self.net(x)


def gaussian_log_prob(mean, log_std, x):
    # mean, log_std, x all shape (..., act_dim)
    pre_sum = -0.5 * (((x - mean) / tf.exp(log_std))**2 + 2.0 * log_std + tf.math.log(2.0 * np.pi))
    return tf.reduce_sum(pre_sum, axis=-1)


def scale_action_from_tanh(mean_tanh, env):
    # mean_tanh in [-1,1]. Scale to env.action_space low/high.
    low = env.action_space.low
    high = env.action_space.high
    center = (high + low) / 2.0
    scale = (high - low) / 2.0
    return mean_tanh * scale + center


def train(num_episodes=1000, gamma=0.99, learning_rate=1e-3, max_steps_per_episode=500):
    env = make_env()
    obs_shape = env.observation_space.shape
    obs_dim = int(np.prod(obs_shape))
    act_dim = int(np.prod(env.action_space.shape))

    policy = Policy(obs_dim, act_dim)
    optimizer = tf.keras.optimizers.Adam(learning_rate)

    returns_log = []

    for ep in range(1, num_episodes + 1):
        obs = env.reset()
        ep_rewards = []
        ep_obs = []
        ep_actions = []
        ep_logps = []

        done = False
        steps = 0
        while not done and steps < max_steps_per_episode:
            obs_flat = np.asarray(obs).reshape(-1)
            obs_tensor = tf.expand_dims(tf.convert_to_tensor(obs_flat, dtype=tf.float32), axis=0)

            mean_tanh = policy(obs_tensor)  # shape (1, act_dim), values in [-1,1]
            mean_unscaled = scale_action_from_tanh(mean_tanh.numpy()[0], env)

            std = tf.exp(policy.log_std)
            eps = np.random.normal(size=act_dim)
            action = mean_unscaled + (std.numpy() * eps)
            action = np.clip(action, env.action_space.low, env.action_space.high)

            next_obs, reward, terminated, truncated, info = env.step(action.tolist())
            done = bool(terminated or truncated)

            # compute log prob of the action under policy (in unscaled space)
            mean_unscaled_tf = tf.convert_to_tensor(mean_unscaled.reshape(1, -1), dtype=tf.float32)
            action_tf = tf.convert_to_tensor(action.reshape(1, -1), dtype=tf.float32)
            logp = gaussian_log_prob(mean_unscaled_tf, policy.log_std[None, :], action_tf).numpy()[0]

            ep_obs.append(obs_flat)
            ep_actions.append(action)
            ep_logps.append(logp)
            ep_rewards.append(reward)

            obs = next_obs
            steps += 1

        # Compute discounted returns
        returns = []
        G = 0.0
        for r in reversed(ep_rewards):
            G = r + gamma * G
            returns.insert(0, G)
        returns = np.array(returns, dtype=np.float32)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # Update policy: REINFORCE (one update using the whole episode)
        with tf.GradientTape() as tape:
            loss_terms = []
            for obs_i, act_i, logp_i, ret_i in zip(ep_obs, ep_actions, ep_logps, returns):
                # Negative log likelihood times return
                loss_terms.append(-logp_i * ret_i)
            loss = tf.reduce_mean(loss_terms)

        grads = tape.gradient(loss, policy.trainable_variables)
        optimizer.apply_gradients(zip(grads, policy.trainable_variables))

        total_reward = float(np.sum(ep_rewards))
        returns_log.append((ep, total_reward))

        if ep % 10 == 0:
            print(f"Episode {ep:4d}: return={total_reward:.2f} steps={steps}")

    # Save returns to CSV
    out_path = os.path.join(os.path.dirname(__file__), 'returns.csv')
    with open(out_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['episode', 'return'])
        writer.writerows(returns_log)

    print(f"Training finished. Returns saved to {out_path}")


if __name__ == '__main__':
    start = time.time()
    train(num_episodes=200, gamma=0.99, learning_rate=1e-3, max_steps_per_episode=500)
    print(f"Elapsed: {time.time() - start:.1f}s")
