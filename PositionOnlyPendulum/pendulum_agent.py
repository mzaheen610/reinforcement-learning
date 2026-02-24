##RL agent training for a partially observable position only pendulum problem
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten

import popgym
from popgym.wrappers import PreviousAction, Antialias, Markovian, Flatten, DiscreteAction
from popgym.core.observability import Observability, STATE
env_classes = popgym.envs.ALL.keys()
print(env_classes)

env = popgym.envs.position_only_cartpole.PositionOnlyCartPoleEasy()

wrapped_env = PreviousAction(env)

wrapped_env = Antialias(wrapped_env)

DiscreteAction(Flatten(wrapped_env))

wrapped_env = Markovian(wrapped_env, Observability.FULL_IN_INFO_DICT)

wrapped_env.reset()
obs, reward, terminated, truncated, info = wrapped_env.step(wrapped_env.action_space.sample())

print(obs)

print(info[STATE])

wrapped_env = Flatten(wrapped_env)
print(wrapped_env.action_space)

gamma = 0.99
learning_rate = 0.01
num_episodes = 1000
batch_size = 64

model = Sequential()
model.add(Flatten(input_shape=(1,) + wrapped_env.observation_space.shape))
model.add(Dense(16, activation='relu'))
model.add(Dense(16, activation='relu'))
#final layer with tanh activation bounded between -2 to 2
model.add(Dense(1, activation='tanh', init='uniform'))
model.compile(loss="mse", optimizer="adam")
model.summary()


for _ in range(num_episodes):
  while not done:
    #determine next action based on policy
    action = model.predict(obs)
    next_obs, reward, done, _ = env.step(action) #execute action, observe state(partial observation) and reward
    #calculate gradient and update policy
    log_prob = model.get_log_prob(obs, action)
    loss = -log_prob * reward
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    obs = next_obs
  obs = env.reset()
