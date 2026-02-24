"""
Implementation of QLearning on a NxN grid world problem

To run this script, ensure you have numpy and matplotlib installed:

# create and activate a virtual env (recommended)
python3 -m venv .venv
source .venv/bin/activate

# install required packages
pip install --upgrade pip
pip install numpy matplotlib

# run the script
python3 qlearningModel.py
"""

import numpy as np
import matplotlib.pyplot as plt

class QLearningModel:
    def __init__(
        self,
        grid_size=5,
        start_state=(0, 0),
        goal_state=(4, 4),
        goal_reward=100,
        obstacle_reward=-10,
        step_reward=-1,
        obstacles=[(1, 1), (1, 3), (3, 1), (3, 3)],
        exploration_rate=0.3,
        learning_rate=0.3,
        discount_factor=0.99,
        episodes=10000,
    ):
        self.grid_size = grid_size
        self.start_state = start_state
        self.goal_state = goal_state
        self.obstacles = obstacles
        self.actions = ["up", "down", "left", "right"]
        self.exploration_rate = exploration_rate
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.episodes = episodes
        self.max_steps = 4 * grid_size * grid_size
        self.q_table = np.zeros(
            (grid_size * grid_size, len(self.actions))
        )  # q values for every state-action pair, states are flattened
        self.rewards = [step_reward for _ in range(self.grid_size ** 2)]
        self.rewards[self.to_state_index(goal_state[0], goal_state[1], grid_size)] = (
            goal_reward
        )
        for obs in obstacles:
            self.rewards[self.to_state_index(obs[0], obs[1], grid_size)] = (
                obstacle_reward
            )
        self.cumulative_rewards = []
        assert self.validate_inputs(), "Invalid grid or obstacle configuration!"

    def to_state_index(self, row, col, n_cols):
        return row * n_cols + col

    def to_coords(self, state_index, n_cols):
        return divmod(state_index, n_cols)

    def update_state(self, state, action):
        row, col = state
        if action == 0: #up 
            row = max(0, row - 1)
        elif action == 1: #down
            row = min(self.grid_size - 1, row + 1)
        elif action == 2: #left 
            col = max(0, col - 1)
        elif action == 3: #right
            col = min(self.grid_size - 1, col + 1)
        return (row, col)

    def validate_inputs(self):
        for obj in [self.start_state, self.goal_state]:
            if obj[0] >= self.grid_size or obj[1] >= self.grid_size:
                return False
            for obstacle in self.obstacles:
                if obstacle[0] >= self.grid_size | obstacle[1] >= self.grid_size:
                    return False
        return True

    def learn_values(self):
        for i in range(self.episodes):
            # initialize state
            state = self.start_state
            cumulative_reward = 0
            for j in range(self.max_steps):  # for each step in episode
                # choosing action using the policy derived from q values
                # choose max action with prob 1-exploration_rate, else random action
                s = self.to_state_index(state[0], state[1], self.grid_size)
                if np.random.rand() < self.exploration_rate:
                    choice = np.random.randint(len(self.actions))
                else:
                    choice = np.argmax(self.q_table[s])
                next_state = self.update_state(state, choice)
                s_dash = self.to_state_index(
                    next_state[0], next_state[1], self.grid_size
                )
                reward = self.rewards[s_dash]
                # best action from s_dash
                next_choice = np.argmax(self.q_table[s_dash])
                self.q_table[s][choice] += self.learning_rate * (
                    reward
                    + self.discount_factor * self.q_table[s_dash][next_choice]
                    - self.q_table[s][choice]
                )
                #find cumulative reward (discounted) per episode
                discounted_reward = (self.discount_factor ** j) * reward
                cumulative_reward += discounted_reward
                if next_state == self.goal_state:
                    break
                state = next_state

            self.cumulative_rewards.append(cumulative_reward)
    def display_optimal_policy(self):
        """
        Displays the learned optimal policy on the grid.
        """
        print("\nOptimal Policy (Best Action Grid):")
        # Define symbols for actions, goal, and obstacles
        action_symbols = {0: '↑', 1: '↓', 2: '←', 3: '→'}
        goal_symbol = 'G'
        obstacle_symbol = 'X'

        # Create an empty grid to store the policy
        policy_grid = [['' for _ in range(self.grid_size)] for _ in range(self.grid_size)]

        # Iterate through each cell of the grid
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                state_coords = (row, col)

                # Check for special states first
                if state_coords == self.goal_state:
                    policy_grid[row][col] = goal_symbol
                    continue
                if state_coords in self.obstacles:
                    policy_grid[row][col] = obstacle_symbol
                    continue

                # It's a regular state, so find the best action from the Q-table
                state_index = self.to_state_index(row, col, self.grid_size)
                best_action_index = np.argmax(self.q_table[state_index])
                policy_grid[row][col] = action_symbols[best_action_index]

        # Print the formatted grid
        for row_data in policy_grid:
            print(" | ".join(f"{cell:^3}" for cell in row_data))
            print("-" * (5 * self.grid_size - 1))


#Helper functions for input parsing and validation
def get_int(prompt, default):
    while True:
        val_str = input(f"{prompt} [{default}]: ")
        if not val_str:
            return default
        try:
            return int(val_str)
        except ValueError:
            print("Invalid input. Please enter a whole number.")

def get_float(prompt, default):
    while True:
        val_str = input(f"{prompt} [{default}]: ")
        if not val_str:
            return default
        try:
            return float(val_str)
        except ValueError:
            print("Invalid input. Please enter a number.")

def get_tuple(prompt, default):
    default_str = f"{default[0]},{default[1]}"
    while True:
        val_str = input(f"{prompt} (e.g., 'x,y') [{default_str}]: ")
        if not val_str:
            return default
        try:
            parts = [int(p.strip()) for p in val_str.split(',')]
            if len(parts) == 2:
                return tuple(parts)
            else:
                print("Invalid format. Please enter two numbers separated by a comma (e.g., '3,4').")
        except (ValueError, IndexError):
            print("Invalid input. Please enter integer coordinates.")

def get_list_of_tuples(prompt, default):
    default_str = ";".join([f"{t[0]},{t[1]}" for t in default]) if default else "None"
    while True:
        val_str = input(f"{prompt} (e.g., 'x1,y1;x2,y2') [{default_str}]: ")
        if not val_str:
            return default
        if val_str.lower() == 'none':
            return []
        try:
            pairs = val_str.split(';')
            result = []
            for pair in pairs:
                parts = [int(p.strip()) for p in pair.split(',')]
                if len(parts) == 2:
                    result.append(tuple(parts))
                else:
                    raise ValueError("Invalid pair format")
            return result
        except (ValueError, IndexError):
            print("Invalid format. Please use 'x,y' pairs separated by semicolons ';'.")


if __name__ == "__main__":
    params = {}
    print("Please configure the Q-Learning Model parameters.")
    print("Press ENTER to use the default value shown in [brackets].\n")
    #Prompt user for each parameter
    params['grid_size'] = get_int("Enter grid size (N for an N x N grid)", 5)
    params['start_state'] = get_tuple("Enter start state", (0, 0))
    params['goal_state'] = get_tuple("Enter goal state", (4, 4))
    print("-" * 20)
    params['goal_reward'] = get_int("Enter goal reward", 100)
    params['obstacle_reward'] = get_int("Enter obstacle reward", -10)
    params['step_reward'] = get_int("Enter step reward (cost for each move)", -1)
    params['obstacles'] = get_list_of_tuples("Enter obstacles", [(1, 1), (1, 3), (3, 1), (3, 3)])
    print("-" * 20)
    params['exploration_rate'] = get_float("Enter exploration rate (epsilon)", 0.3)
    params['learning_rate'] = get_float("Enter learning rate (alpha)", 0.3)
    params['discount_factor'] = get_float("Enter discount factor (gamma)", 0.99)
    params['episodes'] = get_int("Enter number of training episodes", 10000)

    q_learning_model = QLearningModel(**params)
    q_learning_model.learn_values()
    #Plot rewards per episode curve
    plt.plot(q_learning_model.cumulative_rewards)
    plt.xlabel('Episode')
    plt.ylabel('Cumulative Reward')
    plt.title('Learning Curve')
    plt.show()
    print("Trained Q-Table:")
    print(np.floor(q_learning_model.q_table))
    q_learning_model.display_optimal_policy()
