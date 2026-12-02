# Implementation-of-Q-Learning-Control-Algorithm-using-Gymnasium

## Aim

To implement the **Q-Learning control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an optimal action-value function that enables the agent to select suitable actions for reaching the goal state while avoiding holes.

---

## Problem Statement
Implement a model-free Q-Learning control algorithm using the Gymnasium FrozenLake-v1 environment.

The objective is to train an agent that learns the optimal action-value function Q(s,a) through repeated interaction with the environment.

The agent should:

Observe the current state.
Select an action using an epsilon-greedy strategy.
Receive a reward from the environment.
Observe the next state.
Update the Q-table using the Q-Learning update rule.
Gradually reduce exploration during training.
Learn a policy that attempts to reach the goal while avoiding holes.
Display the final Q-table.
Display the estimated state-value function.
Display the learned policy.
Plot the learning curve.
Calculate the average reward obtained over the last 1000 episodes.



## Software Requirements

### Programming Language

- Python 3

### Libraries

The following Python libraries are required:

```text
gymnasium
numpy
matplotlib
````

Install the required packages using:

```bash
pip install gymnasium numpy matplotlib
```

---

## Environment Description

The experiment uses the **FrozenLake-v1** environment provided by
Gymnasium.

FrozenLake is a grid-world reinforcement learning environment in which the
agent moves across a frozen lake.

The environment contains:

* **Start state (S)** – The initial position of the agent.
* **Frozen states (F)** – Safe states where the agent can move.
* **Hole states (H)** – Dangerous states that terminate the episode.
* **Goal state (G)** – The destination the agent attempts to reach.

The environment uses a **4 × 4 grid**, giving a total of:

```text
16 states
```

There are four possible actions:

| Action | Meaning |
| ------ | ------- |
| `0`    | Left    |
| `1`    | Down    |
| `2`    | Right   |
| `3`    | Up      |

The environment is created using:

```python
env = gym.make("FrozenLake-v1", is_slippery=True)
```

The `is_slippery=True` setting makes the environment stochastic, meaning that
the agent may not always move exactly in the intended direction.

This makes the learning problem more challenging and allows Q-Learning to
learn from interaction with a stochastic environment.

---

## Theory

### Q-Learning

Q-Learning is a **model-free reinforcement learning control algorithm** that
learns the optimal action-value function directly.

The action-value function `Q(s,a)` represents the expected return obtained
when the agent takes action `a` in state `s` and subsequently follows the
best possible policy.

The Q-Learning update rule is:

```math
Q(S_t,A_t) \leftarrow Q(S_t,A_t) +
\alpha [R_{t+1} + \gamma \max_a Q(S_{t+1},a) - Q(S_t,A_t)]
```

Where:

| Symbol               | Meaning                                   |
| -------------------- | ----------------------------------------- |
| `S_t`                | Current state                             |
| `A_t`                | Current action                            |
| `R_{t+1}`            | Reward received after taking action `A_t` |
| `S_{t+1}`            | Next state                                |
| `α`                  | Learning rate                             |
| `γ`                  | Discount factor                           |
| `Q(s,a)`             | Action-value function                     |
| `max_a Q(S_{t+1},a)` | Maximum action value in the next state    |

### Learning Rate

The learning rate `α` determines how strongly newly obtained information
changes the existing Q-value.

A larger learning rate gives more importance to newly observed information.

In this implementation:

```text
α = 0.08
```

### Discount Factor

The discount factor `γ` determines how much importance is given to future
rewards.

In this implementation:

```text
γ = 0.995
```

A value close to `1` encourages the agent to consider future rewards.

### Q-Learning Target

For a non-terminal next state, the target is:

```math
R_{t+1} + \gamma \max_a Q(S_{t+1},a)
```

For a terminal state, there is no future state value, so the target becomes:

```math
R_{t+1}
```

---

## Epsilon-Greedy Action Selection

During training, the agent uses **epsilon-greedy action selection**.

With probability `ε`, the agent explores by selecting a random action.

With probability `1 − ε`, the agent exploits by selecting the action with
the highest Q-value.

```math
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_a Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
```

The initial exploration rate is:

```text
ε = 1.0
```

The minimum exploration rate is:

```text
ε_min = 0.01
```

The exploration rate is gradually reduced using:

```text
ε = max(ε_min, ε × ε_decay)
```

In this implementation:

```text
ε_decay = 0.9992
```

This allows the agent to explore different actions during the early stages
of training and gradually exploit the learned Q-values.

---

## Algorithm

### Q-Learning Algorithm

1. Create the `FrozenLake-v1` environment.
2. Determine the number of states and actions.
3. Initialize the Q-table with zeros.
4. Set the learning rate `α`.
5. Set the discount factor `γ`.
6. Initialize the exploration rate `ε`.
7. Repeat for the specified number of episodes:

   * Reset the environment.
   * Obtain the initial state.
   * Select an action using the epsilon-greedy strategy.
   * Execute the action.
   * Observe the reward and next state.
   * Calculate the Q-Learning target.
   * Update the Q-value.
   * Move to the next state.
   * Continue until the episode terminates.
   * Store the total reward.
   * Reduce epsilon.
8. Calculate the state-value function from the Q-table.
9. Extract the greedy policy from the Q-table.
10. Display the final Q-table.
11. Display the estimated state-value function.
12. Display the learned policy.
13. Calculate the average reward over the last 1000 episodes.
14. Plot the learning curve.
15. Close the environment.

---

## Python Program

```python
# -------------------------------------------------
# 6x6 FrozenLake Environment Setup & Training
# -------------------------------------------------

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


# Define a custom 6x6 map layout
# S: Start, F: Frozen, H: Hole, G: Goal
custom_map_6x6 = [
    "SFFFFF",
    "FHFHFF",
    "FFFHFF",
    "FHFFHF",
    "FHFHFF",
    "FHFHFG"
]

env_6x6 = gym.make("FrozenLake-v1", desc=custom_map_6x6, is_slippery=True)

n_states_6x6 = env_6x6.observation_space.n
n_actions_6x6 = env_6x6.action_space.n

# Hyperparameters tuned for even better/faster propagation on 6x6 grid
learning_rate = 0.08    # Slightly lower to handle stochastic slips smoothly
gamma = 0.995           # Higher discount factor to better propagate rewards over longer paths

epsilon = 1.0
epsilon_min = 0.01      # Lower minimum epsilon to allow near-pure exploitation at the end
epsilon_decay = 0.9992  # Decays slightly faster to transition to exploitation sooner once paths are found

num_episodes = 40000    # We can reduce episodes since learning propagates more efficiently

# Re-initialize Q-table and environment
env_6x6 = gym.make("FrozenLake-v1", desc=custom_map_6x6, is_slippery=True)
Q_6x6 = np.zeros((n_states_6x6, n_actions_6x6))

def choose_action_6x6(state, epsilon):
    if np.random.random() < epsilon:
        return env_6x6.action_space.sample()
    # Handle tie-breaking randomly instead of always choosing the first index (0/Left)
    q_values = Q_6x6[state]
    return int(np.random.choice(np.flatnonzero(q_values == q_values.max())))

episode_rewards_6x6 = []
curr_epsilon = epsilon

for episode in range(num_episodes):
    state, _ = env_6x6.reset()
    total_reward = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = choose_action_6x6(state, curr_epsilon)
        next_state, reward, terminated, truncated, _ = env_6x6.step(action)

        # Bellman Equation update
        best_next_action = np.max(Q_6x6[next_state])
        td_target = reward + gamma * best_next_action * (not terminated)
        Q_6x6[state, action] += learning_rate * (td_target - Q_6x6[state, action])

        state = next_state
        total_reward += reward

    episode_rewards_6x6.append(total_reward)
    curr_epsilon = max(epsilon_min, curr_epsilon * epsilon_decay)

    if (episode + 1) % 5000 == 0:
        print(f"Episode {episode+1}/{num_episodes} - Last 1000 avg reward: {np.mean(episode_rewards_6x6[-1000:]):.4f} (Epsilon: {curr_epsilon:.3f})")

# Reshaped Display Functions
def print_value_function_6x6(q_table):
    values = np.max(q_table, axis=1)
    print("\nEstimated 6x6 State-Value Function:")
    print(np.round(values.reshape(6, 6), 3))

def print_policy_6x6(q_table):
    policy = np.argmax(q_table, axis=1)
    action_symbols = {0: "L", 1: "D", 2: "R", 3: "U"}
    policy_grid = np.array([
        action_symbols[action] for action in policy
    ]).reshape(6, 6)
    print("\nLearned 6x6 Policy:")
    print(policy_grid)

# Output Results dynamically using the updated Q-table
print("Name: Sriram R")
print("Reg no:212223230215")
print("\nFinal 6x6 Q-table (Sample of first 5 states):")
print(np.round(Q_6x6[:5], 3))

# Re-extract and display current values
print_value_function_6x6(Q_6x6)
print_policy_6x6(Q_6x6)

average_reward_6x6 = np.mean(episode_rewards_6x6[-1000:])
print("\nAverage reward over last 1000 episodes (6x6):", average_reward_6x6)

# -------------------------------------------------
# Plot Learning Curve (6x6)
# -------------------------------------------------
print("Name: Sriram R")
print("Reg no:212223230215")
window = 1000
moving_average_6x6 = np.convolve(
    episode_rewards_6x6,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(8, 5))
plt.plot(moving_average_6x6)
plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("Q-Learning Curve - FrozenLake (6x6)")
plt.grid(True)
plt.show()

env_6x6.close()









```
---

## Output

<img width="692" height="453" alt="image" src="https://github.com/user-attachments/assets/e1e9d7ef-c9aa-4788-97d2-fc1cd13d5032" />


<img width="718" height="485" alt="image" src="https://github.com/user-attachments/assets/760a3539-d185-4b64-b726-8233431f6a03" />


### Result

The Q-Learning algorithm was successfully implemented in FrozenLake-v1, learning Q-values through repeated interaction using Q-table updates and an epsilon-greedy strategy.
The learned Q-table produced the state-value function and greedy policy, while the learning curve and final average reward were used to evaluate performance.

### Inference

The experiment demonstrates that Q-Learning is a model-free control algorithm that learns a suitable policy through trial and error without requiring a predefined environment model.
Through exploration and exploitation, the agent improves its Q-values and learns to reach the goal while avoiding holes in the stochastic FrozenLake environment.

