# DQN from Scratch

Deep Q-Network (DQN) and Double DQN agents written in PyTorch and compared on three environments: a custom grid world, CartPole and FrozenLake.

## How it works

The same training loop is used everywhere. Only the state encoding and a few settings change between environments.

- **Q-network:** one hidden layer of 64 units with ReLU and a linear output
- **Experience replay:** a buffer of 10,000 transitions, sampled in batches of 64
- **Target network:** a frozen copy of the Q-network, updated every 500 or 1,000 steps
- **Exploration:** epsilon-greedy, decaying from 1.0 by 1% per episode to a minimum of 0.01

**Double DQN** changes one step. DQN uses the target network both to pick the best next action and to score it, which tends to overestimate values. Double DQN picks the action with the main network and scores it with the target network.

## Environments

| Environment | Goal | Network input | Actions |
|---|---|---|---:|
| **Grid world** | Pick up an item and deliver it on a 6x6 grid with five obstacles | One-hot position and carry flag (72) | 6 |
| **CartPole-v1** | Keep a pole balanced for up to 500 steps | Cart and pole measurements (4) | 2 |
| **FrozenLake-v1** | Cross a slippery 4x4 lake without falling in a hole | One-hot position (16) | 4 |

<img src="images/grid_world.png" width="340" alt="6x6 grid with the agent, item, target and five obstacles">

The grid world gives -1 per step, -20 for hitting an obstacle, +25 for the pickup and +100 for the delivery. Episodes stop after 50 steps.

## Results

The saved models, tested without exploration:

| Environment | Test episodes | DQN | Double DQN |
|---|---:|---|---|
| **Grid world** | 1,000 | 100% delivered, average reward 113 | 100% delivered, average reward 113 |
| **CartPole-v1** | 200 | 500 out of 500 every time | 500 out of 500 every time |
| **FrozenLake-v1** | 5,000 | Reached the goal 74% of the time | Reached the goal 63% of the time |

FrozenLake moves the agent in an unintended direction two times out of three, so even a good policy fails sometimes.

### Training: DQN vs. Double DQN

**Grid world:** DQN found successful deliveries earlier. Double DQN started later but had fewer drops once it had learned the task.

![Grid world training rewards](images/gridworld_dqn_vs_double_dqn.png)

**CartPole:** Double DQN improved first, but DQN reached the maximum of 500 much sooner. Both stayed unstable until late in training.

![CartPole training rewards](images/cartpole_dqn_vs_double_dqn.png)

**FrozenLake:** DQN began reaching the goal regularly after about 300 episodes, and Double DQN after about 500.

![FrozenLake training rewards](images/frozenlake_dqn_vs_double_dqn.png)

**Takeaway:** both algorithms solved the grid world and CartPole, and Double DQN showed no clear advantage on problems this small. Each was trained once per environment, so some of the differences may be chance.

## Training settings

All runs used Adam with a learning rate of 0.001, a discount factor of 0.99 and Huber loss.

| Environment | Episodes | Target network update |
|---|---:|---:|
| Grid world | 300 | Every 500 steps |
| CartPole-v1 | 1,000 | Every 1,000 steps |
| FrozenLake-v1 | 1,000 | Every 500 steps |

## Files

| File | Contents |
|---|---|
| `dqn.ipynb` | DQN: training, evaluation and plots |
| `double_dqn.ipynb` | Double DQN, plus the comparison with DQN |
| `dqn_*.pth`, `ddqn_*.pth` | Trained weights for each environment |
| `dqn_*_history.csv` | DQN training history, used for the comparison plots |

## Run it

```bash
pip install -r requirements.txt
jupyter notebook
```

Run `dqn.ipynb` first, then `double_dqn.ipynb`. Training is not seeded, so results vary between runs. Running the notebooks overwrites the saved weights and history files.

## References

- Mnih et al. (2015), *Human-level control through deep reinforcement learning*
- van Hasselt et al. (2016), [*Deep Reinforcement Learning with Double Q-learning*](https://arxiv.org/abs/1509.06461)
- [PyTorch DQN tutorial](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html)

## Authors

Aria Orni and Ohan Ahmad
