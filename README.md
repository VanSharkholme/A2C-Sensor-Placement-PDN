# A2C for Sensor Placement Optimization

This project uses Deep Reinforcement Learning (DRL) to solve the optimal sensor placement problem in a 2D space. It employs the **Advantage Actor-Critic (A2C)** algorithm to train an agent that learns to cover a set of predefined target nodes (Power Nodes) by placing sensors in the fewest steps possible.

## Table of Contents

- [Introduction](#introduction)
- [Core Method](#core-method)
- [Project Structure](#project-structure)
- [Environment & Installation](#environment--installation)
- [How to Run](#how-to-run)
- [Results](#results)

## Introduction

This project models the sensor placement challenge as a reinforcement learning task:

* **Environment**: A 2D space defining all possible deployment locations and critical targets (Power Nodes).
* **State**: The current coverage status of the target nodes (a binary vector where 1 means covered, and 0 means uncovered).
* **Action**: Placing a new sensor at an unoccupied location.
* **Reward**:
    * A large positive reward for covering a new target node.
    * A small negative reward (placement cost) for each sensor placed.
    * A significant bonus reward upon covering all target nodes, scaled by the number of steps taken (fewer steps yield a higher reward).
* **Objective**: To train an A2C agent to learn a policy that minimizes the number of sensors (i.e., steps) required to achieve full coverage of all target nodes.

## Core Method

The project is built upon the **Advantage Actor-Critic (A2C)** algorithm.

* **Actor (Policy Network)**: Learns a mapping from the current state to the best action. It outputs a probability distribution over all available locations for placing a sensor. To prevent placing sensors in the same spot, the model uses **Action Masking**, setting the logits of already occupied positions to negative infinity.
* **Critic (Value Network)**: Learns to estimate the value of the current state (the V-value), which represents the expected future return. This helps stabilize the Actor's policy updates.

To handle the coordinate space, the project first divides the entire area into four quadrants and trains a separate model for each. Additionally, the `action_space_reduce` function significantly improves training efficiency by restricting the action space to locations within a certain radius of any target node.

## Project Structure

```A2C-Sensor-Placement/
│
├── output/                            # Directory for storing training results (models, logs, images)
├── benchmark/                         # Directory for benchmark files. The coordinates in these files represent the resistance values in each direction.
│   ├── benchmark1_total_nodes.spice.prn   # Raw coordinate data file for all nodes in benchmark1
│   ├── benchmark1_power_nodes.txt         # Coordinates of the target nodes to be covered in benchmark1
│   ├── benchmarktsv_total_nodes.spice.prn # Raw coordinate data file for all nodes in benchmarktsv
│   └── benchmarktsv_power_nodes.txt       # Coordinates of the target nodes to be covered in benchmarktsv
├── a2c_agent.py                       # A2C agent definition, neural network models (Actor/Critic), and main logic
├── sensor_placement_env.py            # Custom RL environment for handling state, actions, and rewards
├── main.py                            # Main entry point for parsing arguments and starting training/evaluation
├── env_utils.py                       # Environment utilities for loading data and generating visualizations
├── graph_utils.py                     # (Optional) Graph connectivity analysis tools
└── requirements.txt                   # Project dependencies
```

## Environment & Installation
**Install dependencies**
   The project's primary dependency is PyTorch. Please install the version that matches your hardware (CPU or GPU).
   
   ```bash
   pip install -r requirements.txt
   ```
   
   The content of `requirements.txt`:
   
   ```text
   numpy~=2.1.2
   torch~=2.5.1+cu124
   matplotlib~=3.9.2
   networkx~=3.2.1
   ```

## How to Run

**Start** the training processes are controlled via the `main.py` script.

Run the following command to start training for all four quadrants in benchmark1. The resulting models and plots will be saved in the `./output/` directory.

```bash
python main.py
```
If you want to train for benchmarktsv, use the following command instead:
```bash
python main.py --source_data_file benchmark/benchmarktsv_total_nodes.spice.prn --power_node_file benchmark/benchmarktsv_power_nodes.txt
```
**Some Common Arguments**:

* `--lr`: Set the learning rate (default: `1e-3`).
* `--discount`: The discount factor for future rewards (default: `0.85`).
* `--radius`: The sensor coverage radius and action space reduction radius (default: `2434`).
* `--total_training_steps`: Total number of training steps (default: `200,000`).
* `--no_cuda`: Force the use of CPU even if a GPU is available.

## Results

During training, the `output` directory will be populated with the following files:

* `sensor_x.txt`: The optimal sensor coordinates found for quadrant `x` after training.
* `episode_reward_qx.png`: A plot of the reward per episode over time.
* `value_loss_qx.png`: A plot of the Critic network's loss curve.
* `train_best_qx.png`: A rendered image of the environment state that achieved the highest reward during training.
* `value_net_qx.pth`: The trained Critic network.
* `policy_net_qx.pth`: The trained Actor network.
