import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# Import local modules
import graph_utils
import env_utils

def calculate_ln_reward(distance, eps=1, max_reward=100.0):
    """
    Calculate reward using function and map it to [0, max_reward].

    Args:
        distance (float): The Euclidean distance between the sensor and the target node.
        max_reward (float): The maximum reward value after mapping.

    Returns:
        float: The calculated reward value, strictly within the range [0, max_reward].
    """

    # Calculate reward using logarithmic scaling: 
    # - Smaller distances yield higher rewards
    # - The eps parameter prevents log(0) and controls curve steepness
    # - The result is inversely scaled and bounded by max_reward
    scaled_reward = 1 / (np.log(distance + eps) + 1 / max_reward) 

    return scaled_reward

def divid_banchmark_into_four(divid_x, divid_y, quadrant_number, data_node):
    """
    Divides node data into one of four quadrants based on a given center point.
    This function works on 3D data by only considering the X and Y axes for quadrant division.
    Args:
        divid_x (float): The dividing line on the X-axis.
        divid_y (float): The dividing line on the Y-axis.
        quadrant_number (int): The target quadrant (1, 2, 3, or 4).
        data_node (np.ndarray): An array of node coordinates, shape (N, 3).
    Returns:
        np.ndarray: An array of node coordinates located within the specified quadrant.
    """
    res_node = []
    for node in data_node:
        x, y = node[0], node[1]
        if quadrant_number == 1 and x > divid_x and y > divid_y:
            res_node.append(node)
        elif quadrant_number == 2 and x < divid_x and y > divid_y:
            res_node.append(node)
        elif quadrant_number == 3 and x < divid_x and y < divid_y:
            res_node.append(node)
        elif quadrant_number == 4 and x > divid_x and y < divid_y:
            res_node.append(node)
            
    return np.array(res_node, dtype=np.float32)


def action_space_reduce(power_position_indices, state_position, sensor_state, state, radius):
    """
    Reduces the state and action space based on the coverage radius of power nodes.
    Args:
        power_position_indices (np.ndarray): Indices of power nodes in state_position.
        state_position (np.ndarray): Coordinates of all nodes, shape (N, 3).
        sensor_state (np.ndarray): Coverage status of the nodes.
        state (np.ndarray): Deployment status of the nodes.
        radius (float): The coverage threshold for the custom distance metric.
    Returns:
        tuple: A tuple containing reduced positions, states, indices, etc.
    """
    state_position_reduced = []
    state_reduced = []
    sensor_state_reduced = []
    index_of_state_reduced = []
    power_position_reduced = []
    
    visited_mask = np.zeros(len(state_position), dtype=int)
    
    for power_idx in power_position_indices:
        power_node_pos = state_position[power_idx]
        for i in range(len(state_position)):
            current_node_pos = state_position[i]
            
            
            # Calculate squared distance on the XY plane
            dist_sq_xy = (current_node_pos[0] - power_node_pos[0]) ** 2 + \
                         (current_node_pos[1] - power_node_pos[1]) ** 2
            
            # Calculate the absolute difference on the Z-axis
            z_diff = abs(current_node_pos[2] - power_node_pos[2])
            
            # The distance metric
            dist_sq = dist_sq_xy + z_diff
            
            # Check if this custom distance is within the radius threshold
            if dist_sq < radius ** 2 and visited_mask[i] == 0:
                visited_mask[i] = 1
                state_position_reduced.append(state_position[i])
                state_reduced.append(state[i])
                sensor_state_reduced.append(sensor_state[i])
                index_of_state_reduced.append(i)

    # Reshape the position array to have 3 columns (x, y, z)
    state_position_reduced = np.array(state_position_reduced, dtype=np.float32).reshape(-1, 3)
    state_reduced = np.array(state_reduced, dtype=np.float32)
    sensor_state_reduced = np.array(sensor_state_reduced, dtype=np.float32)
    index_of_state_reduced = np.array(index_of_state_reduced, dtype=int)

    # Find the new indices of the power nodes in the reduced space
    power_pos_set = set(power_position_indices)
    for new_idx, old_idx in enumerate(index_of_state_reduced):
        if old_idx in power_pos_set:
            power_position_reduced.append(new_idx)
    power_position_reduced = np.array(power_position_reduced, dtype=int)

    return state_position_reduced, state_reduced, sensor_state_reduced, power_position_reduced, index_of_state_reduced


class MemoryNet(nn.Module):
    """A simple two-layer fully connected neural network for the memory module."""

    def __init__(self, input_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 512)
        self.fc2 = nn.Linear(512, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class node_arrangment:
    """
    Node arrangement environment class for reinforcement learning.
    """

    def __init__(self, args):
        print("Environment initialization started...")

        # --- Core parameters ---
        self.quadrant_number = args.quadrant_number
        self.radius = args.radius
        self.max_steps = args.max_episode_steps
        self.memory_switch = args.memory_switch  # Passed from main.py

        # --- Quadrant division ---
        divide_x, divide_y = 10700, 10219
        all_positions = np.array(env_utils.extract_file(args.source_data_file)[0])

        self.state_position = divid_banchmark_into_four(divide_x, divide_y, self.quadrant_number, all_positions)

        power_positions_raw = np.array(env_utils.extract_power_node(args.power_node_file))

        power_positions_in_quadrant = divid_banchmark_into_four(divide_x, divide_y, self.quadrant_number,
                                                                power_positions_raw)

        # --- Global state initialization ---
        self.state_dim = len(self.state_position)
        self.action_space = self.state_dim
        self.state = np.zeros(self.state_dim, dtype=np.float32)  # Deployment status: records sensor placement
        self.sensor_state = np.zeros(self.state_dim, dtype=np.float32)  # Coverage status: records if a node is covered

        # Find indices of power nodes in state_position
        self.power_position = []
        power_pos_set = {tuple(pos) for pos in power_positions_in_quadrant}
        for i, pos in enumerate(self.state_position):
            if tuple(pos) in power_pos_set:
                self.power_position.append(i)
        self.power_position = np.array(self.power_position, dtype=np.int32)

        # --- Reduce state/action space ---
        self.state_position_reduced, self.state_reduced, self.sensor_state_reduced, self.power_position_reduced, self.index_of_state_reduced = action_space_reduce(
            self.power_position, self.state_position, self.sensor_state, self.state, self.radius
        )
        self.action_space_reduced = len(self.state_position_reduced)
        self.state_dim_reduced = len(self.sensor_state_reduced)

        # --- Memory network ---
        if self.memory_switch:
            self.memorynet = MemoryNet(self.action_space_reduced)
            self.memorynet.eval()  # Set the target network to evaluation mode
            for param in self.memorynet.parameters():
                param.requires_grad = False

            self.trainingnet = MemoryNet(self.action_space_reduced)
            self.optimizer = optim.Adam(self.trainingnet.parameters(), lr=1e-4)
            self.loss_fn = nn.MSELoss()

        # --- Runtime variables ---
        self.step_number = 0
        self.step_number_lst = []

        print(f"Environment initialization complete. Reduced state dim: {self.state_dim_reduced}, Action space: {self.action_space_reduced}")

    def reset(self):
        """Resets the environment state to the initial state."""
        self.state.fill(0)
        self.sensor_state.fill(0)
        self.step_number = 0

        # Re-reduce the space
        self.state_position_reduced, self.state_reduced, self.sensor_state_reduced, self.power_position_reduced, self.index_of_state_reduced = action_space_reduce(
            self.power_position, self.state_position, self.sensor_state, self.state, self.radius
        )

        return np.array([self.sensor_state_reduced], dtype=np.float32), {}

    def step(self, action):
        """
        Executes one action in the environment.

        Args:
            action (int): The index of the action to be performed.

        Returns:
            tuple: (new_state, reward, terminated, truncated, info)
        """
        self.step_number += 1
        reward = 0
        memory_reward = 0

        # Place a sensor at the specified position and update the coverage state
        action_pos = self.state_position_reduced[action]
        for i in range(len(self.state_position_reduced)):
            # The node at which we are evaluating the effect
            current_node_pos = self.state_position_reduced[i]
            # Calculate squared distance on the XY plane
            dist_sq_xy = (current_node_pos[0] - action_pos[0]) ** 2 + \
                         (current_node_pos[1] - action_pos[1]) ** 2
            z_diff = abs(current_node_pos[2] - action_pos[2])
            dist_sq = dist_sq_xy + z_diff
            if dist_sq < self.radius ** 2:
                # Give a large reward if a new power node is covered
                if i in self.power_position_reduced and self.sensor_state_reduced[i] == 0:
                    distance = np.sqrt(dist_sq - z_diff)
                    # The max_reward parameter acts as a weight for the proximity reward component.
                    # A value of 50.0 is chosen as 50.0 is 0.05 times the base reward of 1000.
                    proximity_reward = calculate_ln_reward(distance, max_reward=50.0)
                    reward += 1000 + proximity_reward
                self.sensor_state_reduced[i] = 1

        self.state_reduced[action] += 1

        # If no new power node was covered, apply a placement cost
        if reward == 0:
            reward -= 10

        # --- Memory network reward ---
        if self.memory_switch:
            state_tensor = torch.tensor(self.sensor_state_reduced, dtype=torch.float32)
            target_output = self.memorynet(state_tensor)
            output = self.trainingnet(state_tensor)

            loss = self.loss_fn(output, target_output)
            memory_reward = loss.detach().item() * 10000  # Use loss as a form of reward shaping
            reward += memory_reward

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        # --- Check for termination conditions ---
        terminated = all(self.sensor_state_reduced[p_idx] == 1 for p_idx in self.power_position_reduced)
        truncated = self.step_number > self.max_steps

        # --- Final reward calculation ---
        if terminated:
            self.step_number_lst.append(self.step_number)
            # The fewer steps, the higher the reward
            reward += (1 - self.step_number / 25) * 6000

            # Update global state for analysis
            for i, index in enumerate(self.index_of_state_reduced):
                self.state[index] = self.state_reduced[i]

            placed_sensor_indices = np.where(self.state == 1)[0]
            placed_sensor_positions = self.state_position[placed_sensor_indices].reshape(-1, 3)

            # Calculate metrics like connectivity as additional rewards
            # avg_distance = min_mean_distance.average_edge_length(self.radius, self.state_position[self.power_position], placed_sensor_positions)
            # edge = connection_establish.construct_graph(placed_sensor_positions, 4, 15000)
            # poor_nodes = connection_establish.count_degrees(edge, 4)['less_than_D']
            # print(f"Number of poorly connected nodes: {poor_nodes}")
            # reward += (1 - poor_nodes / self.step_number) * 0  # Reward weight is 0 here, can be adjusted

        elif truncated:
            reward = -10  # Penalty for exceeding max steps
        else:
            # NOTE: The reward decay factor has been intentionally removed.
            # Previously, reward = reward * (0.95 ** self.step_number) would scale the reward
            # down over time. This created a dependency on the order in which power nodes
            # were covered, prioritizing earlier discoveries.
            #
            # By removing it, the reward is now order-agnostic. The goal is to reward the agent
            # for what it accomplishes (e.g., covering a new node), not when it accomplishes it.
            #
            # reward = reward * (0.95 ** self.step_number)
            pass # Or simply remove the entire else block
        
        info = {'memory_reward': memory_reward}

        return np.array([self.sensor_state_reduced], dtype=np.float32), reward, terminated, truncated, info

    def render(self, plot_name):
        """Renders the current environment state and saves it as an image."""
        # Map the state from the reduced space back to the global space
        for i, index in enumerate(self.index_of_state_reduced):
            self.state[index] = self.state_reduced[i]
            self.sensor_state[index] = self.sensor_state_reduced[i]

        placed_sensor_indices = np.where(self.state == 1)[0]
        placed_sensor_positions = self.state_position[placed_sensor_indices].reshape(-1, 3)

        print(f"Current step: {self.step_number}")
        env_utils.render_plot(
            self.state_position[:, 0], self.state_position[:, 1],
            placed_sensor_positions[:, 0], placed_sensor_positions[:, 1],
            self.sensor_state, plot_name
        )

        # Also render the reduced view
        placed_sensor_indices_reduced = np.where(self.state_reduced == 1)[0]
        placed_sensor_positions_reduced = self.state_position_reduced[placed_sensor_indices_reduced].reshape(-1, 3)

        env_utils.render_plot(
            self.state_position_reduced[:, 0], self.state_position_reduced[:, 1],
            placed_sensor_positions_reduced[:, 0], placed_sensor_positions_reduced[:, 1],
            self.sensor_state_reduced, f"{plot_name}_reduced"
        )

    def close(self):
        """Cleans up environment resources."""
        pass

    def seed(self, seed=None):
        """Sets the random seed (if the environment requires it)."""
        pass