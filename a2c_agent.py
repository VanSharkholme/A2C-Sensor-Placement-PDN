import os
from collections import defaultdict

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

# ================================================================= #
#                      Neural Network Model Definitions             #
# ================================================================= #

class ValueNet(nn.Module):
    """
    Value Network (Critic), used to estimate the value of a state (V-value).
    Uses fully connected layers.
    """

    def __init__(self, dim_state):
        super().__init__()
        self.fc1 = nn.Linear(dim_state, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 1)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class PolicyNet(nn.Module):
    """
    Policy Network (Actor), used to generate a probability distribution over actions for a given state.
    Uses fully connected layers.
    """

    def __init__(self, dim_state, num_action):
        super().__init__()
        self.fc1 = nn.Linear(dim_state, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_action)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        # Key step: Action Masking
        # Set the logits for positions in the state that are already 1 (sensor placed) to negative infinity.
        # This makes their probabilities approach 0 after softmax, preventing repeated selections.
        x = x.masked_fill(state == 1, -float('inf'))

        prob = F.softmax(x, dim=-1)
        return prob


# ================================================================= #
#                      A2C Agent and Helper Classes                 #
# ================================================================= #

class A2C:
    """
    Advantage Actor-Critic (A2C) agent.
    Contains the policy network (Actor) and value network (Critic), along with related computation logic.
    """

    def __init__(self, args):
        self.args = args
        self.device = args.device
        self.V = ValueNet(args.dim_state).to(self.device)
        self.V_target = ValueNet(args.dim_state).to(self.device)
        self.pi = PolicyNet(args.dim_state, args.num_action).to(self.device)
        # Initialize the target network with the same weights as the main network
        self.V_target.load_state_dict(self.V.state_dict())

    def get_action(self, state):
        """Select an action based on the current state."""
        probs = self.pi(state)
        m = Categorical(probs)  # Create a categorical distribution
        action = m.sample()      # Sample an action from the distribution
        logp_action = m.log_prob(action)  # Calculate the log probability of that action
        return action.cpu(), logp_action

    def compute_value_loss(self, bs, br, bd, bns):
        """Calculate the loss for the value network (MSE Loss)."""
        with torch.no_grad():
            # Target value = immediate reward + discount factor * value of the next state
            # If it's a terminal state (bd=True), the value of the next state is 0
            target_value = br + self.args.discount * torch.logical_not(bd) * self.V_target(bns).squeeze()

        current_value = self.V(bs).squeeze()
        value_loss = F.mse_loss(current_value, target_value)
        return value_loss

    def compute_policy_loss(self, bs, blogp_a, br, bd, bns):
        """Calculate the loss for the policy network."""
        with torch.no_grad():
            # Calculate the TD-Target
            target_value = br + self.args.discount * torch.logical_not(bd) * self.V_target(bns).squeeze()
            # Calculate the advantage function A(s,a) = Q(s,a) - V(s)
            advantage = target_value - self.V(bs).squeeze()

        # Policy loss = -log_prob(a) * Advantage
        policy_loss = 0
        for i, logp_a in enumerate(blogp_a):
            policy_loss += -logp_a * advantage[i]

        policy_loss = policy_loss.mean()
        return policy_loss

    def soft_update(self, tau=0.01):
        """Soft update the weights of the target network."""
        for target_param, source_param in zip(self.V_target.parameters(), self.V.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - tau) + source_param.data * tau)


class Rollout:
    """
    Experience replay buffer, used to store interaction data for one episode.
    """

    def __init__(self):
        self.state_lst = []
        self.action_lst = []
        self.logp_action_lst = []
        self.reward_lst = []
        self.done_lst = []
        self.next_state_lst = []

    def put(self, state, action, logp_action, reward, done, next_state):
        """Add an experience to the buffer."""
        self.state_lst.append(state)
        self.action_lst.append(action)
        self.logp_action_lst.append(logp_action)
        self.reward_lst.append(reward)
        self.done_lst.append(done)
        self.next_state_lst.append(next_state)

    def to_tensor(self, device):
        """Convert the stored list data to PyTorch tensors and move them to the specified device."""
        bs = torch.tensor(self.state_lst, dtype=torch.float32).to(device)
        ba = torch.tensor(self.action_lst, dtype=torch.float32).to(device)
        br = torch.tensor(self.reward_lst, dtype=torch.float32).to(device)
        bd = torch.tensor(self.done_lst, dtype=torch.bool).to(device)
        bns = torch.tensor(self.next_state_lst, dtype=torch.float32).to(device)
        # logp_action_lst is already a list of tensors, use it directly
        blogp_a = self.logp_action_lst

        return bs, ba, blogp_a, br, bd, bns


class INFO:
    """
    A helper class for recording and tracking training information.
    """

    def __init__(self, reward_discount=1.0):
        self.log = defaultdict(list)
        self.episode_length = 0
        self.episode_reward = 0
        self.episode_real_reward = 0
        self.max_episode_reward = -float("inf")
        self.reward_discount = reward_discount

    def put(self, done, reward, real_reward):
        """Update episode data."""
        self.episode_length += 1
        # A custom discount calculation is used here to accumulate rewards
        self.episode_reward += reward * (self.reward_discount ** self.episode_length)
        self.episode_real_reward += real_reward * (self.reward_discount ** self.episode_length)

        if done:
            self.log["episode_length"].append(self.episode_length)
            self.log["episode_reward"].append(self.episode_reward)
            self.log["episode_real_reward"].append(self.episode_real_reward)

            if self.episode_real_reward > self.max_episode_reward:
                self.max_episode_reward = self.episode_real_reward

            # Reset episode counters
            self.episode_length = 0
            self.episode_reward = 0
            self.episode_real_reward = 0


# ================================================================= #
#                      Training and Evaluation Functions            #
# ================================================================= #

def train(args, env, agent: A2C):
    """
    Executes the training loop for the A2C algorithm.

    Args:
        args: Configuration object containing all hyperparameters.
        env: Reinforcement learning environment implementing step and reset methods.
        agent: An A2C agent instance.
    """
    q_num = env.quadrant_number
    print(f"Starting training for quadrant {q_num}...")

    # --- Initialization ---
    info = INFO()
    rollout = Rollout()
    saved_max_reward = -float("inf")

    # Define optimizers
    lr = args.lr
    V_optimizer = torch.optim.Adam(agent.V.parameters(), lr=lr * 0.5)
    pi_optimizer = torch.optim.Adam(agent.pi.parameters(), lr=lr * 0.05)

    # Optional learning rate scheduler
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(pi_optimizer, mode='max', factor=0.1, patience=1500, verbose=True)

    state, _ = env.reset()
    episode_count = 0

    # --- Main Training Loop ---
    for step in range(args.total_training_steps):
        state_tensor = torch.tensor(state, dtype=torch.float32).to(args.device)
        action, logp_action = agent.get_action(state_tensor)

        next_state, reward, terminated, truncated, info_dict = env.step(action.item())
        done = terminated or truncated

        memory_reward = info_dict.get('memory_reward', 0)
        real_reward = reward - memory_reward
        info.put(done, reward, real_reward)
        
        rollout.put(state, action, logp_action, reward, done, next_state)

        state = next_state

        # --- Update at the end of an episode ---
        if done:
            episode_count += 1

            # 1. Prepare data
            bs, _, blogp_a, br, bd, bns = rollout.to_tensor(args.device)

            # 2. Update Value Network (Critic)
            value_loss = agent.compute_value_loss(bs, br, bd, bns)
            V_optimizer.zero_grad()
            value_loss.backward()
            V_optimizer.step()

            # 3. Update Policy Network (Actor)
            policy_loss = agent.compute_policy_loss(bs, blogp_a, br, bd, bns)
            pi_optimizer.zero_grad()
            policy_loss.backward()
            pi_optimizer.step()

            # scheduler.step(info.log["episode_reward"][-1]) # Update learning rate

            # 4. Soft update the target network
            agent.soft_update()

            # 5. Log losses
            info.log["value_loss"].append(value_loss.item())
            info.log["policy_loss"].append(policy_loss.item())

            # --- Logging and Saving ---
            if episode_count % 1000 == 0:
                print(f"Episode {episode_count}, Step {step}: "
                      f"Reward = {info.log['episode_reward'][-1]:.2f}, "
                      f"Length = {info.log['episode_length'][-1]}, "
                      f"V Loss = {value_loss.item():.4f}")
                env.render(f"ep_{episode_count}")

            # If the highest reward is achieved, save the best result
            current_real_reward = info.log["episode_real_reward"][-1]
            if current_real_reward > saved_max_reward:
                saved_max_reward = current_real_reward
                print(f"New highest reward for quadrant {q_num}: {info.max_episode_reward:.2f}. Saving results and models...")
                env.render(f"train_best_q{q_num}")
                policy_model_path = os.path.join(args.output_dir, f'policy_net_q{q_num}.pth')
                value_model_path = os.path.join(args.output_dir, f'value_net_q{q_num}.pth')
                torch.save(agent.pi.state_dict(), policy_model_path)
                torch.save(agent.V.state_dict(), value_model_path)
                # Save sensor positions to a file
                result_list = [
                    matrix for matrix, binary in zip(env.state_position_reduced, env.state_reduced)
                    if binary == 1
                ]
                output_file = os.path.join(args.output_dir, f'sensor_{q_num}.txt')
                with open(output_file, 'w') as f:
                    for sublist in result_list:
                        line = ','.join(map(str, sublist)) + '\n'
                        f.write(line)

            # 6. Reset environment and buffer
            state, _ = env.reset()
            rollout = Rollout()

        # --- Periodically save plots ---
        if step > 0 and step % 5500 == 0:
            print("Saving training curve plots...")
            
            # --- Value Loss Plot ---
            plt.figure()
            plt.plot(info.log["value_loss"], label="Value Loss")
            plt.title(f"Value Loss Curve (Quadrant {q_num})")
            plt.xlabel("Episode")
            plt.ylabel("Loss")
            plt.legend()
            plt.savefig(os.path.join(args.output_dir, f"value_loss_q{q_num}.png"), bbox_inches="tight")
            plt.close()
            value_loss_file = os.path.join(args.output_dir, f"value_loss_q{q_num}.txt")
            with open(value_loss_file, 'w') as f:
                for item in info.log["value_loss"]:
                    f.write(f"{item}\n")

            # --- Episode Reward Plot ---
            plt.figure()
            plt.plot(info.log["episode_real_reward"], label="Episode Reward")
            plt.title(f"Episode Reward Curve (Quadrant {q_num})")
            plt.xlabel("Episode")
            plt.ylabel("Reward")
            plt.legend()
            plt.savefig(os.path.join(args.output_dir, f"episode_reward_q{q_num}.png"), bbox_inches="tight")
            plt.close()
            episode_reward_file = os.path.join(args.output_dir, f"episode_real_reward_q{q_num}.txt")
            with open(episode_reward_file, 'w') as f:
                for item in info.log["episode_real_reward"]:
                    f.write(f"{item}\n")

            # --- Step List Plot ---
            plt.figure()
            plt.plot(env.step_number_lst, label="Steps per episode")
            plt.title(f"Steps to complete an episode (Quadrant {q_num})")
            plt.xlabel("Completed Episode")
            plt.ylabel("Steps")
            plt.legend()
            plt.savefig(os.path.join(args.output_dir, f"step_number_list_q{q_num}.png"), bbox_inches="tight")
            plt.close()
            step_list_file = os.path.join(args.output_dir, f"step_number_list_q{q_num}.txt")
            with open(step_list_file, 'w') as f:
                for item in env.step_number_lst:
                    f.write(f"{item}\n")