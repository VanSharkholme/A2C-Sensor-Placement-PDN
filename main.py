import argparse
import os
import numpy as np
import torch

# Import local modules
import sensor_placement_env
from a2c_agent import A2C, train


def main(args):
    """
    Main execution function to configure the environment, agent, and start the training or evaluation process.
    """
    os.makedirs(args.output_dir, exist_ok=True)

    # Set random seeds for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not args.no_cuda and torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        args.device = torch.device("cuda")
        print("CUDA is enabled.")
    else:
        args.device = torch.device("cpu")
        print("CUDA is disabled, using CPU.")

    if args.do_train:
        print("Starting the training process...")
        # Loop to train for each quadrant
        for i in range(1, 5):
            print(f"--- Training for quadrant {i} ---")

            args.quadrant_number = i

            # 1. Create the environment
            env = sensor_placement_env.node_arrangment(args)

            # 2. Update model dimensions based on environment properties
            args.dim_state = env.state_dim_reduced
            args.num_action = env.action_space_reduced

            # 3. Initialize the A2C agent
            agent = A2C(args)

            # 4. Start training
            train(args, env, agent)

            # Clear CUDA cache
            if args.device.type == 'cuda':
                torch.cuda.empty_cache()

        print("--- All training tasks completed! ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A2C Training Script for Node Arrangement")

    # --- Environment Configuration ---
    parser.add_argument("--env_name", default="CustomNodeEnv", type=str, help="Name of the environment.")
    parser.add_argument("--source_data_file", default="benchmark/benchmark1_total_nodes.spice.prn", type=str, help="File containing node position data.")
    parser.add_argument("--power_node_file", default="benchmark/benchmark1_power_nodes.txt", type=str, help="File containing power node positions.")
    parser.add_argument("--radius", default=2434, type=int, help="Radius used for sensor coverage and action space reduction.")
    parser.add_argument("--quadrant_number", default=1, type=int, help="The current quadrant of interest (1-4). This is dynamically set by the training loop.")

    # --- Training Process Control ---
    parser.add_argument("--total_training_steps", default=200_000, type=int, help="Total number of steps the agent interacts with the environment during training.")
    parser.add_argument("--max_episode_steps", default=1000, type=int, help="Maximum number of steps allowed in a single episode.")

    # --- A2C Algorithm Parameters ---
    parser.add_argument("--discount", default=0.85, type=float, help="Discount factor for future rewards.")
    parser.add_argument("--lr", default=1e-3, type=float, help="Learning rate for the optimizer.")
    parser.add_argument("--batch_size", default=32, type=int, help="Batch size for training.")
    parser.add_argument("--dim_state", default=1, type=int, help="State dimension (will be set automatically by the environment).")
    parser.add_argument("--num_action", default=2, type=int, help="Number of actions (will be set automatically by the environment).")
    parser.add_argument("--memory_switch", action="store_true", help="Enable the memory network mechanism.")

    # --- System and Execution Control ---
    parser.add_argument("--output_dir", default="output", type=str, help="Directory to save models and logs.")
    parser.add_argument("--seed", default=42, type=int, help="Random seed for reproducibility.")
    parser.add_argument("--no_cuda", action="store_true", help="Disable CUDA even if it is available.")
    parser.add_argument("--do_train", action="store_true", default=True, help="Flag to run the training process.")

    args = parser.parse_args()
    main(args)