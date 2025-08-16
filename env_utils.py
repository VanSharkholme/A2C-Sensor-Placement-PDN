import re
import numpy as np
import matplotlib.pyplot as plt


def extract_file(filename):
    """
    Extracts coordinate headers and numerical values from a specific .prn file format.
    Args:
        filename (str): The path to the file to be read.
    Returns:
        tuple:
            - header (list): A list of coordinate tuples parsed from the first line, e.g., [(x1, y1, z1), ...].
            - values_normal (list): A list of numerical values parsed from the second line.
    """
    # Try opening the file with different encodings
    try:
        with open(filename, "r", encoding="utf-8") as file:
            lines = file.readlines()
    except UnicodeDecodeError:
        with open(filename, "r", encoding="latin1") as file:
            lines = file.readlines()
            
    lines = [line.strip() for line in lines]
    header, values_normal = [], []
    if len(lines) > 1:
        header_str = lines[0].split()[1:]
        values_normal = lines[1].split()[1:]
        
        # Parse strings like 'V(N1_xxx_yyy_zzz)' to extract 3D coordinates
        coord_pattern = re.compile(r'V\(N1_([\d.]+)_([\d.]+)_([\d.]+)\)')
        header = [tuple(map(float, match.groups())) for match in (coord_pattern.match(h) for h in header_str) if match]
        
    return header, values_normal


def extract_power_node(file_name):
    """
    Extracts the coordinates of power nodes from a text file.
    Args:
        file_name (str): The path to the file containing power node information.
    Returns:
        np.ndarray: A NumPy array of power node coordinates, shape (N, 3).
    """
    sensor_nodes = []
    # Updated regex to capture three numbers for x, y, and z
    node_pattern = re.compile(r'n1_([\d.]+)_([\d.]+)_([\d.]+)')
    with open(file_name, 'r', encoding='utf-8') as f:
        for line in f:
            matches = node_pattern.findall(line.strip())
            # Extend the list with (x, y, z) tuples
            sensor_nodes.extend([(float(x), float(y), float(z)) for x, y, z in matches])
            
    return np.array(sensor_nodes)


def render_plot(node_pos_x, node_pos_y, sensor_pos_x, sensor_pos_y, value, plot_name):
    """
    Renders and saves a plot containing nodes, sensors, and a heatmap value.

    Args:
        node_pos_x (array-like): X coordinates of all nodes.
        node_pos_y (array-like): Y coordinates of all nodes.
        sensor_pos_x (array-like): X coordinates of placed sensors.
        sensor_pos_y (array-like): Y coordinates of placed sensors.
        value (array-like): A value for each node, used for color mapping.
        plot_name (str): The filename for the saved image (without extension).
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot a heatmap of the background nodes
    scatter = ax.scatter(node_pos_x, node_pos_y, c=value, s=5, cmap='coolwarm', alpha=0.8)

    # Plot sensor positions on top
    ax.scatter(sensor_pos_x, sensor_pos_y, s=30, color='purple', marker='X', label='Sensors')

    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    ax.set_title(f'Node Map: {plot_name}')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)

    # Add a colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Value')

    # Save the image to the output directory
    output_path = f'./output/{plot_name}.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)  # Close the figure to free up memory


def reward_distribute(power_position, state_position):
    """
    Calculates a reward distribution for each state point based on its distance to the nearest power node.
    The closer the distance, the higher the reward value.

    Args:
        power_position (np.ndarray): An array of indices for the power nodes.
        state_position (np.ndarray): An array of coordinates for all state points.

    Returns:
        np.ndarray: An array of reward values for each state point.
    """
    distribute = np.zeros(len(state_position))
    power_coords = state_position[power_position]

    for i, node in enumerate(state_position):
        # Calculate the squared distance from the current node to all power nodes
        distances_sq = np.sum((power_coords - node) ** 2, axis=1)
        # Find the minimum distance
        min_dist = np.sqrt(np.min(distances_sq))
        # Calculate the reward value based on the distance
        distribute[i] = np.log10(1000 / (10 * min_dist + 1))

    return distribute


# --- Main entry point for testing module functionality ---
if __name__ == "__main__":
    print("--- Executing env_utils.py module test ---")

    # Define test filenames
    data_file = "beat_heart_compr.spice.prn"
    sensor_file = 'power_nodes.txt'

    # 1. Test file extraction functionality
    print(f"Extracting data from '{data_file}'...")
    header_coords, values = extract_file(data_file)
    header_coords = np.array(header_coords)
    print(f"Successfully extracted {len(header_coords)} node coordinates and {len(values)} values.")

    print(f"Extracting power nodes from '{sensor_file}'...")
    power_nodes = extract_power_node(sensor_file)
    print(f"Successfully extracted {len(power_nodes)} power nodes.")

    # 2. Test plotting functionality
    if len(header_coords) > 0 and len(values) > 0:
        print("Generating test plot 'test_plot.png'...")
        # Assume sensor positions are the power node positions
        render_plot(
            node_pos_x=header_coords[:, 0],
            node_pos_y=header_coords[:, 1],
            sensor_pos_x=power_nodes[:, 0],
            sensor_pos_y=power_nodes[:, 1],
            value=np.array(values, dtype=float),
            plot_name="test_plot"
        )
        print("Test plot has been saved to the './output/' directory.")
    else:
        print("Insufficient data, skipping plotting test.")

    print("--- Module test complete ---")