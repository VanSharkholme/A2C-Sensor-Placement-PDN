import math
import heapq
from collections import defaultdict, deque

import matplotlib.pyplot as plt
import networkx as nx


def construct_graph(points, D, dis_max):
    """
    Constructs a graph where the degree of each node is within the range [ceil(D/2), D].

    The algorithm first connects each point to its nearest neighbors, then satisfies the degree
    constraints through two adjustment phases:
    1.  Adjust Upper Bound: Removes the longest edges to reduce the degree of nodes exceeding D.
    2.  Adjust Lower Bound: Adds the shortest available edges to increase the degree of nodes below ceil(D/2).

    Args:
        points (list or np.ndarray): A list of node coordinates (x, y).
        D (int): The maximum degree constraint.
        dis_max (float): The maximum distance between nodes for an edge to be formed.

    Returns:
        list: A list of edges, e.g., [(u1, v1), (u2, v2), ...], if the graph is successfully constructed.
        None: Returns None if the degree constraints cannot be met.
    """
    n = len(points)
    dis_max_sq = dis_max ** 2  # Use the square of the distance to avoid square root operations for efficiency

    # --- Step 1: Preprocessing, find candidate neighbors for each point ---
    # Candidate neighbors are all other points within dis_max, sorted by increasing distance.
    candidates = [[] for _ in range(n)]
    pos_in_candidates = [{} for _ in range(n)]  # Store the position of a neighbor in the candidate list for later sorting

    for i in range(n):
        x1, y1 = points[i]
        candidate_dist = []
        for j in range(n):
            if i == j:
                continue
            x2, y2 = points[j]
            dist_sq = (x2 - x1) ** 2 + (y2 - y1) ** 2
            if dist_sq <= dis_max_sq:
                candidate_dist.append((dist_sq, j))

        candidate_dist.sort()  # Sort by squared distance in ascending order
        candidates[i] = [j for (dist_sq, j) in candidate_dist]
        for idx, j in enumerate(candidates[i]):
            pos_in_candidates[i][j] = idx

    # Check if each point has enough candidate neighbors to meet the minimum degree requirement
    min_required = math.ceil(D / 2)
    for i in range(n):
        if len(candidates[i]) < min_required:
            return None  # Cannot construct the graph if there are not enough candidates

    # --- Step 2: Initialize the graph, prioritizing connections to the nearest neighbors ---
    graph = defaultdict(set)
    for i in range(n):
        # Connect to the first min(D, len(candidates[i])) nearest neighbors
        num_to_connect = min(D, len(candidates[i]))
        for j in candidates[i][:num_to_connect]:
            graph[i].add(j)
            graph[j].add(i)

    # --- Step 3: Adjust degrees to not exceed D ---
    def adjust_upper_bound():
        """Ensure all node degrees are no more than D by removing the longest edges."""
        queue = deque([i for i in range(n) if len(graph[i]) > D])

        while queue:
            u = queue.popleft()
            while len(graph[u]) > D:
                # Find the farthest neighbor connected to u (latest in the candidate list)
                worst_neighbor = max(graph[u], key=lambda v: pos_in_candidates[u].get(v, float('inf')))

                # Check if the neighbor's degree still meets the lower bound after removing this edge
                if len(graph[worst_neighbor]) > min_required:
                    graph[u].remove(worst_neighbor)
                    graph[worst_neighbor].remove(u)
                else:
                    # If it cannot be removed, the adjustment is not possible
                    return False
        return True

    if not adjust_upper_bound():
        return None

    # --- Step 4: Adjust degrees to be no less than ceil(D/2) ---
    def adjust_lower_bound():
        """Ensure all node degrees are no less than ceil(D/2) by adding the shortest available edges."""
        # Use a min-heap to prioritize processing nodes with the lowest degree
        heap = [(len(graph[i]), i) for i in range(n) if len(graph[i]) < min_required]
        heapq.heapify(heap)

        while heap:
            deg_u, u = heapq.heappop(heap)

            # Re-check the current degree, as it might have been modified while processing other nodes
            if len(graph[u]) >= min_required:
                continue

            # Try to add the shortest, not-yet-connected edge from u's candidate neighbors
            for v in candidates[u]:
                if len(graph[u]) >= min_required:
                    break
                # If v is not connected and its degree is less than D, connect them
                if v not in graph[u] and len(graph[v]) < D:
                    graph[u].add(v)
                    graph[v].add(u)
                    # If the change in v's degree affects its lower bound, add it to the heap
                    if len(graph[v]) < min_required:
                        heapq.heappush(heap, (len(graph[v]), v))

            # If the degree is still insufficient after adding all available edges, the adjustment fails
            if len(graph[u]) < min_required:
                return False
        return True

    if not adjust_lower_bound():
        return None

    # --- Step 5: Convert the graph representation to an edge list ---
    edges = set()
    for u, neighbors in graph.items():
        for v in neighbors:
            if u < v:  # Avoid duplicate edges
                edges.add((u, v))

    return list(edges)


def visualize_graph(edges, points):
    """
    Visualizes the given graph using networkx and matplotlib.

    Args:
        edges (list): The list of edges in the graph.
        points (list or np.ndarray): The list of coordinates for the nodes.
    """
    G = nx.Graph()
    G.add_edges_from(edges)

    pos = {i: tuple(points[i]) for i in range(len(points))}

    plt.figure(figsize=(12, 12))
    nx.draw(
        G, pos, with_labels=True, node_size=500, node_color='skyblue',
        font_size=8, font_weight='bold', edge_color='gray'
    )
    plt.title("Constructed Graph Visualization")
    plt.show()


def count_degrees(edges, D):
    """
    Counts the degree distribution of nodes in the graph.

    Args:
        edges (list): The list of edges in the graph.
        D (int): The degree value to compare against.

    Returns:
        dict: A dictionary containing the counts of nodes with degrees equal to D and less than D.
    """
    if not edges:
        return {'equal_to_D': 0, 'less_than_D': 0}

    graph = defaultdict(int)
    for u, v in edges:
        graph[u] += 1
        graph[v] += 1

    degree_counts = {'equal_to_D': 0, 'less_than_D': 0}
    for degree in graph.values():
        if degree == D:
            degree_counts['equal_to_D'] += 1
        elif degree < D:
            degree_counts['less_than_D'] += 1

    return degree_counts