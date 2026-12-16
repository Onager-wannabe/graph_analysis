from math import inf
from graph_analysis._validation import _validate_edge_weights

def floyd_warshall(graph):
    """
    Calculate shortest paths between all pairs of nodes.

    Supports directed and undirected graphs, including negative
    edge weights, provided there are no negative-weight cycles.

    Returns:
        distances: Dictionary of dictionaries containing distances.
        next_hop: Dictionary used to reconstruct shortest paths.

    Raises:
        ValueError: If the graph contains a negative-weight cycle.
    """

    nodes = graph.nodes()

    _validate_edge_weights(
        graph,
        allow_negative=True,
    )

    # Initialise distance and next-hop matrices.
    distances = {
        source: {
            target: inf for target in nodes
        }
        for source in nodes
    }

    next_hop = {
        source: {
            target: None for target in nodes
        }
        for source in nodes
    }

    for node in nodes:
        distances[node][node] = 0
        next_hop[node][node] = node

    # Initialise direct edges.
    for source in nodes:
        for target in graph.neighbors(source):
            weight = graph.edge_weight(source, target)

            if weight < distances[source][target]:
                distances[source][target] = weight
                next_hop[source][target] = target

    # Main Floyd-Warshall algorithm.
    for intermediate in nodes:
        for source in nodes:
            if distances[source][intermediate] == inf:
                continue

            for target in nodes:
                if distances[intermediate][target] == inf:
                    continue

                new_distance = (
                    distances[source][intermediate]
                    + distances[intermediate][target]
                )

                if new_distance < distances[source][target]:
                    distances[source][target] = new_distance
                    next_hop[source][target] = (
                        next_hop[source][intermediate]
                    )

    # A negative diagonal entry indicates a negative cycle.
    for node in nodes:
        if distances[node][node] < 0:
            raise ValueError(
                "Graph contains a negative-weight cycle"
            )

    return distances, next_hop


def reconstruct_all_pairs_path(next_hop, start, target):
    """
    Reconstruct a shortest path using the next-hop matrix.

    Returns:
        List of nodes forming the path.
        Empty list if either node is unknown or target is unreachable.
    """

    if start not in next_hop or target not in next_hop:
        return []

    if next_hop[start][target] is None:
        return []

    path = [start]
    current = start

    while current != target:
        current = next_hop[current][target]

        if current is None:
            return []

        path.append(current)

        # Defensive check against malformed next-hop matrices.
        if len(path) > len(next_hop) + 1:
            raise RuntimeError("Invalid next-hop matrix")

    return path
