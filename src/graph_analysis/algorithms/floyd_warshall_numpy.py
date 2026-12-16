
import math
import numpy as np
from graph_analysis._validation import _validate_edge_weights

def floyd_warshall_numpy(graph):
    """
    Floyd-Warshall using NumPy arrays.

    Returns:
        distances: Nested dictionary with shortest distances.
        next_hop: Nested dictionary used for path reconstruction.
    """

    nodes = graph.nodes()

    _validate_edge_weights(
        graph,
        allow_negative=True,
    )

    n = len(nodes)

    # Map arbitrary node labels to integer array indices.
    index = {
        node: i
        for i, node in enumerate(nodes)
    }

    # Initialise distance and next-hop matrices.
    distances = np.full(
        (n, n),
        np.inf,
        dtype=np.float64,
    )

    next_hop = np.full(
        (n, n),
        -1,
        dtype=np.int64,
    )

    np.fill_diagonal(distances, 0.0)

    # Initialise direct edges.
    for source in nodes:
        i = index[source]

        for target in graph.neighbors(source):
            j = index[target]
            weight = graph.edge_weight(source, target)

            if weight < distances[i, j]:
                distances[i, j] = weight
                next_hop[i, j] = j

    # Main Floyd-Warshall algorithm.
    for k in range(n):

        # All paths that use k as an intermediate node.
        candidates = (
            distances[:, k, np.newaxis]
            + distances[k, np.newaxis, :]
        )

        improved = candidates < distances

        # Update first-hop information before changing distances.
        first_hops = np.broadcast_to(
            next_hop[:, k, np.newaxis],
            (n, n),
        )

        next_hop[improved] = first_hops[improved]
        distances[improved] = candidates[improved]

    # Detect negative-weight cycles.
    if np.any(np.diag(distances) < 0):
        raise ValueError(
            "Graph contains a negative-weight cycle"
        )

    # Convert arrays to the same API as the original implementation.
    distance_dict = {
        source: {
            target: float(distances[index[source], index[target]])
            for target in nodes
        }
        for source in nodes
    }

    next_hop_dict = {
        source: {
            target: (
                nodes[next_hop[index[source], index[target]]]
                if next_hop[index[source], index[target]] >= 0
                else None
            )
            for target in nodes
        }
        for source in nodes
    }

    return distance_dict, next_hop_dict
