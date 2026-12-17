
import math
import numpy as np
from graph_analysis._validation import _validate_edge_weights


def floyd_warshall_numpy(graph):
    """
    Calculate all-pairs shortest paths using a NumPy implementation
    of the Floyd-Warshall algorithm.

    Supports directed and undirected graphs and negative edge weights,
    provided the graph contains no negative-weight cycles.

    The returned data structures have the same format as those
    returned by floyd_warshall().

    Parameters
    ----------
    graph : GraphToolkit
        Graph to analyse.

    Returns
    -------
    tuple
        A pair containing:
        - distances : dict of dict
            Shortest distances between every pair of nodes.
            Unreachable pairs have distance math.inf.
        - next_hop : dict of dict
            Next node on the shortest path from each source to each target.
            Unreachable pairs have value None.

    Raises
    ------
    ValueError
        If an edge weight is invalid or the graph contains a
        negative-weight cycle.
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
