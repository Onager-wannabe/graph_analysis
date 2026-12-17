from math import inf
from graph_analysis._validation import _validate_edge_weights


def floyd_warshall(graph):
    """
    Calculate shortest paths between all pairs of nodes using
    the Floyd-Warshall algorithm.

    Supports directed and undirected graphs and negative edge weights,
    provided the graph contains no negative-weight cycles.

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
    Reconstruct a shortest path using a next-hop matrix.

    Parameters
    ----------
    next_hop : dict of dict
        Next-hop matrix returned by floyd_warshall() or
        floyd_warshall_numpy().
    start : node
        Starting node.
    target : node
        Destination node.

    Returns
    -------
    list
        Nodes forming the path from start to target, including both
        endpoints. Returns an empty list if either node is unknown
        or the target is unreachable.

    Raises
    ------
    RuntimeError
        If the next-hop matrix contains an invalid path resulting
        in an excessive number of steps.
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
