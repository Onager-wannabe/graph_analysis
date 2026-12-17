from math import inf

from graph_analysis._validation import _validate_edge_weights


def bellman_ford(graph, start):

    """
    Calculate shortest paths from a starting node using Bellman-Ford.

    Supports negative edge weights and detects negative-weight cycles
    reachable from the starting node. Unreachable nodes retain infinite
    distances and have no predecessor.

    Parameters
    ----------
    graph : GraphToolkit
        Graph to analyse.
    start : node
        Starting node. Must exist in the graph.

    Returns
    -------
    tuple
        A pair containing:
        - distances : dict
            Mapping of each node to its shortest distance from start.
            Unreachable nodes have distance math.inf.
        - predecessors : dict
            Mapping of nodes to their predecessors on shortest paths.
            The starting node and unreachable nodes have predecessor None.

    Raises
    ------
    ValueError
        If the starting node does not exist, an edge weight is invalid,
        or a negative-weight cycle is reachable from the starting node.
    """

    if not graph.has_node(start):
        raise ValueError(f"Unknown start node: {start}")

    _validate_edge_weights(
        graph,
        allow_negative=True,
    )

    nodes = graph.nodes()

    distances = {
        node: inf for node in nodes
    }

    predecessors = {
        node: None for node in nodes
    }

    distances[start] = 0

    # Relax all edges at most |V| - 1 times.
    for _ in range(len(nodes) - 1):
        updated = False

        for source in nodes:
            if distances[source] == inf:
                continue

            for target in graph.neighbors(source):
                weight = graph.edge_weight(source, target)

                new_distance = distances[source] + weight

                if new_distance < distances[target]:
                    distances[target] = new_distance
                    predecessors[target] = source
                    updated = True

        # No changes means we have reached the optimum.
        if not updated:
            break

    # Check for reachable negative-weight cycles.
    for source in nodes:
        if distances[source] == inf:
            continue

        for target in graph.neighbors(source):
            weight = graph.edge_weight(source, target)

            if distances[source] + weight < distances[target]:
                raise ValueError(
                    "Graph contains a reachable negative-weight cycle"
                )

    return distances, predecessors
