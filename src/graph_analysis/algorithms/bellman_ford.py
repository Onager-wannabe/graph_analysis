from math import inf

from graph_analysis._validation import _validate_edge_weights

def bellman_ford(graph, start):
    """
    Calculate shortest distances from start using Bellman-Ford.

    Supports negative edge weights and detects reachable
    negative-weight cycles.

    Returns:
        distances: Dictionary mapping nodes to shortest distances.
        predecessors: Dictionary mapping nodes to predecessors.

    Raises:
        ValueError: If start does not exist.
        ValueError: If a reachable negative-weight cycle exists.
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
