import heapq
import itertools
import math


def _validate_nonnegative_weights(graph):
    """Raise ValueError if the graph contains a negative edge weight."""

    for _, _, attributes in graph.edges():
        weight = attributes.get("weight", 1.0)

        if weight < 0:
            raise ValueError(
                "Dijkstra cannot handle negative edge weights"
            )


def _dijkstra_nonnegative(graph, start):
    """
    Dijkstra implementation for a graph already validated to have
    nonnegative edge weights.

    Returns:
        distances: Dictionary mapping nodes to shortest distances.
        predecessors: Dictionary mapping nodes to predecessor nodes.
    """

    if not graph.has_node(start):
        raise ValueError(f"Unknown start node: {start}")

    distances = {
        node: math.inf
        for node in graph.nodes()
    }
    predecessors = {
        node: None
        for node in graph.nodes()
    }

    distances[start] = 0

    counter = itertools.count()
    priority_queue = [
        (0, next(counter), start)
    ]

    while priority_queue:
        current_distance, _, current_node = heapq.heappop(
            priority_queue
        )

        if current_distance > distances[current_node]:
            continue

        for neighbour in graph.neighbors(current_node):
            weight = graph.edge_weight(current_node, neighbour)
            new_distance = current_distance + weight

            if new_distance < distances[neighbour]:
                distances[neighbour] = new_distance
                predecessors[neighbour] = current_node

                heapq.heappush(
                    priority_queue,
                    (
                        new_distance,
                        next(counter),
                        neighbour,
                    ),
                )

    return distances, predecessors


def dijkstra(graph, start):
    """Calculate shortest paths from start using Dijkstra's algorithm."""

    if not graph.has_node(start):
        raise ValueError(f"Unknown start node: {start}")

    _validate_nonnegative_weights(graph)

    return _dijkstra_nonnegative(graph, start)


def reconstruct_path(predecessors, start, target):
    """Reconstruct a shortest path from a predecessor dictionary."""

    if start not in predecessors or target not in predecessors:
        return []

    path = []
    current = target

    while current is not None:
        path.append(current)

        if current == start:
            return list(reversed(path))

        current = predecessors[current]

    return []
