import heapq
import itertools
import math
from graph_analysis._validation import _validate_edge_weights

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
    """
    Calculate shortest paths from a starting node using Dijkstra's algorithm.

    Supports directed and undirected graphs with nonnegative edge weights.
    Nodes that cannot be reached from the starting node retain an infinite
    distance and have no predecessor.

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
            Mapping of each node to its predecessor on the shortest path.
            The starting node and unreachable nodes have predecessor None.

    Raises
    ------
    ValueError
        If the starting node does not exist or the graph contains
        negative or otherwise invalid edge weights.
    """

    if not graph.has_node(start):
        raise ValueError(f"Unknown start node: {start}")

    _validate_edge_weights(
        graph,
        allow_negative=False,
    )

    return _dijkstra_nonnegative(graph, start)


def reconstruct_path(predecessors, start, target):
    """
    Reconstruct a path from a predecessor dictionary.

    Parameters
    ----------
    predecessors : dict
        Mapping of nodes to their predecessor nodes, typically returned
        by dijkstra().
    start : node
        Starting node of the path.
    target : node
        Destination node.

    Returns
    -------
    list
        Nodes forming the path from start to target, including both
        endpoints. Returns an empty list if either endpoint is missing
        or no path can be reconstructed.
    """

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
