import heapq
from itertools import count
from math import inf


def dijkstra(graph, start):
    """
    Calculate shortest distances from start to all reachable nodes.

    Returns:
        distances: Dictionary mapping nodes to shortest distances.
        predecessors: Dictionary mapping nodes to their predecessors.

    Raises:
        ValueError: If start does not exist or a negative edge weight
                    is found.
    """

    if not graph.has_node(start):
        raise ValueError(f"Unknown start node: {start}")

    # Dijkstra requires non-negative edge weights.
    for _, _, attributes in graph.edges():
        weight = attributes.get("weight", 1.0)

        if weight < 0:
            raise ValueError("Dijkstra cannot handle negative edge weights")

    distances = {
        node: inf for node in graph.nodes()
    }

    predecessors = {
        node: None for node in graph.nodes()
    }

    distances[start] = 0

    # Counter prevents heapq from comparing node objects
    # when two distances are equal.
    sequence = count()
    priority_queue = [(0, next(sequence), start)]

    while priority_queue:
        current_distance, _, current_node = heapq.heappop(
            priority_queue
        )

        # Ignore outdated entries in the priority queue.
        if current_distance > distances[current_node]:
            continue

        for neighbour in graph.neighbors(current_node):
            edge_data = graph.graph[current_node][neighbour]
            weight = edge_data.get("weight", 1.0)

            new_distance = current_distance + weight

            if new_distance < distances[neighbour]:
                distances[neighbour] = new_distance
                predecessors[neighbour] = current_node

                heapq.heappush(
                    priority_queue,
                    (new_distance, next(sequence), neighbour)
                )

    return distances, predecessors


def reconstruct_path(predecessors, start, target):
    """
    Reconstruct a shortest path using the predecessor dictionary.

    Returns:
        List of nodes forming the path.
        Empty list if target is unreachable.
    """

    if target not in predecessors:
        return []

    path = []
    current = target

    while current is not None:
        path.append(current)

        if current == start:
            break

        current = predecessors[current]

    if not path or path[-1] != start:
        return []

    return list(reversed(path))
