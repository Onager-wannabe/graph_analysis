
from collections import deque


def betweenness_centrality(graph, normalized=True):
    """
    Calculate betweenness centrality using Brandes' algorithm.

    Supports directed and undirected, unweighted graphs.

    Args:
        graph: GraphToolkit instance.
        normalized: If True, normalise values to the range
            [0, 1] for simple graphs with at least three nodes.

    Returns:
        dict: Node -> betweenness centrality.
    """
    nodes = graph.nodes()
    n = len(nodes)

    centrality = {node: 0.0 for node in nodes}

    if n <= 2:
        return centrality

    directed = graph.is_directed()

    # Build adjacency lists.
    adjacency = {node: [] for node in nodes}

    for source, target, _ in graph.edges():
        adjacency[source].append(target)

        if not directed:
            adjacency[target].append(source)

    # Brandes algorithm: one BFS per source node.
    for source in nodes:
        stack = []

        predecessors = {
            node: [] for node in nodes
        }

        sigma = {
            node: 0 for node in nodes
        }

        distance = {
            node: -1 for node in nodes
        }

        sigma[source] = 1
        distance[source] = 0

        queue = deque([source])

        while queue:
            current = queue.popleft()
            stack.append(current)

            for neighbour in adjacency[current]:

                # First visit: discover shortest distance.
                if distance[neighbour] < 0:
                    distance[neighbour] = (
                        distance[current] + 1
                    )
                    queue.append(neighbour)

                # Count shortest paths and record predecessors.
                if distance[neighbour] == distance[current] + 1:
                    sigma[neighbour] += sigma[current]
                    predecessors[neighbour].append(current)

        # Accumulate dependencies in reverse BFS order.
        dependency = {
            node: 0.0 for node in nodes
        }

        while stack:
            current = stack.pop()

            for predecessor in predecessors[current]:
                dependency[predecessor] += (
                    sigma[predecessor]
                    / sigma[current]
                    * (1.0 + dependency[current])
                )

            if current != source:
                centrality[current] += dependency[current]

    # Undirected graphs count each pair twice.
    if not directed:
        centrality = {
            node: value / 2.0
            for node, value in centrality.items()
        }

    # Normalisation.
    if normalized:
        if directed:
            scale = 1.0 / ((n - 1) * (n - 2))
        else:
            scale = 2.0 / ((n - 1) * (n - 2))

        centrality = {
            node: value * scale
            for node, value in centrality.items()
        }

    return centrality
