
from collections import deque


def closeness_centrality(
    graph,
    wf_improved=True,
    direction="in",
):
    """
    Calculate closeness centrality using BFS.

    Args:
        graph: GraphToolkit instance.
        wf_improved: Apply Wasserman-Faust correction for
            disconnected graphs.
        direction: For directed graphs, "in" calculates distances
            towards each node and "out" calculates distances
            from each node.

    Returns:
        dict: Node -> closeness centrality.
    """
    if direction not in {"in", "out"}:
        raise ValueError("direction must be 'in' or 'out'")

    nodes = graph.nodes()
    n = len(nodes)

    if n == 0:
        return {}

    if n == 1:
        return {nodes[0]: 0.0}

    directed = graph.is_directed()

    # Build adjacency lists.
    adjacency = {node: [] for node in nodes}

    for source, target, _ in graph.edges():
        if directed:
            if direction == "out":
                adjacency[source].append(target)
            else:
                # Reverse edges to calculate inward distances.
                adjacency[target].append(source)
        else:
            adjacency[source].append(target)
            adjacency[target].append(source)

    centrality = {}

    for start in nodes:
        distances = {start: 0}
        queue = deque([start])

        # BFS from the current node.
        while queue:
            current = queue.popleft()

            for neighbour in adjacency[current]:
                if neighbour not in distances:
                    distances[neighbour] = distances[current] + 1
                    queue.append(neighbour)

        reachable = len(distances) - 1
        total_distance = sum(distances.values())

        if reachable == 0:
            centrality[start] = 0.0
            continue

        # Classical closeness centrality.
        closeness = reachable / total_distance

        # Wasserman-Faust correction.
        if wf_improved:
            closeness *= reachable / (n - 1)

        centrality[start] = closeness

    return centrality
