
from collections import deque


def closeness_centrality(
    graph,
    wf_improved=True,
    direction="in",
):
    """
    Calculate closeness centrality using breadth-first search.

    Closeness centrality measures how close a node is to all other
    reachable nodes in the graph. Shortest-path distances are
    calculated using BFS, so edge weights are ignored.

    Parameters
    ----------
    graph : GraphToolkit
        Graph on which to calculate closeness centrality.
    wf_improved : bool, default=True
        Apply the Wasserman-Faust correction for disconnected
        graphs. When enabled, the centrality is multiplied by
        the fraction of nodes reachable from the current node.
    direction : {"in", "out"}, default="in"
        Direction used for directed graphs.

        - "in": Calculate distances towards each node.
        - "out": Calculate distances from each node.

        For undirected graphs, this parameter has no effect.

    Returns
    -------
    dict
        Mapping of nodes to their closeness centrality values.

    Raises
    ------
    TypeError
        If ``wf_improved`` is not a boolean or ``direction`` is
        not a string.
    ValueError
        If ``direction`` is neither ``"in"`` nor ``"out"``.

    Notes
    -----
    For a node u, classical closeness centrality is defined as

        C(u) = r(u) / sum(d(u, v))

    where r(u) is the number of reachable nodes, excluding u,
    and d(u, v) is the shortest-path distance from u to v.

    With the Wasserman-Faust correction:

        C_WF(u) = C(u) * r(u) / (n - 1)

    where n is the total number of nodes.

    The implementation uses BFS and ignores edge weights.
    For directed graphs, the default ``direction="in"`` follows
    NetworkX's standard closeness centrality convention.

    Empty graphs return an empty dictionary. Single-node graphs
    and isolated nodes have centrality zero.

    Time Complexity
    ---------------
    O(V * (V + E)), where V is the number of nodes and E is the
    number of edges.

    Space Complexity
    ----------------
    O(V + E) for the adjacency lists and BFS data structures.
    """
    if not isinstance(wf_improved, bool):
        raise TypeError("wf_improved must be a bool")

    if not isinstance(direction, str):
        raise TypeError("direction must be a string")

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
