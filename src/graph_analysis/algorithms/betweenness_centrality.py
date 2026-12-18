from collections import deque


def betweenness_centrality(graph, normalized=True):
    """
    Calculate betweenness centrality using Brandes' algorithm.

    Betweenness centrality measures how often a node lies on
    shortest paths between other pairs of nodes.

    Supports directed and undirected, unweighted graphs.
    Shortest paths are calculated using breadth-first search.

    Parameters
    ----------
    graph : GraphToolkit
        Graph whose node betweenness centrality should be calculated.
    normalized : bool, default=True
        If True, normalise centrality values using the standard
        NetworkX convention.

        For undirected graphs, values are divided by
        (n - 1)(n - 2) / 2.

        For directed graphs, values are divided by
        (n - 1)(n - 2).

        If False, return unnormalised centrality values.

    Returns
    -------
    dict
        Dictionary mapping each node to its betweenness centrality.

        Nodes with no contribution receive a value of 0.0.
        Empty graphs return an empty dictionary.

    Raises
    ------
    TypeError
        If normalized is not a bool.

    Notes
    -----
    The implementation uses Brandes' algorithm.

    For each source node, breadth-first search determines shortest
    path distances, counts the number of shortest paths, and records
    predecessor relationships. Dependencies are then accumulated
    in reverse traversal order.

    The implementation supports disconnected graphs and graphs
    containing isolated nodes.

    Edge weights are ignored. All edges are treated as having
    unit length.

    The algorithm has time complexity O(V(V + E)), where V is the
    number of nodes and E is the number of edges. Its auxiliary
    space complexity is O(V + E).

    For graphs with at most two nodes, all centrality values are
    zero.

    Examples
    --------
    >>> graph = GraphToolkit()
    >>> graph.add_edge("A", "B")
    >>> graph.add_edge("B", "C")
    >>> result = betweenness_centrality(graph)
    >>> result["B"]
    1.0
    """
    if not isinstance(normalized, bool):
        raise TypeError("normalized must be a bool")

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
