
def degree_centrality(graph, mode="total"):
    """
    Calculate normalised degree centrality.

    Parameters
    ----------
    graph : GraphToolkit
        Graph for which degree centrality is calculated.
    mode : str, optional
        Degree type:
        - "total": Total degree (default).
        - "in": In-degree, only for directed graphs.
        - "out": Out-degree, only for directed graphs.

    Returns
    -------
    dict
        Mapping of nodes to their normalised degree centrality.

    Raises
    ------
    TypeError
        If mode is not a string.
    ValueError
        If mode is invalid, or in-degree/out-degree is requested
        for an undirected graph.

    Notes
    -----
    Centrality is normalised by n - 1, where n is the number
    of nodes. For directed graphs, total degree centrality can
    exceed 1.0.

    Edge weights are ignored. Self-loops contribute two to the
    degree of an undirected node.

    Time complexity: O(V + E).
    Space complexity: O(V).
    """

    if not isinstance(mode, str):
        raise TypeError("mode must be a string")

    if mode not in {"total", "in", "out"}:
        raise ValueError("mode must be 'total', 'in' or 'out'")

    directed = graph.is_directed()

    if not directed and mode != "total":
        raise ValueError(
            "In-degree and out-degree require a directed graph"
        )

    nodes = graph.nodes()
    n = len(nodes)

    if n == 0:
        return {}

    if n == 1:
        return {node: 1.0 for node in nodes}

    centrality = {node: 0 for node in nodes}

    for source, target, _ in graph.edges():
        if directed:
            if mode in {"total", "out"}:
                centrality[source] += 1

            if mode in {"total", "in"}:
                centrality[target] += 1

        else:
            centrality[source] += 1
            centrality[target] += 1

    return {
        node: degree / (n - 1)
        for node, degree in centrality.items()
    }
