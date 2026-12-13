
def degree_centrality(graph, mode="total"):
    """
    Calculate normalised degree centrality.

    Args:
        graph: GraphToolkit instance.
        mode: "total", "in" or "out".

    Returns:
        dict: Node -> degree centrality.
    """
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
