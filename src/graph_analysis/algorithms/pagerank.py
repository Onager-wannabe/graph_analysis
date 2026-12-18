from graph_analysis._validation import _validate_pagerank_parameters


def pagerank(
    graph,
    alpha=0.85,
    max_iter=100,
    tol=1e-6,
    return_info=False,
):
    """
    Calculate PageRank using the power iteration method.

    The implementation supports directed and undirected,
    unweighted graphs. Edge weights are ignored.

    Dangling nodes redistribute their PageRank uniformly
    across all nodes. The initial rank and teleportation
    distribution are also uniform.

    Convergence is determined using the L1 norm of the
    difference between consecutive PageRank vectors.

    Parameters
    ----------
    graph : GraphToolkit
        Graph on which to calculate PageRank.
    alpha : float, default=0.85
        Damping factor. Must satisfy 0 <= alpha < 1.
    max_iter : int, default=100
        Maximum number of power iterations.
    tol : float, default=1e-6
        Convergence tolerance. The algorithm converges when
        the L1 error is less than ``n * tol``, where ``n`` is
        the number of nodes.
    return_info : bool, default=False
        If True, also return convergence information.

    Returns
    -------
    dict
        Mapping from node to PageRank score.

        If ``return_info=True``, returns a tuple containing
        the score dictionary and an information dictionary
        with ``iterations``, ``error`` and ``converged``.

    Raises
    ------
    TypeError
        If a parameter has an invalid type.
    ValueError
        If a parameter has an invalid value.
    RuntimeError
        If the algorithm does not converge within
        ``max_iter`` iterations.

    Notes
    -----
    This implementation uses unweighted connectivity.
    Edge attributes, including edge weights, do not affect
    the PageRank scores.

    The PageRank scores sum to 1 for non-empty graphs.

    Examples
    --------
    >>> from graph_analysis import GraphToolkit
    >>> from graph_analysis.algorithms import pagerank
    >>> graph = GraphToolkit(directed=True)
    >>> graph.add_edge("A", "B")
    >>> graph.add_edge("B", "A")
    >>> scores = pagerank(graph)
    """
    _validate_pagerank_parameters(
        alpha,
        max_iter,
        tol,
        return_info,
    )

    nodes = graph.nodes()
    n = len(nodes)

    if n == 0:
        if return_info:
            return {}, {
                "iterations": 0,
                "error": 0.0,
                "converged": True,
            }
        return {}

    # Build outgoing adjacency lists directly from NetworkX.
    source_adjacency = (
        graph.graph.succ
        if graph.is_directed()
        else graph.graph.adj
    )

    adjacency = {
        node: list(source_adjacency[node])
        for node in nodes
    }

    out_degree = {
        node: len(adjacency[node])
        for node in nodes
    }

    dangling_nodes = [
        node
        for node in nodes
        if out_degree[node] == 0
    ]

    # Uniform initial PageRank.
    rank = {node: 1.0 / n for node in nodes}

    # Uniform teleportation probability.
    teleport = (1.0 - alpha) / n

    for iteration in range(1, max_iter + 1):
        new_rank = {
            node: teleport
            for node in nodes
        }

        # Total rank belonging to dangling nodes.
        dangling_sum = sum(
            rank[node]
            for node in dangling_nodes
        )
        
        dangling_contribution = alpha * dangling_sum / n

        for node in nodes:
            new_rank[node] += dangling_contribution

        # Distribute rank over outgoing edges.
        for source in nodes:
            degree = out_degree[source]

            if degree == 0:
                continue

            contribution = alpha * rank[source] / degree

            for target in adjacency[source]:
                new_rank[target] += contribution
        
        # L1 convergence error.
        error = sum(
            abs(new_rank[node] - rank[node])
            for node in nodes
        )

        rank = new_rank

        if error < n * tol:
            if return_info:
                return rank, {
                    "iterations": iteration,
                    "error": error,
                    "converged": True,
                }

            return rank

    raise RuntimeError(
        f"PageRank did not converge after {max_iter} iterations"
    )
