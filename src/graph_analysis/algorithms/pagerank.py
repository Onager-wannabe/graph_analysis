
def pagerank(
    graph,
    alpha=0.85,
    max_iter=100,
    tol=1e-6,
    return_info=False,
):
    """
    Calculate PageRank using the power iteration method.

    Args:
        graph: GraphToolkit instance.
        alpha: Damping factor.
        max_iter: Maximum number of iterations.
        tol: Convergence tolerance.
        return_info: Return convergence information if True.

    Returns:
        dict: Node -> PageRank value.

        If return_info=True:
            (scores, information)
    """
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must be in [0, 1)")

    if max_iter <= 0:
        raise ValueError("max_iter must be positive")

    if tol <= 0:
        raise ValueError("tol must be positive")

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
