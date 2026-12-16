
import math

from graph_analysis._validation import (
    _validate_eigenvector_parameters,
    _validate_eigenvector_weights,
)


def _eigenvector_centrality(
    graph,
    weight="weight",
    max_iter=1000,
    tol=1e-8,
):
    """Internal implementation returning centrality and iteration count."""

    tol = _validate_eigenvector_parameters(
        max_iter=max_iter,
        tol=tol,
        return_info=False,
    )

    nodes = graph.nodes()
    n = len(nodes)

    if n == 0:
        return {}, 0

    if n == 1:
        return {nodes[0]: 1.0}, 0

    index = {node: i for i, node in enumerate(nodes)}
    incoming = [[] for _ in range(n)]

    validated_edges = _validate_eigenvector_weights(
        graph,
        weight=weight,
    )

    for u, v, edge_weight in validated_edges:
        i = index[u]
        j = index[v]

        incoming[j].append((i, edge_weight))

        if not graph.is_directed() and i != j:
            incoming[i].append((j, edge_weight))

    x = [1.0 / math.sqrt(n)] * n

    for iteration in range(1, max_iter + 1):
        y = []

        for i in range(n):
            value = x[i]

            for j, edge_weight in incoming[i]:
                value += edge_weight * x[j]

            y.append(value)

        norm = math.hypot(*y)

        if norm == 0.0 or not math.isfinite(norm):
            raise ValueError(
                "Eigenvector centrality is undefined for this graph"
            )

        y = [value / norm for value in y]

        difference = math.fsum(
            abs(y[i] - x[i])
            for i in range(n)
        )

        x = y

        if difference < n * tol:
            result = {
                node: x[index[node]]
                for node in nodes
            }
            return result, iteration

    raise ValueError(
        f"Eigenvector centrality failed to converge "
        f"within {max_iter} iterations"
    )


def eigenvector_centrality(
    graph,
    weight="weight",
    max_iter=1000,
    tol=1e-8,
    return_info=False,
):
    """
    Calculate eigenvector centrality using power iteration.

    Parameters
    ----------
    graph : GraphToolkit
        Input graph.
    weight : str or None
        Edge attribute used as weight. Missing attributes default to 1.0.
        If None, all edges receive equal weight.
    max_iter : int
        Maximum number of power iterations.
    tol : float
        Convergence tolerance.
    return_info : bool
        If True, also return the number of iterations.

    Returns
    -------
    dict or tuple
        Centrality scores, optionally together with iteration count.
    """

    _validate_eigenvector_parameters(
        max_iter=max_iter,
        tol=tol,
        return_info=return_info,
    )

    result, iterations = _eigenvector_centrality(
        graph,
        weight=weight,
        max_iter=max_iter,
        tol=tol,
    )

    if return_info:
        return result, iterations

    return result
