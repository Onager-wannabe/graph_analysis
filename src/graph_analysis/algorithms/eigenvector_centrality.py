
import math


def _eigenvector_centrality(
    graph,
    weight="weight",
    max_iter=1000,
    tol=1e-8,
):
    """Internal implementation returning centrality and iteration count."""

    if (
        isinstance(max_iter, bool)
        or not isinstance(max_iter, int)
        or max_iter <= 0
    ):
        raise ValueError("max_iter must be a positive integer")

    if (
        isinstance(tol, bool)
        or not isinstance(tol, (int, float))
        or not math.isfinite(tol)
        or tol <= 0
    ):
        raise ValueError("tol must be a positive finite number")

    nodes = graph.nodes()
    n = len(nodes)

    if n == 0:
        return {}, 0

    if n == 1:
        return {nodes[0]: 1.0}, 0

    index = {node: i for i, node in enumerate(nodes)}

    incoming = [[] for _ in range(n)]

    for u, v, data in graph.edges():
        if weight is None:
            edge_weight = 1.0
        else:
            edge_weight = data.get(weight, 1.0)

        if isinstance(edge_weight, bool) or not isinstance(
            edge_weight, (int, float)
        ):
            raise ValueError(
                f"Invalid edge weight on ({u}, {v}): {edge_weight}"
            )

        try:
            edge_weight = float(edge_weight)
        except (OverflowError, ValueError):
            raise ValueError(
                f"Invalid edge weight on ({u}, {v}): {edge_weight}"
            ) from None

        if not math.isfinite(edge_weight) or edge_weight < 0:
            raise ValueError(
                f"Invalid edge weight on ({u}, {v}): {edge_weight}"
            )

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

        norm = math.sqrt(math.fsum(value * value for value in y))

        if norm == 0.0:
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
):
    """
    Calculate eigenvector centrality using power iteration.

    Returns a dictionary mapping nodes to centrality scores.
    """
    result, _ = _eigenvector_centrality(
        graph,
        weight=weight,
        max_iter=max_iter,
        tol=tol,
    )
    return result
