
import math

import numpy as np
from scipy.sparse import coo_matrix, eye


def eigenvector_centrality_csr(
    graph,
    weight="weight",
    max_iter=1000,
    tol=1e-8,
    return_info=False,
):
    """
    Calculate eigenvector centrality using SciPy sparse CSR matrices.

    For directed graphs, centrality is calculated from predecessors.

    Parameters
    ----------
    graph : GraphToolkit
        Input graph.
    weight : str or None
        Edge attribute used as weight. None means unweighted.
    max_iter : int
        Maximum number of iterations.
    tol : float
        Convergence tolerance.
    return_info : bool
        If True, also return iteration count.

    Returns
    -------
    dict or tuple
        Centrality mapping, optionally with iteration count.
    """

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
        result = {}
        return (result, 0) if return_info else result

    if n == 1:
        result = {nodes[0]: 1.0}
        return (result, 0) if return_info else result

    index = {node: i for i, node in enumerate(nodes)}

    rows = []
    cols = []
    values = []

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

        # A[target, source] = weight
        rows.append(j)
        cols.append(i)
        values.append(edge_weight)

        if not graph.is_directed() and i != j:
            rows.append(i)
            cols.append(j)
            values.append(edge_weight)

    adjacency = coo_matrix(
        (values, (rows, cols)),
        shape=(n, n),
        dtype=np.float64,
    ).tocsr()

    identity = eye(n, format="csr", dtype=np.float64)

    shifted = adjacency + identity

    x = np.full(n, 1.0 / math.sqrt(n), dtype=np.float64)

    for iteration in range(1, max_iter + 1):
        y = shifted @ x

        norm = np.linalg.norm(y)

        if norm == 0.0 or not np.isfinite(norm):
            raise ValueError(
                "Eigenvector centrality is undefined for this graph"
            )

        y /= norm

        difference = np.sum(np.abs(y - x))

        x = y

        if difference < n * tol:
            result = {
                node: float(x[index[node]])
                for node in nodes
            }

            return (
                (result, iteration)
                if return_info
                else result
            )

    raise ValueError(
        f"Eigenvector centrality failed to converge "
        f"within {max_iter} iterations"
    )
