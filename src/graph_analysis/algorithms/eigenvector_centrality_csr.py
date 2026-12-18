
import math

import numpy as np
from scipy.sparse import coo_matrix, eye

from graph_analysis._validation import (
    _validate_eigenvector_parameters,
    _validate_eigenvector_weights,
)


def eigenvector_centrality_csr(
    graph,
    weight="weight",
    max_iter=1000,
    tol=1e-8,
    return_info=False,
):
    """
    Calculate eigenvector centrality using SciPy sparse CSR matrices.

    Uses power iteration on the adjacency matrix with an identity
    shift to improve convergence.

    For directed graphs, centrality is calculated from predecessors.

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

    Raises
    ------
    ValueError
        If parameters or edge weights are invalid, or if the algorithm
        fails to converge.
    """
    tol = _validate_eigenvector_parameters(
        max_iter=max_iter,
        tol=tol,
        return_info=return_info,
    )

    nodes = graph.nodes()
    n = len(nodes)

    validated_edges = _validate_eigenvector_weights(
        graph,
        weight=weight,
    )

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

    for u, v, edge_weight in validated_edges:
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
