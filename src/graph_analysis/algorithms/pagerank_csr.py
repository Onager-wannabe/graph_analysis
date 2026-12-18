import numpy as np
from scipy.sparse import csc_matrix
from graph_analysis._validation import _validate_pagerank_parameters


def pagerank_csr(
    graph,
    alpha=0.85,
    max_iter=100,
    tol=1e-6,
    return_info=False,
):
    """
    Calculate PageRank using a SciPy sparse transition matrix.

    The implementation supports directed and undirected,
    unweighted graphs. Edge weights are ignored.

    The transition matrix is constructed in CSC format.
    Dangling nodes redistribute their PageRank uniformly
    across all nodes.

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

    node_to_index = {
        node: index
        for index, node in enumerate(nodes)
    }

    source_adjacency = (
        graph.graph.succ
        if graph.is_directed()
        else graph.graph.adj
    )

    # Antalet icke-noll-element i matrisen.
    nnz = sum(
        len(source_adjacency[node])
        for node in nodes
    )

    # CSC: varje kolumn representerar en källnod.
    indptr = np.empty(n + 1, dtype=np.int64)
    indices = np.empty(nnz, dtype=np.int64)
    data = np.empty(nnz, dtype=np.float64)

    indptr[0] = 0

    dangling_indices = []
    position = 0

    for source_index, source in enumerate(nodes):
        neighbours = source_adjacency[source]
        degree = len(neighbours)

        if degree == 0:
            dangling_indices.append(source_index)
        else:
            contribution = 1.0 / degree

            for target in neighbours:
                indices[position] = node_to_index[target]
                data[position] = contribution
                position += 1

        indptr[source_index + 1] = position

    transition = csc_matrix(
        (data, indices, indptr),
        shape=(n, n),
    )

    dangling_indices = np.asarray(
        dangling_indices,
        dtype=np.int64,
    )

    # Uniform initial PageRank.
    rank = np.full(n, 1.0 / n, dtype=np.float64)

    teleport = (1.0 - alpha) / n

    for iteration in range(1, max_iter + 1):
        dangling_sum = (
            rank[dangling_indices].sum()
            if dangling_indices.size
            else 0.0
        )

        new_rank = (
            teleport
            + alpha * dangling_sum / n
            + alpha * (transition @ rank)
        )

        error = np.abs(new_rank - rank).sum()

        rank = new_rank

        if error < n * tol:
            result = {
                node: float(rank[index])
                for index, node in enumerate(nodes)
            }

            if return_info:
                return result, {
                    "iterations": iteration,
                    "error": float(error),
                    "converged": True,
                }

            return result

    raise RuntimeError(
        f"PageRank did not converge after {max_iter} iterations"
    )
