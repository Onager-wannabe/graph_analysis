
import numpy as np
from scipy.sparse import csc_matrix


def pagerank_csr(
    graph,
    alpha=0.85,
    max_iter=100,
    tol=1e-6,
    return_info=False,
):
    """
    Calculate PageRank using a SciPy CSR transition matrix.

    Supports directed and undirected, unweighted graphs.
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

#    source_adjacency = (
#        graph.graph.succ
#        if graph.is_directed()
#        else graph.graph.adj
#    )

    # Build the transition matrix:
    #
    # transition[target, source] = 1 / out_degree[source]
    #
    # This allows us to calculate all rank contributions
    # using one sparse matrix-vector multiplication.

#    rows = []
#    cols = []
#    data = []

#    dangling_indices = []

#    for source_index, source in enumerate(nodes):
#        neighbours = source_adjacency[source]
#        degree = len(neighbours)

#        if degree == 0:
#            dangling_indices.append(source_index)
#            continue

#        contribution = 1.0 / degree

#        for target in neighbours:
#            rows.append(node_to_index[target])
#            cols.append(source_index)
#            data.append(contribution)

#    transition = csr_matrix(
#        (
#            np.asarray(data, dtype=np.float64),
#            (
#                np.asarray(rows, dtype=np.int64),
#                np.asarray(cols, dtype=np.int64),
#            ),
#        ),
#        shape=(n, n),
#    )

#    dangling_indices = np.asarray(
#        dangling_indices,
#        dtype=np.int64,
#    )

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
