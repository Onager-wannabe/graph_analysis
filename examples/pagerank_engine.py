
import numpy as np
from scipy.sparse import csr_matrix


class PageRankEngine:
    """
    Reusable PageRank engine based on a precomputed CSR matrix.

    The engine builds its transition matrix when instantiated.
    Subsequent calculations reuse this matrix.

    The graph is treated as an immutable snapshot. Changes to the
    original graph after engine construction are not reflected in
    the engine. Create a new PageRankEngine to use an updated graph.
    """
    def __init__(self, graph):
        self.nodes = graph.nodes()
        self.n = len(self.nodes)

        self.node_to_index = {
            node: index
            for index, node in enumerate(self.nodes)
        }

        self.transition = None
        self.dangling_indices = np.array([], dtype=np.int64)

        if self.n == 0:
            return

        adjacency = (
            graph.graph.succ
            if graph.is_directed()
            else graph.graph.adj
        )

        rows = []
        cols = []
        data = []

        dangling = []

        for source_index, source in enumerate(self.nodes):
            neighbours = adjacency[source]
            degree = len(neighbours)

            if degree == 0:
                dangling.append(source_index)
                continue

            contribution = 1.0 / degree

            for target in neighbours:
                rows.append(self.node_to_index[target])
                cols.append(source_index)
                data.append(contribution)

        self.transition = csr_matrix(
            (
                np.asarray(data, dtype=np.float64),
                (
                    np.asarray(rows, dtype=np.int64),
                    np.asarray(cols, dtype=np.int64),
                ),
            ),
            shape=(self.n, self.n),
        )

        self.dangling_indices = np.asarray(
            dangling,
            dtype=np.int64,
        )

    def calculate(
        self,
        alpha=0.85,
        max_iter=100,
        tol=1e-6,
        return_info=False,
    ):
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha must be in [0, 1)")

        if max_iter <= 0:
            raise ValueError("max_iter must be positive")

        if tol <= 0:
            raise ValueError("tol must be positive")

        if self.n == 0:
            if return_info:
                return {}, {
                    "iterations": 0,
                    "error": 0.0,
                    "converged": True,
                }
            return {}

        rank = np.full(
            self.n,
            1.0 / self.n,
            dtype=np.float64,
        )

        teleport = (1.0 - alpha) / self.n

        for iteration in range(1, max_iter + 1):
            dangling_sum = (
                rank[self.dangling_indices].sum()
                if self.dangling_indices.size
                else 0.0
            )

            new_rank = (
                teleport
                + alpha * dangling_sum / self.n
                + alpha * (self.transition @ rank)
            )

            error = np.abs(new_rank - rank).sum()
            rank = new_rank

            if error < self.n * tol:
                result = {
                    node: float(rank[index])
                    for index, node in enumerate(self.nodes)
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
