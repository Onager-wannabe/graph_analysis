
import numpy as np
from scipy.sparse import csr_matrix

from graph_analysis._validation import _validate_pagerank_parameters


class PageRankEngine:
    """
    Reusable PageRank engine based on a sparse transition matrix.

    The engine constructs the transition matrix once during
    initialisation and reuses it for subsequent calculations.

    Supports directed and undirected, unweighted graphs.
    Edge weights are ignored.

    The engine represents a snapshot of the graph at
    construction time. Changes to the original graph are
    not reflected in an existing engine.

    Parameters
    ----------
    graph : GraphToolkit
        Graph used to construct the transition matrix.

    Notes
    -----
    Create a new PageRankEngine instance after modifying
    the original graph.

    Examples
    --------
    >>> from graph_analysis import GraphToolkit
    >>> from graph_analysis.algorithms import PageRankEngine
    >>> graph = GraphToolkit(directed=True)
    >>> graph.add_edge("A", "B")
    >>> graph.add_edge("B", "A")
    >>> engine = PageRankEngine(graph)
    >>> scores = engine.calculate()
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
        """
        Calculate PageRank using the precomputed transition matrix.

        Parameters
        ----------
        alpha : float, default=0.85
            Damping factor. Must satisfy 0 <= alpha < 1.
        max_iter : int, default=100
            Maximum number of power iterations.
        tol : float, default=1e-6
            Convergence tolerance. The algorithm converges when
            the L1 error is less than ``n * tol``.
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
        The transition matrix is reused for every calculation.
        Edge weights are ignored.
        """
        _validate_pagerank_parameters(
            alpha,
            max_iter,
            tol,
            return_info,
        )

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
