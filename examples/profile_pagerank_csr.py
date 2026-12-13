
import random
import time
import statistics

import numpy as np
from scipy.sparse import csc_matrix

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.pagerank_csr import pagerank_csr


ALPHA = 0.85
MAX_ITER = 100
TOL = 1e-6
REPEATS = 7


def create_graph(n, p, directed, seed=42):
    rng = random.Random(seed)
    graph = GraphToolkit(directed=directed)

    for node in range(n):
        graph.add_node(node)

    for source in range(n):
        for target in range(n):
            if source == target:
                continue

            if not directed and target <= source:
                continue

            if rng.random() < p:
                graph.add_edge(source, target)

    return graph


def build_transition_matrix(graph):
    nodes = graph.nodes()
    n = len(nodes)

    if n == 0:
        return nodes, csr_matrix((0, 0)), np.array([], dtype=np.int64)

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

#    adjacency = (
#        graph.graph.succ
#        if graph.is_directed()
#        else graph.graph.adj
#    )

#    rows = []
#    cols = []
#    data = []
#    dangling = []

#    for source_index, source in enumerate(nodes):
#        neighbours = adjacency[source]
#        degree = len(neighbours)

#        if degree == 0:
#            dangling.append(source_index)
#            continue

#        contribution = 1.0 / degree
#
#        for target in neighbours:
#            rows.append(node_to_index[target])
#            cols.append(source_index)
#            data.append(contribution)

#    matrix = csr_matrix(
#        (
#            np.asarray(data, dtype=np.float64),
#            (
#                np.asarray(rows, dtype=np.int64),
#                np.asarray(cols, dtype=np.int64),
#            ),
#        ),
#        shape=(n, n),
#    )

#    return nodes, matrix, np.asarray(dangling, dtype=np.int64)
    return nodes, transition, np.asarray(dangling_indices, dtype=np.int64)

def iterate_pagerank(matrix, dangling, n):
    rank = np.full(n, 1.0 / n, dtype=np.float64)
    teleport = (1.0 - ALPHA) / n

    for iteration in range(1, MAX_ITER + 1):
        dangling_sum = (
            rank[dangling].sum()
            if dangling.size
            else 0.0
        )

        new_rank = (
            teleport
            + ALPHA * dangling_sum / n
            + ALPHA * (matrix @ rank)
        )

        error = np.abs(new_rank - rank).sum()
        rank = new_rank

        if error < n * TOL:
            return rank, iteration

    raise RuntimeError("PageRank did not converge")


def median_time(function):
    function()  # Warm-up

    measurements = []

    for _ in range(REPEATS):
        start = time.perf_counter()
        function()
        measurements.append(
            (time.perf_counter() - start) * 1000
        )

    return statistics.median(measurements)


def profile(graph):
    nodes, matrix, dangling = build_transition_matrix(graph)
    n = len(nodes)

    # Kontrollera resultatet mot produktionsimplementationen.
    expected = pagerank_csr(
        graph,
        alpha=ALPHA,
        max_iter=MAX_ITER,
        tol=TOL,
    )

    rank, iterations = iterate_pagerank(
        matrix,
        dangling,
        n,
    )

    actual = {
        node: float(rank[index])
        for index, node in enumerate(nodes)
    }

    max_error = max(
        (
            abs(expected[node] - actual[node])
            for node in expected
        ),
        default=0.0,
    )

    assert max_error < 1e-10

    # Mät de två faserna separat.
    build_ms = median_time(
        lambda: build_transition_matrix(graph)
    )

    iteration_ms = median_time(
        lambda: iterate_pagerank(matrix, dangling, n)
    )

    # Mät hela processen separat.
    def complete_run():
        local_nodes, local_matrix, local_dangling = (
            build_transition_matrix(graph)
        )

        return iterate_pagerank(
            local_matrix,
            local_dangling,
            len(local_nodes),
        )

    total_ms = median_time(complete_run)

    return build_ms, iteration_ms, total_ms, iterations


def main():
    cases = [
        (False, 100, 0.01),
        (False, 300, 0.05),
        (False, 1000, 0.20),
        (True, 100, 0.01),
        (True, 300, 0.05),
        (True, 1000, 0.20),
    ]

    print(
        f"{'Graph':<8} {'Nodes':>6} {'Edges':>8} "
        f"{'Iter':>5} {'Build ms':>10} "
        f"{'Iter ms':>10} {'Total ms':>10} "
        f"{'Build %':>9}"
    )
    print("-" * 85)

    for directed, n, p in cases:
        graph = create_graph(n, p, directed)

        build_ms, iteration_ms, total_ms, iterations = (
            profile(graph)
        )

        build_percent = 100.0 * build_ms / total_ms

        print(
            f"{'Dir' if directed else 'Und':<8} "
            f"{n:>6} "
            f"{graph.number_of_edges():>8} "
            f"{iterations:>5} "
            f"{build_ms:>10.3f} "
            f"{iteration_ms:>10.3f} "
            f"{total_ms:>10.3f} "
            f"{build_percent:>8.1f}%"
        )

    print("\nAll correctness checks passed.")


if __name__ == "__main__":
    main()
