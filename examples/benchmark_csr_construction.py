
import random
import time
import statistics

import numpy as np
from scipy.sparse import csr_matrix

from graph_analysis.graph_toolkit import GraphToolkit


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


def build_csr_lists(graph):
    nodes = graph.nodes()
    n = len(nodes)

    node_to_index = {
        node: index
        for index, node in enumerate(nodes)
    }

    adjacency = (
        graph.graph.succ
        if graph.is_directed()
        else graph.graph.adj
    )

    rows = []
    cols = []
    data = []

    for source_index, source in enumerate(nodes):
        neighbours = adjacency[source]
        degree = len(neighbours)

        if degree == 0:
            continue

        contribution = 1.0 / degree

        for target in neighbours:
            rows.append(node_to_index[target])
            cols.append(source_index)
            data.append(contribution)

    return csr_matrix(
        (
            np.asarray(data, dtype=np.float64),
            (
                np.asarray(rows, dtype=np.int64),
                np.asarray(cols, dtype=np.int64),
            ),
        ),
        shape=(n, n),
    )


def build_csr_direct(graph):
    nodes = graph.nodes()
    n = len(nodes)

    node_to_index = {
        node: index
        for index, node in enumerate(nodes)
    }

    adjacency = (
        graph.graph.succ
        if graph.is_directed()
        else graph.graph.adj
    )

    # Räkna antal inkommande länkar per destination.
    counts = np.zeros(n, dtype=np.int64)
    out_degree = np.zeros(n, dtype=np.int64)

    for source_index, source in enumerate(nodes):
        neighbours = adjacency[source]
        out_degree[source_index] = len(neighbours)

        for target in neighbours:
            counts[node_to_index[target]] += 1

    # CSR-radpekare.
    indptr = np.empty(n + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])

    nnz = int(indptr[-1])

    indices = np.empty(nnz, dtype=np.int64)
    data = np.empty(nnz, dtype=np.float64)

    positions = indptr[:-1].copy()

    # Fyll CSR direkt.
    for source_index, source in enumerate(nodes):
        degree = out_degree[source_index]

        if degree == 0:
            continue

        contribution = 1.0 / degree

        for target in adjacency[source]:
            target_index = node_to_index[target]
            position = positions[target_index]

            indices[position] = source_index
            data[position] = contribution

            positions[target_index] += 1

    return csr_matrix(
        (data, indices, indptr),
        shape=(n, n),
    )


def benchmark(function, graph, repeats=7):
    function(graph)

    measurements = []

    for _ in range(repeats):
        start = time.perf_counter()
        function(graph)
        measurements.append(
            (time.perf_counter() - start) * 1000
        )

    return statistics.median(measurements)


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
        f"{'Lists ms':>10} {'Direct ms':>11} "
        f"{'Speedup':>9} {'Error':>12}"
    )
    print("-" * 75)

    for directed, n, p in cases:
        graph = create_graph(n, p, directed)

        list_matrix = build_csr_lists(graph)
        direct_matrix = build_csr_direct(graph)

        difference = (
            list_matrix - direct_matrix
        ).data

        max_error = (
            np.max(np.abs(difference))
            if difference.size
            else 0.0
        )

        assert max_error < 1e-12

        list_ms = benchmark(build_csr_lists, graph)
        direct_ms = benchmark(build_csr_direct, graph)

        print(
            f"{'Dir' if directed else 'Und':<8} "
            f"{n:>6} "
            f"{graph.number_of_edges():>8} "
            f"{list_ms:>10.3f} "
            f"{direct_ms:>11.3f} "
            f"{list_ms / direct_ms:>9.2f} "
            f"{max_error:>12.2e}"
        )


if __name__ == "__main__":
    main()
