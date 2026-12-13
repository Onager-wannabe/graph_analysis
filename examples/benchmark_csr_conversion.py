
import random
import time
import statistics

import networkx as nx
import numpy as np

from scipy.sparse import csr_matrix, diags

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
        node: index for index, node in enumerate(nodes)
    }

    adjacency = (
        graph.graph.succ
        if graph.is_directed()
        else graph.graph.adj
    )

    rows, cols, data = [], [], []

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

    matrix = csr_matrix(
        (
            np.asarray(data, dtype=np.float64),
            (
                np.asarray(rows, dtype=np.int64),
                np.asarray(cols, dtype=np.int64),
            ),
        ),
        shape=(n, n),
    )

    return matrix


def build_csr_networkx(graph):
    nodes = graph.nodes()
    n = len(nodes)

    # A[source, target] = 1
    adjacency = nx.to_scipy_sparse_array(
        graph.graph,
        nodelist=nodes,
        dtype=np.float64,
        weight=None,
        format="csr",
    )

    adjacency = csr_matrix(adjacency)

    # Out-degree for every source node.
    degree = np.asarray(
        adjacency.sum(axis=1)
    ).ravel()

    inverse_degree = np.zeros(n, dtype=np.float64)

    np.divide(
        1.0,
        degree,
        out=inverse_degree,
        where=degree > 0,
    )

    # P[target, source] = A[target, source] / out_degree[source]
    transition = (
        adjacency.transpose().tocsr()
        @ diags(inverse_degree, format="csr")
    )

    return transition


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
        f"{'Lists ms':>10} {'NX ms':>10} "
        f"{'Speedup':>9} {'Error':>12}"
    )
    print("-" * 75)

    for directed, n, p in cases:
        graph = create_graph(n, p, directed)

        list_matrix = build_csr_lists(graph)
        nx_matrix = build_csr_networkx(graph)

        difference = (list_matrix - nx_matrix).data

        max_error = (
            np.max(np.abs(difference))
            if difference.size
            else 0.0
        )

        assert max_error < 1e-12

        list_ms = benchmark(build_csr_lists, graph)
        nx_ms = benchmark(build_csr_networkx, graph)

        print(
            f"{'Dir' if directed else 'Und':<8} "
            f"{n:>6} "
            f"{graph.number_of_edges():>8} "
            f"{list_ms:>10.3f} "
            f"{nx_ms:>10.3f} "
            f"{list_ms / nx_ms:>9.2f} "
            f"{max_error:>12.2e}"
        )

    print("\nAll matrix comparisons passed.")


if __name__ == "__main__":
    main()
