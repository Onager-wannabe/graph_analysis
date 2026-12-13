
import random
import time
import statistics

import networkx as nx

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.pagerank import pagerank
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


def run_python(graph):
    return pagerank(
        graph,
        alpha=ALPHA,
        max_iter=MAX_ITER,
        tol=TOL,
    )


def run_csr(graph):
    return pagerank_csr(
        graph,
        alpha=ALPHA,
        max_iter=MAX_ITER,
        tol=TOL,
    )


def run_networkx(graph):
    return nx.pagerank(
        graph.graph,
        alpha=ALPHA,
        max_iter=MAX_ITER,
        tol=TOL,
    )


def benchmark(function, graph):
    # Warm-up
    function(graph)

    measurements = []

    for _ in range(REPEATS):
        start = time.perf_counter()
        function(graph)
        elapsed = (time.perf_counter() - start) * 1000
        measurements.append(elapsed)

    return statistics.median(measurements)


def verify(graph):
    python_result = run_python(graph)
    csr_result = run_csr(graph)
    nx_result = run_networkx(graph)

    csr_error = max(
        (
            abs(python_result[node] - csr_result[node])
            for node in python_result
        ),
        default=0.0,
    )

    nx_error = max(
        (
            abs(python_result[node] - nx_result[node])
            for node in python_result
        ),
        default=0.0,
    )

    assert csr_error < 1e-10
    assert nx_error < 1e-10

    return csr_error, nx_error


def main():
    cases = [
        (directed, n, p)
        for directed in (False, True)
        for n in (100, 300, 600, 1000)
        for p in (0.01, 0.05, 0.20)
    ]

    print(
        f"{'Graph':<8} {'Nodes':>6} {'Edges':>8} "
        f"{'Python ms':>11} {'CSR ms':>10} "
        f"{'NX ms':>10} {'P/CSR':>8} {'P/NX':>8}"
    )
    print("-" * 85)

    for directed, n, p in cases:
        graph = create_graph(n, p, directed)

        csr_error, nx_error = verify(graph)

        python_ms = benchmark(run_python, graph)
        csr_ms = benchmark(run_csr, graph)
        nx_ms = benchmark(run_networkx, graph)

        python_csr = python_ms / csr_ms
        python_nx = python_ms / nx_ms

        graph_type = "Dir" if directed else "Und"

        print(
            f"{graph_type:<8} {n:>6} "
            f"{graph.number_of_edges():>8} "
            f"{python_ms:>11.3f} "
            f"{csr_ms:>10.3f} "
            f"{nx_ms:>10.3f} "
            f"{python_csr:>8.2f} "
            f"{python_nx:>8.2f}"
        )

    print("\nAll correctness checks passed.")


if __name__ == "__main__":
    main()
