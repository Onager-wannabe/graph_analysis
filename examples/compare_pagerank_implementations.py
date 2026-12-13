
import random
import time
import statistics

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.pagerank import pagerank
from graph_analysis.algorithms.pagerank_csr import pagerank_csr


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


def benchmark(function, graph, repeats=7):
    # Warm-up
    function(graph)

    measurements = []

    for _ in range(repeats):
        start = time.perf_counter()
        function(graph)
        measurements.append(
            (time.perf_counter() - start) * 1000
        )

    return statistics.median(measurements)


def compare(graph):
    python_result, python_info = pagerank(
        graph,
        return_info=True,
    )

    csr_result, csr_info = pagerank_csr(
        graph,
        return_info=True,
    )

    max_error = max(
        (
            abs(python_result[node] - csr_result[node])
            for node in python_result
        ),
        default=0.0,
    )

    python_sum = sum(python_result.values())
    csr_sum = sum(csr_result.values())

    print(f"Python iterations : {python_info['iterations']}")
    print(f"CSR iterations    : {csr_info['iterations']}")
    print(f"Maximum difference: {max_error:.12e}")
    print(f"Python rank sum   : {python_sum:.12f}")
    print(f"CSR rank sum      : {csr_sum:.12f}")

    assert max_error < 1e-10
    assert abs(python_sum - 1.0) < 1e-10
    assert abs(csr_sum - 1.0) < 1e-10


def main():
    cases = [
        (False, 100, 0.01),
        (False, 300, 0.05),
        (False, 1000, 0.20),
        (True, 100, 0.01),
        (True, 300, 0.05),
        (True, 1000, 0.20),
    ]

    print("PageRank correctness comparison")
    print("=" * 60)

    for directed, n, p in cases:
        print(
            f"\n{'Directed' if directed else 'Undirected'} "
            f"N={n}, p={p}"
        )

        graph = create_graph(n, p, directed)
        compare(graph)

    print("\nAll comparisons passed.")


if __name__ == "__main__":
    main()
