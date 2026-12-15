
import time
import statistics
import networkx as nx

from graph_analysis import GraphToolkit
from graph_analysis.algorithms.eigenvector_centrality import (
    _eigenvector_centrality,
)


SIZES = [100, 500, 1000, 2000]
DENSITIES = [0.02, 0.10]
REPEATS = 5


def make_graph(n, density, seed=42):
    nx_graph = nx.erdos_renyi_graph(
        n,
        density,
        seed=seed,
    )

    components = list(nx.connected_components(nx_graph))

    for first, second in zip(components, components[1:]):
        nx_graph.add_edge(
            next(iter(first)),
            next(iter(second)),
        )

    graph = GraphToolkit()

    for node in nx_graph.nodes():
        graph.add_node(node)

    for u, v in nx_graph.edges():
        graph.add_edge(u, v)

    return graph


def benchmark(graph):
    times = []
    iterations = []

    for _ in range(REPEATS):
        start = time.perf_counter()

        _, count = _eigenvector_centrality(
            graph,
            max_iter=20000,
            tol=1e-8,
        )

        elapsed = time.perf_counter() - start

        times.append(elapsed * 1000)
        iterations.append(count)

    return (
        statistics.median(times),
        statistics.median(iterations),
    )


def main():
    print("=" * 90)
    print("Eigenvector Centrality - Iteration Benchmark")
    print("=" * 90)

    print(
        f"{'Nodes':>6} "
        f"{'Edges':>8} "
        f"{'Density':>8} "
        f"{'Time ms':>12} "
        f"{'Iterations':>12}"
    )

    for n in SIZES:
        for density in DENSITIES:
            graph = make_graph(n, density)

            elapsed, iterations = benchmark(graph)

            print(
                f"{n:6d} "
                f"{graph.number_of_edges():8d} "
                f"{density:8.2f} "
                f"{elapsed:12.3f} "
                f"{iterations:12.0f}"
            )


if __name__ == "__main__":
    main()
