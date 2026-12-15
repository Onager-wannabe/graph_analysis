
import time
import statistics
import networkx as nx

from graph_analysis import GraphToolkit

from graph_analysis.algorithms.eigenvector_centrality import (
    _eigenvector_centrality,
)

from graph_analysis.algorithms.eigenvector_centrality_csr import (
    eigenvector_centrality_csr,
)


SIZES = [100, 500, 1000, 2000, 4000]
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


def measure(function):
    times = []

    for _ in range(REPEATS):
        start = time.perf_counter()
        function()
        times.append(
            (time.perf_counter() - start) * 1000
        )

    return statistics.median(times)


def main():
    print("=" * 105)
    print("Eigenvector Centrality: Python vs CSR vs NetworkX")
    print("=" * 105)

    print(
        f"{'N':>6} "
        f"{'Edges':>9} "
        f"{'Density':>8} "
        f"{'Python ms':>12} "
        f"{'CSR ms':>12} "
        f"{'NX ms':>12} "
        f"{'CSR speedup':>13} "
        f"{'CSR error':>12}"
    )

    for n in SIZES:
        for density in DENSITIES:
            graph = make_graph(n, density)

            python_result = _eigenvector_centrality(
                graph,
                max_iter=20000,
                tol=1e-8,
            )[0]

            csr_result = eigenvector_centrality_csr(
                graph,
                max_iter=20000,
                tol=1e-8,
            )

            nx_result = nx.eigenvector_centrality(
                graph.graph,
                max_iter=20000,
                tol=1e-8,
            )

            python_ms = measure(
                lambda: _eigenvector_centrality(
                    graph,
                    max_iter=20000,
                    tol=1e-8,
                )
            )

            csr_ms = measure(
                lambda: eigenvector_centrality_csr(
                    graph,
                    max_iter=20000,
                    tol=1e-8,
                )
            )

            nx_ms = measure(
                lambda: nx.eigenvector_centrality(
                    graph.graph,
                    max_iter=20000,
                    tol=1e-8,
                )
            )

            error = max(
                abs(csr_result[node] - python_result[node])
                for node in graph.nodes()
            )

            speedup = python_ms / csr_ms

            print(
                f"{n:6d} "
                f"{graph.number_of_edges():9d} "
                f"{density:8.2f} "
                f"{python_ms:12.3f} "
                f"{csr_ms:12.3f} "
                f"{nx_ms:12.3f} "
                f"{speedup:12.2f}x "
                f"{error:12.3e}"
            )


if __name__ == "__main__":
    main()
