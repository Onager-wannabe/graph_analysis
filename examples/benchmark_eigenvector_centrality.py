
import statistics
import time

import networkx as nx
import pandas as pd

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import eigenvector_centrality


SIZES = [100, 500, 1000, 2000]
DENSITIES = [0.02, 0.10]
REPEATS = 5
SEED = 42

MAX_ITER = 20000
TOL = 1e-8


def build_graph(n, density, seed):
    """
    Generate a connected undirected random graph.
    """

    nx_graph = nx.gnp_random_graph(
        n,
        density,
        seed=seed,
    )

    # Ensure connectivity by connecting components.
    components = list(nx.connected_components(nx_graph))

    for i in range(len(components) - 1):
        u = next(iter(components[i]))
        v = next(iter(components[i + 1]))
        nx_graph.add_edge(u, v)

    graph = GraphToolkit()

    graph.graph.add_nodes_from(nx_graph.nodes(data=True))
    graph.graph.add_edges_from(nx_graph.edges(data=True))

    return graph, nx_graph


def benchmark_function(function, repeats):
    """
    Return median execution time in milliseconds and result.
    """

    times = []
    result = None

    for _ in range(repeats):
        start = time.perf_counter()

        result = function()

        elapsed = time.perf_counter() - start
        times.append(elapsed * 1000)

    return statistics.median(times), result


def compare_results(our_result, nx_result):
    """
    Calculate maximum absolute difference.
    """

    return max(
        abs(our_result[node] - nx_result[node])
        for node in our_result
    )


def main():
    rows = []

    print("=" * 90)
    print("Eigenvector Centrality Benchmark")
    print("=" * 90)

    print(f"Sizes       : {SIZES}")
    print(f"Densities   : {DENSITIES}")
    print(f"Repeats     : {REPEATS}")
    print(f"Max iter    : {MAX_ITER}")
    print(f"Tolerance   : {TOL}")
    print()

    for n in SIZES:
        for density in DENSITIES:

            print(
                f"Testing N={n}, density={density:.2f} ..."
            )

            graph, nx_graph = build_graph(
                n,
                density,
                SEED,
            )

            our_time, our_result = benchmark_function(
                lambda: eigenvector_centrality(
                    graph,
                    max_iter=MAX_ITER,
                    tol=TOL,
                ),
                REPEATS,
            )

            nx_time, nx_result = benchmark_function(
                lambda: nx.eigenvector_centrality(
                    nx_graph,
                    max_iter=MAX_ITER,
                    tol=TOL,
                ),
                REPEATS,
            )

            max_error = compare_results(
                our_result,
                nx_result,
            )

            speedup = nx_time / our_time

            rows.append({
                "Nodes": n,
                "Edges": nx_graph.number_of_edges(),
                "Density": density,
                "Our ms": our_time,
                "NX ms": nx_time,
                "Speedup": speedup,
                "Max error": max_error,
            })

            print(
                f"  Edges       : {nx_graph.number_of_edges()}"
            )
            print(
                f"  Our time    : {our_time:.3f} ms"
            )
            print(
                f"  NetworkX    : {nx_time:.3f} ms"
            )
            print(
                f"  Speedup     : {speedup:.2f}x"
            )
            print(
                f"  Max error   : {max_error:.3e}"
            )
            print()

    df = pd.DataFrame(rows)

    print("=" * 90)
    print("SUMMARY")
    print("=" * 90)

    print(
        df.to_string(
            index=False,
            formatters={
                "Density": "{:.2f}".format,
                "Our ms": "{:.3f}".format,
                "NX ms": "{:.3f}".format,
                "Speedup": "{:.2f}x".format,
                "Max error": "{:.3e}".format,
            },
        )
    )

    output = "results/eigenvector_benchmark.csv"

    df.to_csv(output, index=False)

    print()
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
