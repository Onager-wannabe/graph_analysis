
import random
import statistics
import time

import networkx as nx

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import pagerank


SIZES = [100, 300, 600, 1000]
DENSITIES = [0.01, 0.05, 0.20]
REPEATS = 5


def create_graph(n, probability, directed, seed):
    rng = random.Random(seed)
    graph = GraphToolkit(directed=directed)

    for node in range(n):
        graph.add_node(node)

    if directed:
        for source in range(n):
            for target in range(n):
                if source != target and rng.random() < probability:
                    graph.add_edge(source, target)
    else:
        for source in range(n):
            for target in range(source + 1, n):
                if rng.random() < probability:
                    graph.add_edge(source, target)

    return graph


def measure(function, repeats=REPEATS):
    times = []

    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    return result, statistics.median(times) * 1000


def benchmark():
    print(
        f"{'Graph':<8} {'N':>5} {'Edges':>7} "
        f"{'Iter':>5} {'Our ms':>12} "
        f"{'NX ms':>12} {'O/NX':>8}"
    )
    print("-" * 60)

    for directed in [False, True]:
        graph_type = "Dir" if directed else "Und"

        for n in SIZES:
            for probability in DENSITIES:
                graph = create_graph(
                    n,
                    probability,
                    directed,
                    seed=42,
                )

                our_output, our_ms = measure(
                    lambda: pagerank(graph, return_info=True)
                )

                our_result, info = our_output

                nx_result, nx_ms = measure(
                    lambda: nx.pagerank(graph.graph)
                )

                # Verify numerical agreement.
                max_error = max(
                    abs(our_result[node] - nx_result[node])
                    for node in our_result
                )

                assert max_error < 1e-8, (
                    f"Mismatch: {graph_type}, n={n}, "
                    f"p={probability}, error={max_error}"
                )
                
                ratio = our_ms / nx_ms

                print(
                    f"{graph_type:<8} {n:>5} "
                    f"{graph.number_of_edges():>7} "
                    f"{info['iterations']:>5} "
                    f"{our_ms:>12.3f} "
                    f"{nx_ms:>12.3f} "
                    f"{ratio:>8.2f}"
                ) 

if __name__ == "__main__":
    import pytest
    benchmark()
