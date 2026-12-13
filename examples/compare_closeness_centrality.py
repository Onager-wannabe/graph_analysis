import statistics
import time

import networkx as nx

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import closeness_centrality


SIZES = [100, 300, 600, 1000]
DENSITIES = [0.01, 0.05, 0.20]
REPEATS = 3


def build_graph(n, density, directed, seed):
    nx_graph = nx.gnp_random_graph(
        n,
        density,
        directed=directed,
        seed=seed,
    )

    graph = GraphToolkit(directed=directed)

    for node in nx_graph.nodes():
        graph.add_node(node)

    for source, target in nx_graph.edges():
        graph.add_edge(source, target)

    return graph, nx_graph


def measure(function):
    times = []

    for _ in range(REPEATS):
        start = time.perf_counter()
        function()
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)

    return statistics.median(times)


def compare(graph, nx_graph, mode):
    if graph.is_directed():
        our_result = closeness_centrality(
            graph,
            direction=mode,
        )

        reference_graph = (
            nx_graph
            if mode == "in"
            else nx_graph.reverse(copy=False)
        )

        nx_function = lambda: nx.closeness_centrality(
            reference_graph,
            wf_improved=True,
        )
    else:
        our_result = closeness_centrality(graph)

        nx_function = lambda: nx.closeness_centrality(
            nx_graph,
            wf_improved=True,
        )

    expected = nx_function()

    for node in our_result:
        assert abs(our_result[node] - expected[node]) < 1e-10, (
            f"Mismatch at node {node}: "
            f"{our_result[node]} != {expected[node]}"
        )

    our_ms = measure(
        lambda: closeness_centrality(
            graph,
            direction=mode if graph.is_directed() else "in",
        )
    )

    nx_ms = measure(nx_function)

    return our_ms, nx_ms


def main():
    print(
        f"{'Graph':<12} {'Mode':<6} {'Nodes':>6} "
        f"{'Edges':>8} {'Our ms':>11} {'NX ms':>10} {'O/NX':>9}"
    )
    print("-" * 75)

    for directed in [False, True]:
        graph_type = "Dir" if directed else "Und"

        modes = ["in", "out"] if directed else ["total"]

        for n in SIZES:
            for density in DENSITIES:
                graph, nx_graph = build_graph(
                    n,
                    density,
                    directed,
                    seed=n + int(density * 1000),
                )

                for mode in modes:
                    our_ms, nx_ms = compare(
                        graph,
                        nx_graph,
                        mode,
                    )

                    ratio = our_ms / nx_ms if nx_ms else float("inf")

                    print(
                        f"{graph_type + ' ' + str(density):<12} "
                        f"{mode:<6} {n:>6} "
                        f"{graph.number_of_edges():>8} "
                        f"{our_ms:>11.3f} "
                        f"{nx_ms:>10.3f} "
                        f"{ratio:>9.2f}"
                    )

    print("\nAll closeness centrality values verified successfully.")


if __name__ == "__main__":
    main()
