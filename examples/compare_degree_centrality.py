
import random
import statistics
import time

import networkx as nx

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import degree_centrality


REPETITIONS = 21
SIZES = [100, 300, 600, 1000]
DENSITIES = [0.01, 0.05, 0.20]


def make_random_graph(size, probability, directed, seed):
    rng = random.Random(seed)
    graph = GraphToolkit(directed=directed)

    for node in range(size):
        graph.add_node(node)

    for source in range(size):
        start = 0 if directed else source + 1

        for target in range(start, size):
            if source == target:
                continue

            if rng.random() < probability:
                graph.add_edge(source, target)

    return graph


def measure(function):
    function()

    measurements = []

    for _ in range(REPETITIONS):
        start = time.perf_counter()
        function()
        elapsed = time.perf_counter() - start
        measurements.append(elapsed * 1000)

    return statistics.median(measurements)


def compare_mode(graph, nx_graph, mode):
    our_result = degree_centrality(graph, mode=mode)

    if mode == "total":
        nx_result = nx.degree_centrality(nx_graph)
    elif mode == "in":
        nx_result = nx.in_degree_centrality(nx_graph)
    else:
        nx_result = nx.out_degree_centrality(nx_graph)

    for node in graph.nodes():
        assert abs(our_result[node] - nx_result[node]) < 1e-12, (
            f"Mismatch for {node}: "
            f"{our_result[node]} != {nx_result[node]}"
        )

    our_ms = measure(
        lambda: degree_centrality(graph, mode=mode)
    )

    nx_ms = measure(
        lambda: (
            nx.degree_centrality(nx_graph)
            if mode == "total"
            else nx.in_degree_centrality(nx_graph)
            if mode == "in"
            else nx.out_degree_centrality(nx_graph)
        )
    )

    return our_ms, nx_ms


def benchmark(name, graph):
    nx_graph = nx.DiGraph() if graph.is_directed() else nx.Graph()
    nx_graph.add_nodes_from(graph.nodes())
    nx_graph.add_edges_from(
        (source, target)
        for source, target, _ in graph.edges()
    )

    modes = ["total"]

    if graph.is_directed():
        modes.extend(["in", "out"])

    for mode in modes:
        our_ms, nx_ms = compare_mode(graph, nx_graph, mode)

        print(
            f"{name:<14}"
            f"{mode:<7}"
            f"{graph.number_of_nodes():>7}"
            f"{graph.number_of_edges():>9}"
            f"{our_ms:>12.3f}"
            f"{nx_ms:>11.3f}"
            f"{our_ms / nx_ms:>9.2f}"
        )


def main():
    print(
        f"{'Graph':<14}"
        f"{'Mode':<7}"
        f"{'Nodes':>7}"
        f"{'Edges':>9}"
        f"{'Our ms':>12}"
        f"{'NX ms':>11}"
        f"{'O/NX':>9}"
    )

    print("-" * 69)

    seed = 42

    for directed in (False, True):
        graph_type = "Directed" if directed else "Undirected"

        for size in SIZES:
            for density in DENSITIES:
                graph = make_random_graph(
                    size,
                    density,
                    directed,
                    seed,
                )
                seed += 1

                benchmark(
                    f"{graph_type[:3]} {density:.2f}",
                    graph,
                )

    print("\nAll degree centrality values verified successfully.")


if __name__ == "__main__":
    main()
