
import random
import statistics
import time

import networkx as nx

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import articulation_points_and_bridges


REPETITIONS = 21
SIZES = [100, 300, 600, 1000]
DENSITIES = [0.01, 0.05, 0.20]


def make_random_graph(size, probability, seed):
    rng = random.Random(seed)
    graph = GraphToolkit(directed=False)

    for node in range(size):
        graph.add_node(node)

    for source in range(size):
        for target in range(source + 1, size):
            if rng.random() < probability:
                graph.add_edge(source, target)

    return graph


def make_chain(size):
    graph = GraphToolkit(directed=False)

    for node in range(size):
        graph.add_node(node)

    for node in range(size - 1):
        graph.add_edge(node, node + 1)

    return graph


def normalise_bridges(bridges):
    return {frozenset(edge) for edge in bridges}


def measure(function):
    function()  # Warm-up

    measurements = []

    for _ in range(REPETITIONS):
        start = time.perf_counter()
        function()
        elapsed = time.perf_counter() - start
        measurements.append(elapsed * 1000)

    return statistics.median(measurements)


def benchmark(name, graph):
    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(graph.nodes())
    nx_graph.add_edges_from(
        (source, target)
        for source, target, _ in graph.edges()
    )

    # Verify both implementations.
    our_points, our_bridges = (
        articulation_points_and_bridges(graph)
    )

    nx_points = set(nx.articulation_points(nx_graph))
    nx_bridges = list(nx.bridges(nx_graph))

    assert our_points == nx_points
    assert normalise_bridges(our_bridges) == (
        normalise_bridges(nx_bridges)
    )

    # Our implementation: both results in one DFS.
    our_ms = measure(
        lambda: articulation_points_and_bridges(graph)
    )

    # NetworkX: two separate algorithms.
    def networkx_analysis():
        points = list(nx.articulation_points(nx_graph))
        bridges = list(nx.bridges(nx_graph))
        return points, bridges

    nx_ms = measure(networkx_analysis)

    print(
        f"{name:<14}"
        f"{graph.number_of_nodes():>7}"
        f"{graph.number_of_edges():>9}"
        f"{len(our_points):>9}"
        f"{len(our_bridges):>9}"
        f"{our_ms:>13.3f}"
        f"{nx_ms:>11.3f}"
        f"{our_ms / nx_ms:>9.2f}"
    )


def main():
    print(
        f"{'Graph':<14}"
        f"{'Nodes':>7}"
        f"{'Edges':>9}"
        f"{'Points':>9}"
        f"{'Bridges':>9}"
        f"{'Our ms':>13}"
        f"{'NX ms':>11}"
        f"{'O/NX':>9}"
    )

    print("-" * 91)

    seed = 42

    for size in SIZES:
        for density in DENSITIES:
            graph = make_random_graph(size, density, seed)
            seed += 1
            benchmark(f"Random {density:.2f}", graph)

    for size in SIZES:
        benchmark("Chain", make_chain(size))

    print("\nAll connectivity results verified successfully.")


if __name__ == "__main__":
    main()
