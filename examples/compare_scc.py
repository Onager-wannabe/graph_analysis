
import random
import statistics
import time

import networkx as nx

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import (
    strongly_connected_components,
    tarjan,
)


REPETITIONS = 21
SIZES = [100, 300, 600, 1000]
DENSITIES = [0.01, 0.05, 0.20]


def make_random_graph(size, probability, seed):
    """Create a directed random graph, including isolated nodes."""
    rng = random.Random(seed)
    graph = GraphToolkit(directed=True)

    for node in range(size):
        graph.add_node(node)

    for source in range(size):
        for target in range(size):
            if source != target and rng.random() < probability:
                graph.add_edge(source, target)

    return graph


def make_chain(size):
    """Create a directed chain: 0 -> 1 -> ... -> size-1."""
    graph = GraphToolkit(directed=True)

    for node in range(size):
        graph.add_node(node)

    for node in range(size - 1):
        graph.add_edge(node, node + 1)

    return graph


def normalise(components):
    """Make SCC results independent of component ordering."""
    return {frozenset(component) for component in components}


def measure(function, graph):
    """Return median execution time in milliseconds."""
    function(graph)  # Warm-up

    measurements = []

    for _ in range(REPETITIONS):
        start = time.perf_counter()
        function(graph)
        elapsed = time.perf_counter() - start
        measurements.append(elapsed * 1000)

    return statistics.median(measurements)


def benchmark(name, graph):
    nx_graph = nx.DiGraph()
    nx_graph.add_nodes_from(graph.nodes())
    nx_graph.add_edges_from(
        (source, target)
        for source, target, _ in graph.edges()
    )

    # Verify that all implementations produce the same SCCs.
    kosaraju_result = strongly_connected_components(graph)
    tarjan_result = tarjan(graph)
    networkx_result = list(nx.strongly_connected_components(nx_graph))

    expected = normalise(networkx_result)

    assert normalise(kosaraju_result) == expected
    assert normalise(tarjan_result) == expected

    # Measure execution time.
    kosaraju_ms = measure(strongly_connected_components, graph)
    tarjan_ms = measure(tarjan, graph)
    networkx_ms = measure(
        lambda _: list(nx.strongly_connected_components(nx_graph)),
        graph,
    )

    print(
        f"{name:<14}"
        f"{graph.number_of_nodes():>7}"
        f"{graph.number_of_edges():>9}"
        f"{len(expected):>9}"
        f"{kosaraju_ms:>13.3f}"
        f"{tarjan_ms:>12.3f}"
        f"{networkx_ms:>11.3f}"
        f"{kosaraju_ms / tarjan_ms:>9.2f}"
        f"{kosaraju_ms / networkx_ms:>9.2f}"
    )


def main():
    print(
        f"{'Graph':<14}"
        f"{'Nodes':>7}"
        f"{'Edges':>9}"
        f"{'SCCs':>9}"
        f"{'Kosaraju ms':>13}"
        f"{'Tarjan ms':>12}"
        f"{'NX ms':>11}"
        f"{'K/T':>9}"
        f"{'K/NX':>9}"
    )

    print("-" * 99)

    seed = 42

    for size in SIZES:
        for density in DENSITIES:
            graph = make_random_graph(size, density, seed)
            seed += 1

            benchmark(
                f"Random {density:.2f}",
                graph,
            )

    for size in SIZES:
        graph = make_chain(size)
        benchmark("Chain", graph)

    print("\nAll SCC results verified successfully.")


if __name__ == "__main__":
    main()
