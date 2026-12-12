
import random
import time
from statistics import median

import networkx as nx

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import (
    topological_sort,
    topological_sort_dfs,
)


REPETITIONS = 21
SIZES = [100, 300, 600, 1000]
DENSITIES = [0.01, 0.05, 0.20]


def create_dag(n, p, seed=42):
    """Create a random DAG with edges only from lower to higher nodes."""

    rng = random.Random(seed)

    nx_graph = nx.DiGraph()
    nx_graph.add_nodes_from(range(n))

    for source in range(n):
        for target in range(source + 1, n):
            if rng.random() < p:
                nx_graph.add_edge(source, target)

    graph = GraphToolkit(directed=True)

    for node in nx_graph.nodes():
        graph.add_node(node)

    for source, target in nx_graph.edges():
        graph.add_edge(source, target)

    return graph, nx_graph


def create_chain(n):
    """Create a DAG consisting of one long chain."""

    nx_graph = nx.DiGraph()
    nx_graph.add_nodes_from(range(n))

    for i in range(n - 1):
        nx_graph.add_edge(i, i + 1)

    graph = GraphToolkit(directed=True)

    for node in nx_graph.nodes():
        graph.add_node(node)

    for source, target in nx_graph.edges():
        graph.add_edge(source, target)

    return graph, nx_graph


def measure(function, repetitions=REPETITIONS):
    """Return median execution time in milliseconds."""

    # Warm-up run.
    function()

    times = []

    for _ in range(repetitions):
        start = time.perf_counter()
        result = function()
        elapsed = time.perf_counter() - start

        times.append(elapsed * 1000)

    return median(times), result


def validate_order(graph, order):
    """Verify that the returned order is topologically valid."""

    if len(order) != graph.number_of_nodes():
        return False

    positions = {
        node: index
        for index, node in enumerate(order)
    }

    return all(
        positions[source] < positions[target]
        for source, target, _ in graph.edges()
    )


def benchmark_case(name, graph, nx_graph):
    kahn_time, kahn_order = measure(
        lambda: topological_sort(graph)
    )

    dfs_time, dfs_order = measure(
        lambda: topological_sort_dfs(graph)
    )

    nx_time, nx_order = measure(
        lambda: list(nx.topological_sort(nx_graph))
    )

    assert validate_order(graph, kahn_order)
    assert validate_order(graph, dfs_order)
    assert validate_order(graph, nx_order)

    return (
        kahn_time,
        dfs_time,
        nx_time,
    )


def run_benchmark():
    print(
        f"{'Graph':<12} {'Nodes':>6} {'Edges':>7} "
        f"{'Kahn ms':>12} {'DFS ms':>12} {'NX ms':>12} "
        f"{'K/D':>8} {'K/NX':>8}"
    )

    print("-" * 91)

    cases = []

    # Random sparse and dense DAGs.
    for n in SIZES:
        for p in DENSITIES:
            graph, nx_graph = create_dag(
                n,
                p,
                seed=42 + n + int(p * 100)
            )

            cases.append(
                (f"Random {p:.2f}", graph, nx_graph)
            )

    # Long chains.
    for n in SIZES:
        graph, nx_graph = create_chain(n)

        cases.append(
            ("Chain", graph, nx_graph)
        )

    for name, graph, nx_graph in cases:
        kahn, dfs, nx_time = benchmark_case(
            name,
            graph,
            nx_graph
        )

        kd_ratio = kahn / dfs if dfs else 0
        kn_ratio = kahn / nx_time if nx_time else 0

        print(
            f"{name:<12} "
            f"{graph.number_of_nodes():6d} "
            f"{graph.number_of_edges():7d} "
            f"{kahn:12.3f} "
            f"{dfs:12.3f} "
            f"{nx_time:12.3f} "
            f"{kd_ratio:8.2f} "
            f"{kn_ratio:8.2f}"
        )

    print("\nAll topological orderings verified successfully.")


if __name__ == "__main__":
    run_benchmark()
