
import random
import time
from statistics import median

import networkx as nx

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import kruskal, prim


REPETITIONS = 7

SIZES = [100, 300, 600]
DENSITIES = [0.01, 0.05, 0.20]


def create_graph(n, p, seed=42):
    """Create a connected, undirected weighted graph."""

    rng = random.Random(seed)

    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(range(n))

    # Ensure connectivity with a ring.
    for i in range(n):
        nx_graph.add_edge(
            i,
            (i + 1) % n,
            weight=rng.randint(1, 100)
        )

    # Add random edges.
    for i in range(n):
        for j in range(i + 1, n):
            if nx_graph.has_edge(i, j):
                continue

            if rng.random() < p:
                nx_graph.add_edge(
                    i,
                    j,
                    weight=rng.randint(1, 100)
                )

    # Convert to GraphToolkit.
    graph = GraphToolkit(directed=False)

    for node in nx_graph.nodes():
        graph.add_node(node)

    for source, target, attributes in nx_graph.edges(data=True):
        graph.add_edge(
            source,
            target,
            weight=attributes["weight"]
        )

    return graph, nx_graph


def measure(function, repetitions=REPETITIONS):
    """Return median execution time in milliseconds."""

    times = []

    for _ in range(repetitions):
        start = time.perf_counter()
        result = function()
        elapsed = time.perf_counter() - start

        times.append(elapsed * 1000)

    return median(times), result


def networkx_kruskal(graph):
    return nx.minimum_spanning_tree(graph, algorithm="kruskal")


def networkx_prim(graph):
    return nx.minimum_spanning_tree(graph, algorithm="prim")


def total_networkx_weight(tree):
    return sum(
        attributes["weight"]
        for _, _, attributes in tree.edges(data=True)
    )


def run_benchmark():
    print(
        f"{'Nodes':>6} {'Edges':>7} {'p':>6} "
        f"{'Kruskal':>12} {'Prim':>12} "
        f"{'NX Kruskal':>12} {'NX Prim':>12}"
    )

    print("-" * 75)

    for n in SIZES:
        for p in DENSITIES:

            graph, nx_graph = create_graph(
                n,
                p,
                seed=42 + n + int(p * 100)
            )

            # Our implementations.
            k_time, k_result = measure(
                lambda: kruskal(graph)
            )

            p_time, p_result = measure(
                lambda: prim(graph)
            )

            # NetworkX implementations.
            nx_k_time, nx_k_result = measure(
                lambda: networkx_kruskal(nx_graph)
            )

            nx_p_time, nx_p_result = measure(
                lambda: networkx_prim(nx_graph)
            )

            k_edges, k_weight = k_result
            p_edges, p_weight = p_result

            nx_k_weight = total_networkx_weight(nx_k_result)
            nx_p_weight = total_networkx_weight(nx_p_result)

            # Verify correctness.
            assert k_weight == p_weight
            assert k_weight == nx_k_weight
            assert k_weight == nx_p_weight

            assert len(k_edges) == n - 1
            assert len(p_edges) == n - 1

            print(
                f"{n:6d} "
                f"{graph.number_of_edges():7d} "
                f"{p:6.2f} "
                f"{k_time:12.3f} "
                f"{p_time:12.3f} "
                f"{nx_k_time:12.3f} "
                f"{nx_p_time:12.3f}"
            )

    print("\nAll MST weights verified successfully.")


if __name__ == "__main__":
    run_benchmark()
