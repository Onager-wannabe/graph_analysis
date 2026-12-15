import statistics
import time

import networkx as nx

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.label_propagation import label_propagation


def create_graph(n, p_in=0.05, p_out=0.002, seed=42):
    graph = nx.random_partition_graph(
        [n // 2, n - n // 2],
        p_in,
        p_out,
        seed=seed,
    )

    toolkit = GraphToolkit()

    for node in graph.nodes():
        toolkit.add_node(node)

    for u, v in graph.edges():
        toolkit.add_edge(u, v)

    return toolkit


def benchmark(function, repetitions=5):
    times = []
    result = None

    for _ in range(repetitions):
        start = time.perf_counter()
        result = function()
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)

    return statistics.median(times), result


def main():
    print(
        f"{'Nodes':>6} {'Edges':>8} "
        f"{'Our ms':>12} {'NX ms':>12} "
        f"{'Our Q':>10} {'NX Q':>10} {'Speedup':>10}"
    )
    print("-" * 80)

    for n in (100, 300, 600, 1000):
        toolkit = create_graph(n)
        graph = toolkit.graph

        our_time, our_communities = benchmark(
            lambda: label_propagation(toolkit, seed=42)
        )

        nx_time, nx_communities = benchmark(
            lambda: list(
                nx.community.asyn_lpa_communities(
                    graph,
                    weight="weight",
                    seed=42,
                )
            )
        )

        our_q = nx.community.modularity(graph, our_communities)
        nx_q = nx.community.modularity(graph, nx_communities)

        speedup = nx_time / our_time

        print(
            f"{n:6d} {graph.number_of_edges():8d} "
            f"{our_time:12.3f} {nx_time:12.3f} "
            f"{our_q:10.4f} {nx_q:10.4f} "
            f"{speedup:9.2f}x"
        )


if __name__ == "__main__":
    main()
