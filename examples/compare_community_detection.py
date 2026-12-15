import statistics
import time

import networkx as nx

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.community import louvain_communities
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
        times.append((time.perf_counter() - start) * 1000)

    return statistics.median(times), result


def main():
    print(
        f"{'Nodes':>6} {'Edges':>8} "
        f"{'Louvain ms':>12} {'LPA ms':>12} "
        f"{'Louvain Q':>12} {'LPA Q':>12} "
        f"{'LPA/Louvain':>13}"
    )
    print("-" * 85)

    for n in (100, 300, 600, 1000, 2000):
        toolkit = create_graph(n)
        graph = toolkit.graph

        louvain_time, louvain_result = benchmark(
            lambda: louvain_communities(toolkit)
        )

        lpa_time, lpa_result = benchmark(
            lambda: label_propagation(toolkit, seed=42)
        )

        louvain_q = nx.community.modularity(graph, louvain_result)
        lpa_q = nx.community.modularity(graph, lpa_result)

        ratio = louvain_time / lpa_time

        print(
            f"{n:6d} {graph.number_of_edges():8d} "
            f"{louvain_time:12.3f} {lpa_time:12.3f} "
            f"{louvain_q:12.4f} {lpa_q:12.4f} "
            f"{ratio:12.2f}x"
        )


if __name__ == "__main__":
    main()
