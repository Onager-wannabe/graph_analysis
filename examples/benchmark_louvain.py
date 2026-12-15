import statistics
import time

import networkx as nx

from graph_analysis import GraphToolkit
from graph_analysis.algorithms.community import louvain_communities


def create_graph(n, p_in=0.05, p_out=0.002, seed=42):
    sizes = [n // 2, n - n // 2]

    nx_graph = nx.random_partition_graph(
        sizes,
        p_in,
        p_out,
        seed=seed,
    )

    graph = GraphToolkit()

    for node in nx_graph.nodes():
        graph.add_node(node)

    for u, v in nx_graph.edges():
        graph.add_edge(u, v)

    return graph


def benchmark(function, repetitions=5):
    timings = []

    for _ in range(repetitions):
        start = time.perf_counter()
        communities = function()
        elapsed = time.perf_counter() - start

        timings.append(elapsed * 1000)

    return statistics.median(timings), communities


def main():
    sizes = [100, 300, 600, 1000]

    print(
        f"{'Nodes':>6} {'Edges':>8} "
        f"{'Our ms':>12} {'NX ms':>12} "
        f"{'Our Q':>10} {'NX Q':>10} {'Speedup':>10}"
    )
    print("-" * 82)

    for n in sizes:
        graph = create_graph(n)

        our_time, our_communities = benchmark(
            lambda: louvain_communities(graph)
        )

        nx_time, nx_communities = benchmark(
            lambda: nx.community.louvain_communities(
                graph.graph,
                seed=42,
            )
        )

        our_q = nx.community.modularity(
            graph.graph,
            our_communities,
        )

        nx_q = nx.community.modularity(
            graph.graph,
            nx_communities,
        )

        speedup = nx_time / our_time

        print(
            f"{n:6d} "
            f"{graph.number_of_edges():8d} "
            f"{our_time:12.3f} "
            f"{nx_time:12.3f} "
            f"{our_q:10.4f} "
            f"{nx_q:10.4f} "
            f"{speedup:9.2f}x"
        )


if __name__ == "__main__":
    main()
