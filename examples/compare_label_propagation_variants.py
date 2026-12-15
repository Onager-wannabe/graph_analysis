
import statistics
import time

import networkx as nx

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.label_propagation import label_propagation
from graph_analysis.algorithms.label_propagation_variants import (
    label_propagation_synchronous,
)


def create_graph(n, graph_seed=42):
    sizes = [n // 2, n - n // 2]

    nx_graph = nx.random_partition_graph(
        sizes,
        p_in=0.10,
        p_out=0.01,
        seed=graph_seed,
    )

    graph = GraphToolkit()

    for node in nx_graph.nodes:
        graph.add_node(node)

    for u, v in nx_graph.edges:
        graph.add_edge(u, v)

    return graph


def evaluate(name, algorithm, graph, seeds):
    modularities = []
    community_counts = []
    iterations = []
    failures = 0
    times = []

    for seed in seeds:
        start = time.perf_counter()

        communities, info = algorithm(
            graph,
            seed=seed,
            max_iter=100,
            return_info=True,
        )

        elapsed = (time.perf_counter() - start) * 1000

        q = nx.community.modularity(graph.graph, communities)

        modularities.append(q)
        community_counts.append(len(communities))
        iterations.append(info["iterations"])
        failures += not info["converged"]
        times.append(elapsed)

    print(f"\n{name}")
    print("-" * 60)
    print(f"Modularity mean : {statistics.mean(modularities):.5f}")
    print(f"Modularity std  : {statistics.pstdev(modularities):.5f}")
    print(f"Modularity min  : {min(modularities):.5f}")
    print(f"Modularity max  : {max(modularities):.5f}")
    print(f"Communities avg : {statistics.mean(community_counts):.2f}")
    print(f"Iterations avg  : {statistics.mean(iterations):.2f}")
    print(f"Non-converged   : {failures}")
    print(f"Time mean       : {statistics.mean(times):.3f} ms")


def main():
    seeds = range(20)

    for n in (600, 1000):
        graph = create_graph(n)

        print("\n" + "=" * 65)
        print(f"Graph: {n} nodes, {graph.number_of_edges()} edges")

        evaluate(
            "Asynchronous LPA",
            label_propagation,
            graph,
            seeds,
        )

        evaluate(
            "Synchronous LPA",
            label_propagation_synchronous,
            graph,
            seeds,
        )


if __name__ == "__main__":
    main()
