
from statistics import mean, pstdev
from time import perf_counter

import networkx as nx

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.label_propagation import label_propagation


def create_graph(n: int, graph_seed: int = 42) -> GraphToolkit:
    """Create a graph with two planted communities."""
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


def evaluate_partition(nx_graph, communities):
    return nx.community.modularity(nx_graph, communities)


def analyse_algorithm(name, graph, seeds, algorithm):
    modularities = []
    community_counts = []
    iterations = []
    timings = []

    for seed in seeds:
        start = perf_counter()

        communities, info = algorithm(
            graph,
            seed=seed,
            return_info=True,
        )

        elapsed = (perf_counter() - start) * 1000

        modularity = evaluate_partition(graph.graph, communities)

        modularities.append(modularity)
        community_counts.append(len(communities))
        iterations.append(info["iterations"])
        timings.append(elapsed)

    print(f"\n{name}")
    print("-" * 65)
    print(f"Modularity mean : {mean(modularities):.5f}")
    print(f"Modularity std  : {pstdev(modularities):.5f}")
    print(f"Modularity min  : {min(modularities):.5f}")
    print(f"Modularity max  : {max(modularities):.5f}")
    print(f"Communities avg : {mean(community_counts):.2f}")
    print(f"Iterations avg  : {mean(iterations):.2f}")
    print(f"Time mean       : {mean(timings):.3f} ms")
    print(f"Time std        : {pstdev(timings):.3f} ms")


def main():
    sizes = [100, 300, 600, 1000]
    seeds = list(range(20))

    for n in sizes:
        graph = create_graph(n)

        print("\n" + "=" * 65)
        print(f"Graph: {n} nodes, {graph.number_of_edges()} edges")
        print(f"Runs: {len(seeds)}")

        analyse_algorithm(
            "Our Label Propagation",
            graph,
            seeds,
            label_propagation,
        )

        analyse_algorithm(
            "NetworkX Label Propagation",
            graph,
            seeds,
            lambda g, seed, return_info: (
                list(nx.community.asyn_lpa_communities(
                    g.graph,
                    weight="weight",
                    seed=seed,
                )),
                {"iterations": 0, "converged": True},
            ),
        )


if __name__ == "__main__":
    main()
