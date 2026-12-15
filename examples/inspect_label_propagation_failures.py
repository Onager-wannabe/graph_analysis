
import networkx as nx

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.label_propagation import label_propagation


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


def inspect(n):
    graph = create_graph(n)

    print(f"\nGraph: {n} nodes, {graph.number_of_edges()} edges")
    print("-" * 85)
    print(
        f"{'Seed':>5} {'Q':>10} {'Communities':>12} "
        f"{'Largest':>10} {'Iterations':>12} {'Converged':>11}"
    )

    for seed in range(20):
        communities, info = label_propagation(
            graph,
            seed=seed,
            return_info=True,
        )

        q = nx.community.modularity(graph.graph, communities)

        sizes = sorted(
            (len(c) for c in communities),
            reverse=True,
        )

        largest = sizes[0] if sizes else 0

        print(
            f"{seed:5d} {q:10.5f} {len(communities):12d} "
            f"{largest:10d} {info['iterations']:12d} "
            f"{str(info['converged']):>11}"
        )


def main():
    inspect(600)
    inspect(1000)


if __name__ == "__main__":
    main()
