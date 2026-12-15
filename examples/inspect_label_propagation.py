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


def main():
    print(f"{'Nodes':>6} {'Edges':>8} {'Iterations':>12} {'Converged':>12}")
    print("-" * 45)

    for n in (100, 300, 600, 1000):
        graph = create_graph(n)

        _, info = label_propagation(
            graph,
            seed=42,
            return_info=True,
        )

        print(
            f"{n:6d} "
            f"{graph.number_of_edges():8d} "
            f"{info['iterations']:12d} "
            f"{str(info['converged']):>12}"
        )


if __name__ == "__main__":
    main()
