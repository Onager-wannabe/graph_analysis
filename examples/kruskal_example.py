
import networkx as nx
import matplotlib.pyplot as plt

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import kruskal


def create_graph():
    graph = GraphToolkit(directed=False)

    graph.add_edge("A", "B", weight=4)
    graph.add_edge("A", "C", weight=3)
    graph.add_edge("B", "C", weight=1)
    graph.add_edge("B", "D", weight=2)
    graph.add_edge("C", "D", weight=4)
    graph.add_edge("C", "E", weight=2)
    graph.add_edge("D", "E", weight=3)

    return graph


def draw_graph(graph, mst_edges, total_weight):
    # Convert GraphToolkit to NetworkX for visualisation.
    nx_graph = nx.Graph()

    for node in graph.nodes():
        nx_graph.add_node(node)

    for source, target, attributes in graph.edges():
        nx_graph.add_edge(
            source,
            target,
            weight=attributes.get("weight", 1.0)
        )

    # Extract MST edges.
    mst_graph = nx.Graph()
    mst_graph.add_nodes_from(graph.nodes())
    mst_graph.add_weighted_edges_from(mst_edges)

    # Use the same positions in both plots.
    pos = nx.spring_layout(nx_graph, seed=42)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Original graph.
    nx.draw(
        nx_graph,
        pos,
        ax=axes[0],
        with_labels=True,
        node_color="lightblue",
        node_size=1000,
        font_size=12,
        font_weight="bold"
    )

    nx.draw_networkx_edge_labels(
        nx_graph,
        pos,
        ax=axes[0],
        edge_labels=nx.get_edge_attributes(nx_graph, "weight")
    )

    axes[0].set_title("Original graph")

    # Minimum spanning tree.
    nx.draw(
        mst_graph,
        pos,
        ax=axes[1],
        with_labels=True,
        node_color="lightgreen",
        node_size=1000,
        font_size=12,
        font_weight="bold",
        edge_color="red",
        width=2.5
    )

    nx.draw_networkx_edge_labels(
        mst_graph,
        pos,
        ax=axes[1],
        edge_labels=nx.get_edge_attributes(mst_graph, "weight")
    )

    axes[1].set_title(f"Minimum spanning tree (weight = {total_weight})")

    plt.tight_layout()
    plt.show()


def main():
    graph = create_graph()

    edges, total_weight = kruskal(graph)

    print("Selected MST edges:")
    for source, target, weight in edges:
        print(f"{source} -- {target}: {weight}")

    print(f"\nTotal weight: {total_weight}")

    draw_graph(graph, edges, total_weight)


if __name__ == "__main__":
    main()
