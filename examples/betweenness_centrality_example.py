
import matplotlib.pyplot as plt
import networkx as nx

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import betweenness_centrality


def build_example():
    graph = GraphToolkit()

    edges = [
        # Left cluster
        ("A", "B"),
        ("A", "C"),
        ("B", "C"),
        ("B", "D"),
        ("C", "D"),

        # Bridge between clusters
        ("D", "X"),
        ("X", "Y"),

        # Right cluster
        ("Y", "E"),
        ("E", "F"),
        ("E", "G"),
        ("F", "G"),
        ("F", "H"),
        ("G", "H"),
    ]

    for source, target in edges:
        graph.add_edge(source, target)

    return graph


def main():
    graph = build_example()
    nx_graph = graph.graph

    values = betweenness_centrality(graph)

    expected = nx.betweenness_centrality(nx_graph)

    for node in values:
        assert abs(values[node] - expected[node]) < 1e-10

    positions = nx.spring_layout(nx_graph, seed=42)

    node_colours = [values[node] for node in nx_graph.nodes()]
    node_sizes = [
        500 + 4000 * values[node]
        for node in nx_graph.nodes()
    ]

    fig, axis = plt.subplots(figsize=(11, 8))

    nx.draw_networkx_edges(
        nx_graph,
        positions,
        ax=axis,
        edge_color="grey",
        width=1.5,
    )

    nodes = nx.draw_networkx_nodes(
        nx_graph,
        positions,
        ax=axis,
        node_color=node_colours,
        node_size=node_sizes,
        cmap=plt.cm.plasma,
    )

    nx.draw_networkx_labels(
        nx_graph,
        positions,
        ax=axis,
        font_weight="bold",
    )

    fig.colorbar(
        nodes,
        ax=axis,
        label="Betweenness centrality",
    )

    axis.set_title("Betweenness Centrality")
    axis.axis("off")

    print("\nBetweenness centrality:")

    for node, value in sorted(values.items()):
        print(f"  {node}: {value:.4f}")

    print("\nAll values verified against NetworkX.")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
