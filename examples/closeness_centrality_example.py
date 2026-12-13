import matplotlib.pyplot as plt
import networkx as nx

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import closeness_centrality


def build_example():
    graph = GraphToolkit()

    edges = [
        ("A", "B"),
        ("A", "C"),
        ("B", "C"),
        ("B", "D"),
        ("C", "D"),
        ("C", "E"),
        ("D", "E"),
        ("D", "F"),
        ("E", "F"),
        ("F", "G"),
        ("G", "H"),
        ("X", "Y"),
    ]

    for source, target in edges:
        graph.add_edge(source, target)

    # An isolated node demonstrates the effect of disconnection.
    graph.add_node("Z")

    return graph


def main():
    graph = build_example()
    nx_graph = graph.graph

    values = closeness_centrality(graph, wf_improved=True)
    expected = nx.closeness_centrality(
        nx_graph,
        wf_improved=True,
    )

    # Verify our values against NetworkX.
    for node in values:
        assert abs(values[node] - expected[node]) < 1e-10

    positions = nx.spring_layout(nx_graph, seed=42)

    node_colours = [values[node] for node in nx_graph.nodes()]
    node_sizes = [
        500 + 2500 * values[node]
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
        cmap=plt.cm.viridis,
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
        label="Closeness centrality",
        shrink=0.8,
    )

    axis.set_title("Closeness Centrality")
    axis.axis("off")

    print("\nCloseness centrality:")
    for node, value in sorted(values.items()):
        print(f"  {node}: {value:.4f}")

    print("\nAll values verified against NetworkX.")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
