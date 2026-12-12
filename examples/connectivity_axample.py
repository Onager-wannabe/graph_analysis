
import networkx as nx
import matplotlib.pyplot as plt

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import articulation_points_and_bridges


def build_example():
    graph = GraphToolkit(directed=False)

    edges = [
        # First cycle
        ("A", "B"),
        ("B", "C"),
        ("C", "D"),
        ("D", "A"),

        # Connection to a second cycle
        ("C", "E"),

        # Second cycle
        ("E", "F"),
        ("F", "G"),
        ("G", "H"),
        ("H", "E"),

        # Tail
        ("G", "I"),
        ("I", "J"),
    ]

    for source, target in edges:
        graph.add_edge(source, target)

    return graph


def main():
    graph = build_example()

    points, bridges = articulation_points_and_bridges(graph)

    # Convert bridge tuples to unordered edge keys.
    bridge_set = {
        frozenset(edge)
        for edge in bridges
    }

    nx_graph = graph.graph
    positions = nx.spring_layout(nx_graph, seed=42)

    node_colours = [
        "orange" if node in points else "skyblue"
        for node in nx_graph.nodes()
    ]

    edge_colours = [
        "red" if frozenset(edge) in bridge_set else "grey"
        for edge in nx_graph.edges()
    ]

    edge_widths = [
        3.0 if frozenset(edge) in bridge_set else 1.2
        for edge in nx_graph.edges()
    ]

    plt.figure(figsize=(11, 7))

    nx.draw_networkx_nodes(
        nx_graph,
        positions,
        node_color=node_colours,
        node_size=900,
    )

    nx.draw_networkx_edges(
        nx_graph,
        positions,
        edge_color=edge_colours,
        width=edge_widths,
    )

    nx.draw_networkx_labels(
        nx_graph,
        positions,
        font_size=12,
        font_weight="bold",
    )

    plt.title("Articulation Points and Bridges")
    plt.axis("off")

    # Legend
    from matplotlib.lines import Line2D

    legend = [
        Line2D(
            [0], [0],
            marker="o",
            color="w",
            markerfacecolor="orange",
            markersize=12,
            label="Articulation point",
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="w",
            markerfacecolor="skyblue",
            markersize=12,
            label="Ordinary node",
        ),
        Line2D(
            [0], [0],
            color="red",
            linewidth=3,
            label="Bridge",
        ),
        Line2D(
            [0], [0],
            color="grey",
            linewidth=1.2,
            label="Ordinary edge",
        ),
    ]

    plt.legend(handles=legend, loc="best")
    plt.tight_layout()
    plt.show()

    print("Articulation points:", sorted(points))
    print("Bridges:", sorted(
        (tuple(sorted(edge)) for edge in bridges)
    ))


if __name__ == "__main__":
    main()
