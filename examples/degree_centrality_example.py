
import matplotlib.pyplot as plt
import networkx as nx

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import degree_centrality


def build_example():
    graph = GraphToolkit(directed=True)

    edges = [
        ("A", "B"),
        ("A", "C"),
        ("A", "D"),
        ("B", "C"),
        ("C", "A"),
        ("D", "C"),
        ("E", "C"),
        ("F", "C"),
        ("F", "E"),
        ("G", "A"),
        ("G", "B"),
    ]

    for source, target in edges:
        graph.add_edge(source, target)

    return graph


def main():
    graph = build_example()
    nx_graph = graph.graph

    modes = [
        ("total", "Total degree centrality"),
        ("in", "In-degree centrality"),
        ("out", "Out-degree centrality"),
    ]

    positions = nx.spring_layout(nx_graph, seed=42)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for axis, (mode, title) in zip(axes, modes):
        values = degree_centrality(graph, mode=mode)

        node_colours = [values[node] for node in nx_graph.nodes()]
        node_sizes = [
            500 + 1800 * values[node]
            for node in nx_graph.nodes()
        ]

        nx.draw_networkx_edges(
            nx_graph,
            positions,
            ax=axis,
            edge_color="grey",
            arrows=True,
            arrowsize=18,
            connectionstyle="arc3,rad=0.08",
        )

        nodes = nx.draw_networkx_nodes(
            nx_graph,
            positions,
            ax=axis,
            node_color=node_colours,
            node_size=node_sizes,
            cmap=plt.cm.viridis,
            vmin=0,
            vmax=max(max(node_colours), 1.0),
        )

        nx.draw_networkx_labels(
            nx_graph,
            positions,
            ax=axis,
            font_weight="bold",
        )

        axis.set_title(title)
        axis.axis("off")

        fig.colorbar(
            nodes,
            ax=axis,
            shrink=0.75,
            label="Centrality",
        )

        print(f"\n{title}")
        for node, value in sorted(values.items()):
            print(f"  {node}: {value:.3f}")

    fig.suptitle("Degree Centrality Comparison", fontsize=16)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
