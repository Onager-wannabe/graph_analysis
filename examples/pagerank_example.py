
import matplotlib.pyplot as plt
import networkx as nx

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import pagerank


def main():
    graph = GraphToolkit(directed=True)

    edges = [
        ("A", "B"),
        ("A", "C"),
        ("B", "C"),
        ("B", "D"),
        ("C", "A"),
        ("D", "C"),
        ("E", "C"),
        ("E", "D"),
        ("F", "E"),
    ]

    for source, target in edges:
        graph.add_edge(source, target)

    # Add a node without outgoing edges.
    graph.add_node("G")

    scores = pagerank(graph)

    print("\nPageRank results")
    print("-" * 35)

    for node, score in sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        print(f"{node:>5}: {score:.6f}")

    print(f"\nSum of PageRank: {sum(scores.values()):.6f}")

    # Use NetworkX for graph layout and drawing.
    nx_graph = graph.graph
    positions = nx.spring_layout(nx_graph, seed=42)

    values = [scores[node] for node in nx_graph.nodes()]
    node_sizes = [1000 + 30000 * scores[node] for node in nx_graph.nodes()]

    fig, ax = plt.subplots(figsize=(10, 7))

    nodes = nx.draw_networkx_nodes(
        nx_graph,
        positions,
        node_size=node_sizes,
        node_color=values,
        cmap=plt.cm.viridis,
        ax=ax,
    )

    nx.draw_networkx_edges(
        nx_graph,
        positions,
        arrows=True,
        arrowsize=20,
        connectionstyle="arc3,rad=0.08",
        ax=ax,
    )

    labels = {
        node: f"{node}\n{scores[node]:.3f}"
        for node in nx_graph.nodes()
    }

    nx.draw_networkx_labels(
        nx_graph,
        positions,
        labels=labels,
        font_size=10,
        ax=ax,
    )

    fig.colorbar(nodes, ax=ax, label="PageRank")
    ax.set_title("PageRank centrality")
    ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
