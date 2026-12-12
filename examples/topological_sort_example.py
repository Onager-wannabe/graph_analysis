
import networkx as nx
import matplotlib.pyplot as plt

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import topological_sort


def create_graph():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "C")
    graph.add_edge("B", "C")
    graph.add_edge("B", "D")
    graph.add_edge("C", "E")
    graph.add_edge("D", "F")
    graph.add_edge("E", "F")

    return graph


def draw_graph(graph, order):
    nx_graph = nx.DiGraph()

    nx_graph.add_nodes_from(graph.nodes())

    for source, target, _ in graph.edges():
        nx_graph.add_edge(source, target)

    # Give nodes a colour based on their position in the ordering.
    positions_in_order = {
        node: index
        for index, node in enumerate(order)
    }

    node_colours = [
        positions_in_order[node]
        for node in nx_graph.nodes()
    ]

    pos = nx.spring_layout(nx_graph, seed=42)

    plt.figure(figsize=(9, 6))

    nx.draw(
        nx_graph,
        pos,
        node_color=node_colours,
        cmap=plt.cm.viridis,
        node_size=1400,
        font_size=12,
        font_weight="bold",
        arrows=True,
        arrowsize=22,
        edge_color="gray",
        width=1.8
    )

    labels = {
        node: f"{node}\n({positions_in_order[node] + 1})"
        for node in nx_graph.nodes()
    }

    nx.draw_networkx_labels(
        nx_graph,
        pos,
        labels=labels,
        font_size=11,
        font_weight="bold"
    )
    
    plt.title(
        "Topological sorting (Kahn's algorithm)\n"
        + " -> ".join(map(str, order))
    )

    plt.subplots_adjust(
        left=0.08,
        right=0.95,
        top=0.85,
        bottom=0.12
    )

    plt.show()


def main():
    graph = create_graph()

    order = topological_sort(graph)

    print("Topological ordering:")
    print(" -> ".join(map(str, order)))

    draw_graph(graph, order)


if __name__ == "__main__":
    main()
