
import networkx as nx
import matplotlib.pyplot as plt

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import strongly_connected_components
from graph_analysis.algorithms import tarjan

def normalise(components):
    return {frozenset(component) for component in components}
    
def main():
    graph = GraphToolkit(directed=True)

    edges = [
        ("A", "B"),
        ("B", "C"),
        ("C", "A"),
        ("B", "D"),
        ("D", "E"),
        ("E", "F"),
        ("F", "D"),
        ("F", "G"),
        ("G", "H"),
        ("H", "G"),
        ("H", "I"),
    ]

    for source, target in edges:
        graph.add_edge(source, target)

    components = strongly_connected_components(graph)
    tarjan_components = tarjan(graph)

    assert normalise(components) == normalise(tarjan_components)

    # Map each node to its component number.
    component_of = {
        node: index
        for index, component in enumerate(components)
        for node in component
    }

    # Use NetworkX only for visualisation.
    nx_graph = graph.graph

    positions = nx.spring_layout(nx_graph, seed=42)

    fig, ax = plt.subplots(figsize=(11, 7))

    palette = plt.get_cmap("tab10")
    node_colors = [
        palette(component_of[node] % 10)
        for node in nx_graph.nodes()
    ]

    nx.draw_networkx_nodes(
        nx_graph,
        positions,
        node_color=node_colors,
        node_size=1400,
        ax=ax,
    )

    nx.draw_networkx_labels(
        nx_graph,
        positions,
        font_size=12,
        font_weight="bold",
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

    ax.set_title("Strongly Connected Components – Kosaraju")
    ax.axis("off")

    plt.tight_layout()
    plt.show()

    print("Strongly connected components:")
    for index, component in enumerate(components):
        print(f"Component {index}: {sorted(component)}")


if __name__ == "__main__":
    main()
