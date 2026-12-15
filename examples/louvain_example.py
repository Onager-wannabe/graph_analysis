import matplotlib.pyplot as plt
import networkx as nx

from graph_analysis import GraphToolkit
from graph_analysis.algorithms.community import louvain_communities


def create_graph():
    graph = GraphToolkit()

    # Community 1: nodes 0-9
    for i in range(10):
        for j in range(i + 1, 10):
            graph.add_edge(i, j)

    # Community 2: nodes 10-19
    for i in range(10, 20):
        for j in range(i + 1, 20):
            graph.add_edge(i, j)

    # A few connections between communities
    graph.add_edge(2, 12)
    graph.add_edge(5, 15)
    graph.add_edge(8, 18)

    return graph


def main():
    graph = create_graph()

    communities = louvain_communities(graph)

    print("Louvain Community Detection")
    print("=" * 50)
    print(f"Nodes:       {graph.number_of_nodes()}")
    print(f"Edges:       {graph.number_of_edges()}")
    print(f"Communities: {len(communities)}")
    print()

    for index, community in enumerate(communities):
        print(
            f"Community {index}: "
            f"{len(community)} nodes - "
            f"{sorted(community)}"
        )

    modularity = nx.community.modularity(
        graph.graph,
        communities,
    )

    print(f"\nModularity: {modularity:.4f}")

    # Prepare node colours based on community membership.
    node_to_community = {
        node: index
        for index, community in enumerate(communities)
        for node in community
    }

    node_colours = [
        node_to_community[node]
        for node in graph.graph.nodes()
    ]

    positions = nx.spring_layout(
        graph.graph,
        seed=42,
        k=0.8,
    )

    plt.figure(figsize=(11, 8))

    nx.draw_networkx(
        graph.graph,
        pos=positions,
        node_color=node_colours,
        cmap=plt.cm.Set2,
        with_labels=True,
        node_size=700,
        font_size=10,
        edge_color="grey",
        width=1.2,
    )

    plt.title(
        f"Louvain Community Detection\n"
        f"{len(communities)} communities, "
        f"modularity={modularity:.4f}"
    )

    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
