
from graph_analysis import GraphToolkit
from graph_analysis.algorithms import louvain_communities
from graph_analysis.visualization import (
    community_node_colors,
    draw_graph,
)

graph = GraphToolkit()

# Community 1
graph.add_edge("A", "B", weight=5)
graph.add_edge("A", "C", weight=5)
graph.add_edge("B", "C", weight=5)

# Community 2
graph.add_edge("D", "E", weight=5)
graph.add_edge("D", "F", weight=5)
graph.add_edge("E", "F", weight=5)

# Weak connection between communities
graph.add_edge("C", "D", weight=0.1)

communities = louvain_communities(graph, seed=42)

print("Detected communities:")
for i, community in enumerate(communities):
    print(f"Community {i}: {sorted(community)}")

colors = community_node_colors(graph, communities)

draw_graph(
    graph,
    node_color=colors,
    cmap="tab20",
    node_size=1200,
    weighted_labels=True,
    title="Louvain Community Detection",
    show=False,
)
