from graph_analysis import GraphToolkit
from graph_analysis.algorithms.shortest_path import (
    dijkstra,
    reconstruct_path,
)
from graph_analysis.visualization import draw_graph


# Create a weighted graph
graph = GraphToolkit(directed=False)

graph.add_edge("A", "B", weight=4)
graph.add_edge("A", "C", weight=2)
graph.add_edge("B", "C", weight=1)
graph.add_edge("B", "D", weight=5)
graph.add_edge("C", "D", weight=8)
graph.add_edge("C", "E", weight=10)
graph.add_edge("D", "E", weight=2)


# Run Dijkstra exactly once
distances, predecessors = dijkstra(graph, "A")

# Reconstruct the path using the Dijkstra result
target = "E"
path = reconstruct_path(predecessors, "A", target)

print(f"Shortest distance: {distances[target]}")
print(f"Shortest path: {' -> '.join(path)}")


# Visualise the original graph and highlight the path
draw_graph(
    graph,
    highlight_path=path,
    path_node_color="orange",
    path_edge_color="red",
    path_edge_width=3,
    weighted_labels=True,
    title=f"Shortest path: A -> {target} (distance: {distances[target]})",
    show=False,
)
