from graph_analysis import GraphToolkit
from graph_analysis.algorithms import betweenness_centrality
from graph_analysis.visualization import (
    draw_graph,
    node_metric_values,
)


graph = GraphToolkit(directed=False)

edges = [
    ("A", "B"),
    ("A", "C"),
    ("B", "C"),
    ("B", "D"),
    ("C", "D"),
    ("D", "E"),
    ("E", "F"),
    ("D", "F"),
]

for u, v in edges:
    graph.add_edge(u, v)

centrality = betweenness_centrality(graph)
values = node_metric_values(graph, centrality)

print("Betweenness centrality:")
for node, value in centrality.items():
    print(f"{node}: {value:.4f}")

draw_graph(
    graph,
    node_color=values,
    cmap="plasma",
    node_colorbar=True,
    colorbar_label="Betweenness centrality",
    title="Betweenness Centrality",
    seed=42,
    show=False,
)
