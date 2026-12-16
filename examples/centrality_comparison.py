from graph_analysis import GraphToolkit
from graph_analysis.visualization import draw_centrality_comparison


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
    ("F", "G"),
    ("G", "H"),
    ("F", "H"),
]

for u, v in edges:
    graph.add_edge(u, v)

draw_centrality_comparison(
    graph,
    layout="spring",
    seed=42,
    show=False,
)
