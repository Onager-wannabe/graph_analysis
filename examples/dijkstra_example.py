from graph_analysis import GraphToolkit
from graph_analysis.algorithms import dijkstra, reconstruct_path

g = GraphToolkit()

g.add_edge("A", "B", weight=4)
g.add_edge("A", "C", weight=2)
g.add_edge("B", "C", weight=1)
g.add_edge("B", "D", weight=5)
g.add_edge("C", "D", weight=8)
g.add_edge("C", "E", weight=10)
g.add_edge("D", "E", weight=2)

distances, predecessors = dijkstra(g, "A")

print("Shortest distances:")
for node, distance in distances.items():
    print(f"A -> {node}: {distance}")

print("\nShortest path A -> E:")
print(reconstruct_path(predecessors, "A", "E"))
