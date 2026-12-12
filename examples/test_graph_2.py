
#from graph_toolkit import GraphToolkit
from graph_analysis import GraphToolkit

# Create an undirected weighted graph
g = GraphToolkit(directed=False)

# Add edges
g.add_edge("A", "B", weight=4)
g.add_edge("A", "C", weight=2)
g.add_edge("B", "C", weight=1)
g.add_edge("B", "D", weight=5)
g.add_edge("C", "D", weight=8)
g.add_edge("C", "E", weight=10)
g.add_edge("D", "E", weight=2)

# Visualise
g.draw(weighted_labels=True)

# Traversal
print("BFS:", g.bfs("A"))
print("DFS:", g.dfs("A"))

# Shortest path
print("Shortest path:", g.shortest_path(
    "A", "E", weighted=True
))

print("Path length:", g.shortest_path_length(
    "A", "E", weighted=True
))

# Connectivity
print("Components:", g.connected_components())

# Degree analysis
print("Degrees:", g.degree_analysis())

# Centrality
print("Centrality:", g.centrality())

# Cycles
print("Cycles:", g.find_cycles())

# Statistics
print("Statistics:", g.statistics())
