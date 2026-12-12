import networkx as nx
import matplotlib.pyplot as plt

G = nx.Graph()

G.add_edge("A", "B", weight=4)
G.add_edge("A", "C", weight=2)
G.add_edge("B", "C", weight=1)
G.add_edge("B", "D", weight=5)

print("Nodes:", G.nodes())
print("Edges:", G.edges())

print("Shortest path:",
      nx.shortest_path(G, "A", "D", weight="weight"))

nx.draw(G, with_labels=True, node_color="lightblue")
plt.show()
