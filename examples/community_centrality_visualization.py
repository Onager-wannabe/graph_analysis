
import matplotlib.pyplot as plt

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import (
    louvain_communities,
    betweenness_centrality,
)
from graph_analysis.visualization import (
    draw_community_centrality,
)


# Create an undirected weighted graph.
graph = GraphToolkit(directed=False)

# First community: dense triangle.
graph.add_edge("A", "B", weight=5.0)
graph.add_edge("A", "C", weight=5.0)
graph.add_edge("B", "C", weight=5.0)

# Second community: dense triangle.
graph.add_edge("D", "E", weight=5.0)
graph.add_edge("D", "F", weight=5.0)
graph.add_edge("E", "F", weight=5.0)

# Weak connection between the communities.
graph.add_edge("C", "D", weight=0.1)


# Detect communities using Louvain.
communities = louvain_communities(
    graph,
    weight="weight",
    resolution=1.0,
    seed=42,
)

# Calculate betweenness centrality.
centrality = betweenness_centrality(
    graph,
    normalized=True,
)

print("Detected communities:")
for index, community in enumerate(communities):
    print(f"Community {index}: {sorted(community)}")

print("\nBetweenness centrality:")
for node, value in centrality.items():
    print(f"{node}: {value:.4f}")


# Visualise both results.
fig, ax, positions = draw_community_centrality(
    graph,
    communities,
    centrality,
    layout="spring",
    seed=42,
    min_node_size=500,
    max_node_size=2000,
    show=False,
)

plt.close(fig)
