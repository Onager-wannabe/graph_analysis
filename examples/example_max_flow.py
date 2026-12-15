
from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.flow import edmonds_karp


graph = GraphToolkit(directed=True)

graph.add_edge("s", "a", capacity=10)
graph.add_edge("s", "b", capacity=5)

graph.add_edge("a", "b", capacity=15)
graph.add_edge("a", "t", capacity=10)

graph.add_edge("b", "t", capacity=10)

max_flow, flows = edmonds_karp(
    graph,
    "s",
    "t",
    return_flows=True,
)

print("Maximum flow:", max_flow)

print("\nEdge flows:")
for edge, flow in flows.items():
    print(f"{edge[0]} -> {edge[1]}: {flow}")
