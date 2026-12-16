
from graph_analysis.data_structures import UnionFind
import heapq
from itertools import count
from graph_analysis._validation import _validate_edge_weights

def kruskal(graph):
    """
    Calculate a minimum spanning tree or forest using Kruskal's algorithm.

    The graph must be undirected.

    Returns:
        selected_edges: List of (source, target, weight) tuples.
        total_weight: Sum of selected edge weights.
    """

    if graph.is_directed():
        raise ValueError(
            "Kruskal requires an undirected graph"
        )

    _validate_edge_weights(
        graph,
        allow_negative=True,
    )

    nodes = graph.nodes()
    edges = []

    # Collect edges.
    for source, target, attributes in graph.edges():
        weight = attributes.get("weight", 1.0)

        edges.append((weight, source, target))

    # Sort edges by weight.
    edges.sort(key=lambda edge: edge[0])

    # Initially every node belongs to its own component.
    uf = UnionFind(nodes)

    selected_edges = []
    total_weight = 0

    # Process edges in ascending weight order.
    for weight, source, target in edges:

        # Add edge only if it connects two different components.
        if uf.union(source, target):
            selected_edges.append(
                (source, target, weight)
            )

            total_weight += weight

            # A spanning forest with C components needs V-C edges.
            if uf.component_count == 1:
                break

    return selected_edges, total_weight

def prim(graph):
    """
    Calculate a minimum spanning tree or forest using Prim's algorithm.

    The graph must be undirected.

    Returns:
        selected_edges: List of (source, target, weight) tuples.
        total_weight: Sum of selected edge weights.
    """

    if graph.is_directed():
        raise ValueError("Prim requires an undirected graph")

    _validate_edge_weights(
        graph,
        allow_negative=True,
    )

    nodes = graph.nodes()
    visited = set()
    selected_edges = []
    total_weight = 0

    # Unique counter prevents heapq from comparing node labels
    # when two edges have the same weight.
    sequence = count()

    def add_edges_to_heap(node, heap):
        for neighbour in graph.neighbors(node):
            if neighbour not in visited:
                weight = graph.edge_weight(node, neighbour)
                heapq.heappush(
                    heap,
                    (weight, next(sequence), node, neighbour)
                )

    # Start a new component whenever an unvisited node is found.
    # This also handles disconnected graphs.
    for start in nodes:
        if start in visited:
            continue

        visited.add(start)
        heap = []
        add_edges_to_heap(start, heap)

        while heap:
            weight, _, source, target = heapq.heappop(heap)

            if target in visited:
                continue

            visited.add(target)
            selected_edges.append((source, target, weight))
            total_weight += weight

            add_edges_to_heap(target, heap)

    return selected_edges, total_weight
