
from collections import deque
import math


def edmonds_karp(
    graph,
    source,
    sink,
    capacity="capacity",
    return_flows=False,
):
    """
    Calculate maximum flow using the Edmonds-Karp algorithm.

    Supports directed graphs, including antiparallel edges
    and self-loops.
    """

    nx_graph = graph.graph

    if not nx_graph.is_directed():
        raise ValueError("Maximum flow requires a directed graph.")

    if source not in nx_graph:
        raise ValueError("Source node does not exist.")

    if sink not in nx_graph:
        raise ValueError("Sink node does not exist.")

    if source == sink:
        raise ValueError("Source and sink must be different.")

    # Each residual edge is represented independently:
    # [destination, reverse_edge_index, residual_capacity]

    residual = {node: [] for node in nx_graph.nodes}
    original_edges = []

    for u, v, data in nx_graph.edges(data=True):
        if capacity not in data:
            raise ValueError(
                f"Edge ({u}, {v}) has no '{capacity}' attribute."
            )

        cap = data[capacity]

        if isinstance(cap, bool) or not isinstance(cap, (int, float)):
            raise ValueError(
                f"Invalid capacity on edge ({u}, {v}): {cap}"
            )

        try:
            cap = float(cap)
        except (OverflowError, TypeError, ValueError):
            raise ValueError(
                f"Invalid capacity on edge ({u}, {v}): {cap}"
            ) from None

        if not math.isfinite(cap) or cap < 0:
            raise ValueError(
                f"Invalid capacity on edge ({u}, {v}): {cap}"
            )

        forward_index = len(residual[u])
        reverse_index = len(residual[v])

        if u == v:
            reverse_index += 1

        residual[u].append([v, reverse_index, cap])
        residual[v].append([u, forward_index, 0.0])

        original_edges.append((u, v, forward_index, cap))

    max_flow = 0.0

    # Edmonds-Karp: BFS to find shortest augmenting paths.
    while True:
        parent = {source: None}
        queue = deque([source])

        while queue and sink not in parent:
            u = queue.popleft()

            for edge_index, edge in enumerate(residual[u]):
                v, _, residual_capacity = edge

                if residual_capacity > 0.0 and v not in parent:
                    parent[v] = (u, edge_index)
                    queue.append(v)

                    if v == sink:
                        break

        if sink not in parent:
            break

        # Find bottleneck capacity.
        path_flow = math.inf
        v = sink

        while v != source:
            u, edge_index = parent[v]
            path_flow = min(
                path_flow,
                residual[u][edge_index][2],
            )
            v = u

        # Update forward and reverse residual edges.
        v = sink

        while v != source:
            u, edge_index = parent[v]

            edge = residual[u][edge_index]
            reverse_index = edge[1]

            edge[2] -= path_flow
            residual[v][reverse_index][2] += path_flow

            v = u

        max_flow += path_flow

    if not return_flows:
        return max_flow

    # Calculate flow on original edges.
    flows = {}

    for u, v, edge_index, cap in original_edges:
        flows[(u, v)] = cap - residual[u][edge_index][2]

    return max_flow, flows
