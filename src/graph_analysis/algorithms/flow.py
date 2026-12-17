
from collections import deque
import math

from graph_analysis._validation import (
    _build_residual_network,
    _validate_flow_parameters,
)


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
    _validate_flow_parameters(capacity, return_flows)

    residual, original_edges = _build_residual_network(
        graph,
        source,
        sink,
        capacity,
    )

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
