
from collections import deque
import math

from graph_analysis._validation import (
    _build_residual_network,
    _validate_flow_parameters,
)


def dinic_max_flow(
    graph,
    source,
    sink,
    capacity="capacity",
    return_flows=False,
):
    """
    Calculate maximum flow using Dinic's algorithm.

    Supports directed graphs and antiparallel edges.

    Parameters
    ----------
    graph : GraphToolkit
        Directed graph.
    source : hashable
        Source node.
    sink : hashable
        Sink node.
    capacity : str
        Edge attribute containing capacity.
    return_flows : bool
        If True, also return flow on every original edge.

    Returns
    -------
    float or tuple
        Maximum flow value, optionally with edge flows.
    """

    _validate_flow_parameters(capacity, return_flows)

    nx_graph = graph.graph

    residual, original_edges = _build_residual_network(
        graph,
        source,
        sink,
        capacity,
    )

    max_flow = 0.0

    while True:
        # Phase 1: Build level graph using BFS.
        level = {node: -1 for node in nx_graph.nodes}
        level[source] = 0

        queue = deque([source])

        while queue:
            u = queue.popleft()

            for v, _, residual_capacity in residual[u]:
                if (
                    residual_capacity > 0.0
                    and level[v] == -1
                ):
                    level[v] = level[u] + 1
                    queue.append(v)

        if level[sink] == -1:
            break

        # Current-edge optimisation.
        pointer = {node: 0 for node in nx_graph.nodes}

        # Phase 2: Send blocking flow using DFS.
        
        def send_flow_iterative():
            # Explicit DFS stack.
            vertices = [source]
            path_edges = []
            bottlenecks = [math.inf]

            while vertices:
                u = vertices[-1]

                # Reached sink: augment the complete path.
                if u == sink:
                    flow = bottlenecks[-1]

                    for node, edge_index in path_edges:
                        edge = residual[node][edge_index]
                        v = edge[0]
                        reverse_index = edge[1]

                        edge[2] -= flow
                        residual[v][reverse_index][2] += flow

                    return flow

                # Find the next usable edge.
                while pointer[u] < len(residual[u]):
                    edge = residual[u][pointer[u]]

                    v = edge[0]
                    residual_capacity = edge[2]

                    if (
                        residual_capacity > 0.0
                        and level[v] == level[u] + 1
                    ):
                        break

                    pointer[u] += 1

                # No usable edge: backtrack.
                if pointer[u] == len(residual[u]):
                    vertices.pop()
                    bottlenecks.pop()

                    if path_edges:
                        parent, _ = path_edges.pop()
                        pointer[parent] += 1

                    continue

                # Advance along the current edge.
                edge_index = pointer[u]
                edge = residual[u][edge_index]

                v = edge[0]
                residual_capacity = edge[2]

                path_edges.append((u, edge_index))
                vertices.append(v)

                bottlenecks.append(
                    min(bottlenecks[-1], residual_capacity)
                )

            return 0.0

        while True:
            pushed = send_flow_iterative()

            if pushed <= 0.0:
                break

            max_flow += pushed

    if not return_flows:
        return max_flow

    flows = {}

    for u, v, edge_index, cap in original_edges:
        flows[(u, v)] = cap - residual[u][edge_index][2]

    return max_flow, flows
