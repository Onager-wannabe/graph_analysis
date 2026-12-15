
import random

import networkx as nx

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms import edmonds_karp


def validate_flow(graph, source, sink, max_flow, flows):
    nx_graph = graph.graph
    tolerance = 1e-9

    balance = {node: 0.0 for node in nx_graph.nodes}

    # Check capacity constraints and calculate flow balance.
    for u, v, data in nx_graph.edges(data=True):
        capacity = data["capacity"]
        flow = flows[(u, v)]

        assert -tolerance <= flow <= capacity + tolerance

        balance[u] += flow
        balance[v] -= flow

    # Check flow conservation.
    for node in nx_graph.nodes:
        if node == source:
            assert abs(balance[node] - max_flow) < tolerance
        elif node == sink:
            assert abs(balance[node] + max_flow) < tolerance
        else:
            assert abs(balance[node]) < tolerance


def test_random_flow_properties():
    for seed in range(100):
        rng = random.Random(seed)

        node_count = rng.randint(5, 30)
        graph = GraphToolkit(directed=True)

        for node in range(node_count):
            graph.add_node(node)

        for u in range(node_count):
            for v in range(node_count):
                if u != v and rng.random() < 0.12:
                    graph.add_edge(
                        u,
                        v,
                        capacity=rng.randint(1, 100),
                    )

        source = 0
        sink = node_count - 1

        max_flow, flows = edmonds_karp(
            graph,
            source,
            sink,
            return_flows=True,
        )

        # Validate capacity constraints and conservation.
        validate_flow(
            graph,
            source,
            sink,
            max_flow,
            flows,
        )

        # Compare with NetworkX.
        nx_value = nx.maximum_flow_value(
            graph.graph,
            source,
            sink,
            capacity="capacity",
        )

        assert abs(max_flow - nx_value) < 1e-9

        # Verify max-flow/min-cut theorem.
        cut_value, _ = nx.minimum_cut(
            graph.graph,
            source,
            sink,
            capacity="capacity",
        )

        assert abs(max_flow - cut_value) < 1e-9
