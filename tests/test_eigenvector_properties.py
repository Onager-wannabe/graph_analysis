
import math
import random

import networkx as nx
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import eigenvector_centrality


def test_random_graphs_against_networkx():
    for seed in range(20):
        nx_graph = nx.gnp_random_graph(
            30,
            0.15,
            seed=seed,
        )

        # Ensure the graph is connected.
        if not nx.is_connected(nx_graph):
            nx_graph = nx_graph.subgraph(
                max(nx.connected_components(nx_graph), key=len)
            ).copy()

        graph = GraphToolkit()

        graph.graph.add_nodes_from(nx_graph.nodes(data=True))
        graph.graph.add_edges_from(nx_graph.edges(data=True))

        actual = eigenvector_centrality(graph)
        expected = nx.eigenvector_centrality(
            nx_graph,
            max_iter=2000,
            tol=1e-10,
        )

        for node in actual:
            assert actual[node] == pytest.approx(
                expected[node],
                abs=1e-7,
            )


def test_random_weighted_graphs():
    for seed in range(10):
        rng = random.Random(seed)

        graph = GraphToolkit()

        for node in range(25):
            graph.add_node(node)

        for u in range(25):
            for v in range(u + 1, 25):
                if rng.random() < 0.2:
                    graph.add_edge(
                        u,
                        v,
                        weight=rng.uniform(0.1, 5.0),
                    )

        # Ensure connectivity.
        for node in range(24):
            if not graph.graph.has_edge(node, node + 1):
                graph.add_edge(
                    node,
                    node + 1,
                    weight=rng.uniform(0.1, 5.0),
                )

        actual = eigenvector_centrality(graph)

        expected = nx.eigenvector_centrality(
            graph.graph,
            weight="weight",
            max_iter=2000,
            tol=1e-10,
        )

        for node in actual:
            assert actual[node] == pytest.approx(
                expected[node],
                abs=1e-7,
            )


def test_large_path_graph():
    graph = GraphToolkit()

    for node in range(200):
        graph.add_node(node)

    for node in range(199):
        graph.add_edge(node, node + 1)

    result = eigenvector_centrality(
        graph,
        max_iter=20000,
        tol=1e-8,
    )

    norm = math.sqrt(sum(value**2 for value in result.values()))

    assert norm == pytest.approx(1.0)


def test_disconnected_graph():
    graph = GraphToolkit()

    # Component 1: a triangle.
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("C", "A")

    # Component 2: a single edge.
    graph.add_edge("D", "E")

    result = eigenvector_centrality(graph)

    assert all(value >= 0 for value in result.values())

    # The larger spectral radius belongs to the triangle.
    assert result["A"] > result["D"]


def test_isolated_node():
    graph = GraphToolkit()

    graph.add_edge("A", "B")
    graph.add_node("C")

    result = eigenvector_centrality(graph)

    assert result["C"] == pytest.approx(0.0, abs=1e-7)


def test_self_loop():
    graph = GraphToolkit()

    graph.add_edge("A", "A", weight=2.0)
    graph.add_edge("A", "B", weight=1.0)
    graph.add_edge("B", "C", weight=1.0)

    actual = eigenvector_centrality(graph)

    expected = nx.eigenvector_centrality(
        graph.graph,
        weight="weight",
        max_iter=2000,
        tol=1e-10,
    )

    for node in actual:
        assert actual[node] == pytest.approx(
            expected[node],
            abs=1e-7,
        )
