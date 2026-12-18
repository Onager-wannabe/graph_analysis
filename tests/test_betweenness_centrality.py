
import networkx as nx
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import betweenness_centrality


def test_path_graph():
    graph = GraphToolkit()

    for node in range(5):
        graph.add_node(node)

    for node in range(4):
        graph.add_edge(node, node + 1)

    result = betweenness_centrality(graph)

    assert result[0] == pytest.approx(0.0)
    assert result[1] == pytest.approx(0.5)
    assert result[2] == pytest.approx(2 / 3)
    assert result[3] == pytest.approx(0.5)
    assert result[4] == pytest.approx(0.0)


def test_star_graph():
    graph = GraphToolkit()

    for node in range(5):
        graph.add_edge("C", node)

    result = betweenness_centrality(graph)

    assert result["C"] == pytest.approx(1.0)

    for node in range(5):
        assert result[node] == pytest.approx(0.0)


def test_diamond_graph():
    graph = GraphToolkit()

    edges = [
        ("A", "B"),
        ("A", "C"),
        ("B", "D"),
        ("C", "D"),
    ]

    for source, target in edges:
        graph.add_edge(source, target)

    result = betweenness_centrality(graph)

    # B and C share the shortest paths.
    assert result["B"] == pytest.approx(1 / 6)
    assert result["C"] == pytest.approx(1 / 6)


def test_directed_graph():
    graph = GraphToolkit(directed=True)

    edges = [
        ("A", "B"),
        ("B", "C"),
        ("C", "D"),
        ("A", "D"),
    ]

    for source, target in edges:
        graph.add_edge(source, target)

    result = betweenness_centrality(graph)

    expected = nx.betweenness_centrality(graph.graph)

    assert result == pytest.approx(expected)


def test_disconnected_graph():
    graph = GraphToolkit()

    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("D", "E")

    result = betweenness_centrality(graph)

    expected = nx.betweenness_centrality(graph.graph)

    assert result == pytest.approx(expected)


def test_undirected_matches_networkx():
    graph = GraphToolkit()

    edges = [
        (0, 1),
        (0, 2),
        (1, 2),
        (1, 3),
        (2, 4),
        (3, 4),
        (3, 5),
    ]

    for source, target in edges:
        graph.add_edge(source, target)

    result = betweenness_centrality(graph)

    expected = nx.betweenness_centrality(graph.graph)

    assert result == pytest.approx(expected)


def test_unnormalized():
    graph = GraphToolkit()

    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("C", "D")

    result = betweenness_centrality(
        graph,
        normalized=False,
    )

    expected = nx.betweenness_centrality(
        graph.graph,
        normalized=False,
    )

    assert result == pytest.approx(expected)


def test_empty_graph():
    graph = GraphToolkit()

    assert betweenness_centrality(graph) == {}


def test_single_node():
    graph = GraphToolkit()
    graph.add_node("A")

    assert betweenness_centrality(graph) == {"A": 0.0}


def test_two_nodes():
    graph = GraphToolkit()
    graph.add_edge("A", "B")

    result = betweenness_centrality(graph)

    assert result == {"A": 0.0, "B": 0.0}


def test_mixed_node_types():
    graph = GraphToolkit()

    graph.add_edge("A", 10)
    graph.add_edge(10, (20, 30))

    result = betweenness_centrality(graph)

    expected = nx.betweenness_centrality(graph.graph)

    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "normalized",
    [None, 0, 1, "true", "false", [], {}],
)
def test_invalid_normalized_type(normalized):
    graph = GraphToolkit()
    graph.add_edge("A", "B")

    with pytest.raises(
        TypeError,
        match="normalized must be a bool",
    ):
        betweenness_centrality(
            graph,
            normalized=normalized,
        )
