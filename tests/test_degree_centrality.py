
import pytest
import networkx as nx

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import degree_centrality


def test_undirected_graph():
    graph = GraphToolkit(directed=False)

    graph.add_edge("A", "B")
    graph.add_edge("A", "C")
    graph.add_edge("A", "D")
    graph.add_edge("B", "C")

    result = degree_centrality(graph)

    assert result["A"] == pytest.approx(1.0)
    assert result["B"] == pytest.approx(2 / 3)
    assert result["C"] == pytest.approx(2 / 3)
    assert result["D"] == pytest.approx(1 / 3)


def test_directed_total_degree():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B")
    graph.add_edge("A", "C")
    graph.add_edge("B", "A")
    graph.add_edge("C", "A")

    result = degree_centrality(graph)

    assert result["A"] == pytest.approx(2.0)
    assert result["B"] == pytest.approx(1.0)
    assert result["C"] == pytest.approx(1.0)


def test_directed_in_degree():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B")
    graph.add_edge("A", "C")
    graph.add_edge("B", "A")
    graph.add_edge("C", "A")

    result = degree_centrality(graph, mode="in")

    assert result["A"] == pytest.approx(1.0)
    assert result["B"] == pytest.approx(0.5)
    assert result["C"] == pytest.approx(0.5)


def test_directed_out_degree():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B")
    graph.add_edge("A", "C")
    graph.add_edge("B", "A")
    graph.add_edge("C", "A")

    result = degree_centrality(graph, mode="out")

    assert result["A"] == pytest.approx(1.0)
    assert result["B"] == pytest.approx(0.5)
    assert result["C"] == pytest.approx(0.5)


def test_isolated_node():
    graph = GraphToolkit(directed=False)

    graph.add_edge("A", "B")
    graph.add_node("C")

    result = degree_centrality(graph)

    assert result["C"] == 0.0


def test_empty_graph():
    graph = GraphToolkit(directed=False)

    assert degree_centrality(graph) == {}


def test_single_node():
    graph = GraphToolkit(directed=False)
    graph.add_node("A")

    assert degree_centrality(graph) == {"A": 1.0}


def test_self_loop_undirected():
    graph = GraphToolkit(directed=False)
    graph.add_node("A")
    graph.add_node("B")
    graph.add_edge("A", "A")

    result = degree_centrality(graph)

    assert result["A"] == pytest.approx(2.0)
    assert result["B"] == 0.0


def test_invalid_mode():
    graph = GraphToolkit(directed=True)

    with pytest.raises(ValueError):
        degree_centrality(graph, mode="invalid")


def test_in_degree_on_undirected_graph():
    graph = GraphToolkit(directed=False)
    graph.add_edge("A", "B")

    with pytest.raises(ValueError):
        degree_centrality(graph, mode="in")


@pytest.mark.parametrize(
    "mode",
    [None, 1, True, [], {}],
)
def test_invalid_mode_type(mode):
    graph = GraphToolkit(directed=True)

    with pytest.raises(TypeError, match="mode must be a string"):
        degree_centrality(graph, mode=mode)


def test_invalid_mode_value():
    graph = GraphToolkit(directed=True)

    with pytest.raises(ValueError, match="mode must be"):
        degree_centrality(graph, mode="invalid")


def test_self_loop_directed():
    graph = GraphToolkit(directed=True)
    graph.add_node("A")
    graph.add_node("B")
    graph.add_edge("A", "A")

    result = degree_centrality(graph)

    assert result["A"] == pytest.approx(2.0)
    assert result["B"] == 0.0


def test_edge_weights_are_ignored():
    graph = GraphToolkit(directed=False)

    graph.add_edge("A", "B", weight=100)
    graph.add_edge("A", "C", weight=0.01)

    result = degree_centrality(graph)

    assert result["A"] == pytest.approx(1.0)
    assert result["B"] == pytest.approx(0.5)
    assert result["C"] == pytest.approx(0.5)


def test_undirected_parity_with_networkx():

    graph = GraphToolkit(directed=False)

    graph.add_edge("A", "B")
    graph.add_edge("A", "C")
    graph.add_edge("B", "C")
    graph.add_edge("C", "D")
    graph.add_node("E")

    expected = nx.degree_centrality(graph.graph)
    result = degree_centrality(graph)

    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "mode, expected_function",
    [
        ("total", nx.degree_centrality),
        ("in", nx.in_degree_centrality),
        ("out", nx.out_degree_centrality),
    ],
)
def test_directed_parity_with_networkx(mode, expected_function):

    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B")
    graph.add_edge("A", "C")
    graph.add_edge("B", "C")
    graph.add_edge("C", "A")
    graph.add_node("D")

    expected = expected_function(graph.graph)
    result = degree_centrality(graph, mode=mode)

    assert result == pytest.approx(expected)
