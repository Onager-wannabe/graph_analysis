
import networkx as nx
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import pagerank

#scores = pagerank(graph)

#scores, info = pagerank(graph, return_info=True)

#print(info)

def test_empty_graph():
    graph = GraphToolkit()

    assert pagerank(graph) == {}


def test_single_node():
    graph = GraphToolkit()
    graph.add_node("A")

    result = pagerank(graph)

    assert result == {"A": 1.0}


def test_two_node_graph():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B")
    graph.add_edge("B", "A")

    result = pagerank(graph)

    assert result["A"] == pytest.approx(0.5)
    assert result["B"] == pytest.approx(0.5)


def test_star_graph():
    graph = GraphToolkit(directed=True)

    for node in ["A", "B", "C", "D"]:
        graph.add_edge(node, "X")

    result = pagerank(graph)

    assert result["X"] > result["A"]
    assert sum(result.values()) == pytest.approx(1.0)


def test_dangling_node():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B")
    graph.add_edge("B", "A")
    graph.add_node("C")

    result = pagerank(graph)

    assert sum(result.values()) == pytest.approx(1.0)
    assert result["C"] > 0.0


def test_undirected_graph():
    graph = GraphToolkit()

    graph.add_edge("A", "B")
    graph.add_edge("B", "C")

    result = pagerank(graph)

    expected = nx.pagerank(graph.graph)

    assert result == pytest.approx(expected)


def test_matches_networkx_directed():
    graph = GraphToolkit(directed=True)

    edges = [
        ("A", "B"),
        ("A", "C"),
        ("B", "C"),
        ("C", "A"),
        ("D", "C"),
        ("D", "A"),
        ("E", "D"),
    ]

    for source, target in edges:
        graph.add_edge(source, target)

    result = pagerank(graph)
    expected = nx.pagerank(graph.graph)

    assert result == pytest.approx(expected)


def test_matches_networkx_disconnected():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B")
    graph.add_edge("B", "A")
    graph.add_edge("C", "D")
    graph.add_edge("D", "C")

    result = pagerank(graph)
    expected = nx.pagerank(graph.graph)

    assert result == pytest.approx(expected)


def test_invalid_alpha():
    graph = GraphToolkit()

    with pytest.raises(ValueError):
        pagerank(graph, alpha=1.0)


def test_invalid_max_iter():
    graph = GraphToolkit()

    with pytest.raises(ValueError):
        pagerank(graph, max_iter=0)


def test_invalid_tol():
    graph = GraphToolkit()

    with pytest.raises(ValueError):
        pagerank(graph, tol=0)


def test_mixed_node_types():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", 10)
    graph.add_edge(10, (20, 30))
    graph.add_edge((20, 30), "A")

    result = pagerank(graph)
    expected = nx.pagerank(graph.graph)

    assert result == pytest.approx(expected)
