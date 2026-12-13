
import pytest

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.pagerank import pagerank
from graph_analysis.algorithms.pagerank_csr import pagerank_csr


def compare_implementations(graph):
    expected = pagerank(graph)
    actual = pagerank_csr(graph)

    assert set(actual) == set(expected)

    for node in expected:
        assert actual[node] == pytest.approx(
            expected[node],
            abs=1e-10,
        )

    assert sum(actual.values()) == pytest.approx(1.0)


def test_empty_graph():
    graph = GraphToolkit(directed=True)

    assert pagerank_csr(graph) == {}


def test_isolated_nodes():
    graph = GraphToolkit(directed=True)

    for node in range(5):
        graph.add_node(node)

    compare_implementations(graph)


def test_dangling_nodes():
    graph = GraphToolkit(directed=True)

    graph.add_edge(0, 1)
    graph.add_node(2)
    graph.add_node(3)

    compare_implementations(graph)


def test_self_loops():
    graph = GraphToolkit(directed=True)

    graph.add_edge(0, 0)
    graph.add_edge(0, 1)
    graph.add_edge(1, 1)
    graph.add_node(2)

    compare_implementations(graph)


def test_undirected_graph():
    graph = GraphToolkit(directed=False)

    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("C", "D")
    graph.add_node("E")

    compare_implementations(graph)


def test_string_node_identifiers():
    graph = GraphToolkit(directed=True)

    graph.add_edge("Stockholm", "Göteborg")
    graph.add_edge("Göteborg", "Malmö")
    graph.add_edge("Malmö", "Stockholm")

    compare_implementations(graph)


@pytest.mark.parametrize("alpha", [-0.1, 1.0, 1.5])
def test_invalid_alpha(alpha):
    graph = GraphToolkit(directed=True)
    graph.add_edge(1, 2)

    with pytest.raises(ValueError):
        pagerank_csr(graph, alpha=alpha)


def test_invalid_max_iter():
    graph = GraphToolkit(directed=True)
    graph.add_edge(1, 2)

    with pytest.raises(ValueError):
        pagerank_csr(graph, max_iter=0)


def test_invalid_tolerance():
    graph = GraphToolkit(directed=True)
    graph.add_edge(1, 2)

    with pytest.raises(ValueError):
        pagerank_csr(graph, tol=0)


def test_return_info():
    graph = GraphToolkit(directed=True)

    graph.add_edge(1, 2)
    graph.add_edge(2, 3)
    graph.add_edge(3, 1)

    scores, info = pagerank_csr(
        graph,
        return_info=True,
    )

    assert info["converged"] is True
    assert info["iterations"] > 0
    assert info["error"] >= 0
    assert sum(scores.values()) == pytest.approx(1.0)
