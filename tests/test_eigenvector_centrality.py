
import math

import networkx as nx
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms.eigenvector_centrality import (
    eigenvector_centrality,
)


def make_graph(directed=False):
    graph = GraphToolkit(directed=directed)

    graph.add_edge("A", "B")
    graph.add_edge("A", "C")
    graph.add_edge("B", "C")
    graph.add_edge("C", "D")
    graph.add_edge("D", "A")
    graph.add_edge("D", "B")

    return graph


def test_empty_graph():
    graph = GraphToolkit()

    assert eigenvector_centrality(graph) == {}


def test_single_node():
    graph = GraphToolkit()
    graph.add_node("A")

    result = eigenvector_centrality(graph)

    assert result == {"A": 1.0}


def test_undirected_graph():
    graph = make_graph()

    result = eigenvector_centrality(graph)

    assert set(result) == set(graph.nodes())
    assert all(value >= 0 for value in result.values())

    norm = math.sqrt(sum(value**2 for value in result.values()))
    assert norm == pytest.approx(1.0)


def test_matches_networkx_undirected():
    graph = make_graph()

    result = eigenvector_centrality(graph)
    expected = nx.eigenvector_centrality(
        graph.graph,
        max_iter=1000,
        tol=1e-10,
    )

    for node in result:
        assert result[node] == pytest.approx(
            expected[node],
            abs=1e-7,
        )


def test_matches_networkx_directed():
    graph = make_graph(directed=True)

    result = eigenvector_centrality(graph)
    expected = nx.eigenvector_centrality(
        graph.graph,
        max_iter=1000,
        tol=1e-10,
    )

    for node in result:
        assert result[node] == pytest.approx(
            expected[node],
            abs=1e-7,
        )


def test_weighted_graph():
    graph = GraphToolkit()

    graph.add_edge("A", "B", weight=5.0)
    graph.add_edge("A", "C", weight=1.0)
    graph.add_edge("B", "C", weight=2.0)
    graph.add_edge("C", "D", weight=4.0)
    graph.add_edge("D", "A", weight=3.0)

    result = eigenvector_centrality(graph)

    expected = nx.eigenvector_centrality(
        graph.graph,
        weight="weight",
        max_iter=1000,
        tol=1e-10,
    )

    for node in result:
        assert result[node] == pytest.approx(
            expected[node],
            abs=1e-7,
        )


def test_unweighted_mode():
    graph = make_graph()

    result = eigenvector_centrality(graph, weight=None)

    expected = nx.eigenvector_centrality(
        graph.graph,
        weight=None,
        max_iter=1000,
        tol=1e-10,
    )

    for node in result:
        assert result[node] == pytest.approx(
            expected[node],
            abs=1e-7,
        )


def test_missing_weight_attribute_defaults_to_one():
    graph = GraphToolkit()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")

    result = eigenvector_centrality(graph)

    assert all(value > 0 for value in result.values())


@pytest.mark.parametrize(
    "invalid_weight",
    [-1, float("inf"), float("-inf"), float("nan"), True],
)
def test_invalid_weights(invalid_weight):
    graph = GraphToolkit()
    graph.add_edge("A", "B", weight=invalid_weight)

    with pytest.raises(ValueError):
        eigenvector_centrality(graph)


def test_invalid_max_iter():
    graph = make_graph()

    with pytest.raises(ValueError):
        eigenvector_centrality(graph, max_iter=0)


def test_invalid_tolerance():
    graph = make_graph()

    with pytest.raises(ValueError):
        eigenvector_centrality(graph, tol=0)


def test_non_convergence():
    graph = GraphToolkit()

    # Create a long path with a strongly non-uniform structure.
    for node in range(30):
        graph.add_node(node)

    for node in range(29):
        graph.add_edge(node, node + 1)

    with pytest.raises(ValueError, match="failed to converge"):
        eigenvector_centrality(
            graph,
            max_iter=1,
            tol=1e-15,
        )

def test_edgeless_graph():
    graph = GraphToolkit()

    graph.add_node("A")
    graph.add_node("B")
    graph.add_node("C")

    result = eigenvector_centrality(graph)

    expected = 1.0 / math.sqrt(3)

    for value in result.values():
        assert value == pytest.approx(expected)
