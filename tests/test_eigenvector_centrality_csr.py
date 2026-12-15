
import pytest
import networkx as nx

from graph_analysis import GraphToolkit
from graph_analysis.algorithms.eigenvector_centrality import (
    eigenvector_centrality,
)
from graph_analysis.algorithms.eigenvector_centrality_csr import (
    eigenvector_centrality_csr,
)


def make_graph(nx_graph):
    graph = GraphToolkit(directed=nx_graph.is_directed())

    for node in nx_graph.nodes():
        graph.add_node(node)

    for u, v, data in nx_graph.edges(data=True):
        graph.add_edge(u, v, **data)

    return graph


@pytest.mark.parametrize(
    "directed",
    [False, True],
)
def test_matches_networkx(directed):
    nx_graph = nx.gnp_random_graph(
        100,
        0.08,
        seed=42,
        directed=directed,
    )

    graph = make_graph(nx_graph)

    result = eigenvector_centrality_csr(graph)
    expected = nx.eigenvector_centrality(
        nx_graph,
        max_iter=20000,
        tol=1e-8,
    )

    for node in nx_graph.nodes():
        assert result[node] == pytest.approx(
            expected[node],
            abs=1e-7,
        )


def test_matches_python_implementation():
    nx_graph = nx.gnp_random_graph(
        100,
        0.08,
        seed=123,
    )

    graph = make_graph(nx_graph)

    expected = eigenvector_centrality(graph)
    result = eigenvector_centrality_csr(graph)

    for node in graph.nodes():
        assert result[node] == pytest.approx(
            expected[node],
            abs=1e-7,
        )


def test_weighted_graph():
    graph = GraphToolkit()

    graph.add_edge("A", "B", weight=5.0)
    graph.add_edge("B", "C", weight=2.0)
    graph.add_edge("A", "C", weight=0.5)

    result = eigenvector_centrality_csr(graph)

    expected = nx.eigenvector_centrality(
        graph.graph,
        weight="weight",
        max_iter=20000,
        tol=1e-8,
    )

    for node in graph.nodes():
        assert result[node] == pytest.approx(
            expected[node],
            abs=1e-7,
        )


def test_return_info():
    graph = GraphToolkit()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")

    result, iterations = eigenvector_centrality_csr(
        graph,
        return_info=True,
    )

    assert set(result) == {"A", "B", "C"}
    assert iterations > 0


def test_empty_graph():
    graph = GraphToolkit()

    assert eigenvector_centrality_csr(graph) == {}


def test_invalid_weight():
    graph = GraphToolkit()
    graph.add_edge("A", "B", weight=-1)

    with pytest.raises(ValueError):
        eigenvector_centrality_csr(graph)


def test_non_convergence():
    graph = GraphToolkit()

    for i in range(30):
        graph.add_edge(i, i + 1)

    with pytest.raises(ValueError):
        eigenvector_centrality_csr(
            graph,
            max_iter=1,
            tol=1e-15,
        )


def test_unweighted_graph():
    graph = GraphToolkit()
    graph.add_edge("A", "B", weight=100)
    graph.add_edge("B", "C", weight=1)

    result = eigenvector_centrality_csr(graph, weight=None)
    expected = eigenvector_centrality(graph, weight=None)

    for node in graph.nodes():
        assert result[node] == pytest.approx(
            expected[node],
            abs=1e-8,
        )


def test_missing_weight_attribute():
    graph = GraphToolkit()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")

    result = eigenvector_centrality_csr(graph)
    expected = eigenvector_centrality(graph)

    for node in graph.nodes():
        assert result[node] == pytest.approx(
            expected[node],
            abs=1e-8,
        )


def test_isolated_node():
    graph = GraphToolkit()
    graph.add_edge("A", "B")
    graph.add_node("C")

    result = eigenvector_centrality_csr(graph)

    assert result["C"] == pytest.approx(0.0, abs=1e-7)


def test_edgeless_graph():
    graph = GraphToolkit()

    for node in range(5):
        graph.add_node(node)

    result = eigenvector_centrality_csr(graph)

    assert all(
        value == pytest.approx(1 / (5 ** 0.5))
        for value in result.values()
    )


def test_self_loop():
    graph = GraphToolkit()
    graph.add_edge("A", "A", weight=3.0)
    graph.add_edge("A", "B", weight=1.0)
    graph.add_edge("B", "C", weight=2.0)

    result = eigenvector_centrality_csr(graph)

    expected = nx.eigenvector_centrality(
        graph.graph,
        weight="weight",
        max_iter=20000,
        tol=1e-8,
    )

    for node in graph.nodes():
        assert result[node] == pytest.approx(
            expected[node],
            abs=1e-7,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iter": 0},
        {"max_iter": -1},
        {"max_iter": True},
        {"tol": 0},
        {"tol": -1},
        {"tol": float("inf")},
        {"tol": float("nan")},
        {"tol": True},
    ],
)
def test_invalid_parameters(kwargs):
    graph = GraphToolkit()
    graph.add_edge("A", "B")

    with pytest.raises(ValueError):
        eigenvector_centrality_csr(graph, **kwargs)


@pytest.mark.parametrize(
    "weight",
    [
        -1,
        float("inf"),
        float("nan"),
        True,
        "invalid",
    ],
)
def test_invalid_edge_weights(weight):
    graph = GraphToolkit()
    graph.add_edge("A", "B", weight=weight)

    with pytest.raises(ValueError):
        eigenvector_centrality_csr(graph)
