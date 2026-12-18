
import networkx as nx
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import PageRankEngine


def make_graph(directed=False, edges=(), nodes=()):
    graph = GraphToolkit(directed=directed)

    for node in nodes:
        graph.add_node(node)

    for source, target in edges:
        graph.add_edge(source, target)

    return graph


def assert_rankings_equal(actual, expected, tolerance=1e-10):
    assert set(actual) == set(expected)

    for node in actual:
        assert actual[node] == pytest.approx(
            expected[node], abs=tolerance
        )


@pytest.mark.parametrize("directed", [False, True])
def test_engine_matches_networkx(directed):
    graph = make_graph(
        directed=directed,
        nodes=range(6),
        edges=[
            (0, 1),
            (0, 2),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
        ],
    )

    engine = PageRankEngine(graph)

    for alpha in (0.70, 0.85, 0.95):
        actual = engine.calculate(
            alpha=alpha,
            tol=1e-10,
            max_iter=1000,
        )
        expected = nx.pagerank(
            graph.graph,
            alpha=alpha,
            tol=1e-10,
            max_iter=1000,
        )

        assert_rankings_equal(actual, expected)


def test_empty_graph():
    graph = make_graph()
    engine = PageRankEngine(graph)

    assert engine.calculate() == {}

    scores, info = engine.calculate(return_info=True)

    assert scores == {}
    assert info["iterations"] == 0
    assert info["converged"] is True


def test_graph_without_edges():
    graph = make_graph(nodes=range(5))
    engine = PageRankEngine(graph)

    scores = engine.calculate()

    assert set(scores) == set(range(5))

    for score in scores.values():
        assert score == pytest.approx(0.2)

    assert sum(scores.values()) == pytest.approx(1.0)


def test_dangling_nodes():
    graph = make_graph(
        directed=True,
        nodes=range(4),
        edges=[(0, 1), (1, 2)],
    )

    engine = PageRankEngine(graph)
    scores = engine.calculate(
        tol=1e-10,
        max_iter=1000,
    )
    expected = nx.pagerank(
        graph.graph,
        tol=1e-10,
        max_iter=1000,
    )

    assert_rankings_equal(scores, expected)
    assert sum(scores.values()) == pytest.approx(1.0)


def test_self_loops():
    graph = make_graph(
        directed=True,
        nodes=range(3),
        edges=[(0, 0), (0, 1), (1, 2), (2, 2)],
    )

    engine = PageRankEngine(graph)
    actual = engine.calculate(
        tol=1e-10,
        max_iter=1000,
    )
    expected = nx.pagerank(
        graph.graph,
        tol=1e-10,
        max_iter=1000,
    )

    assert_rankings_equal(actual, expected)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": -0.1},
        {"alpha": 1.0},
        {"alpha": 1.5},
        {"max_iter": 0},
        {"tol": 0},
        {"tol": -1e-6},
    ],
)
def test_invalid_parameters(kwargs):
    graph = make_graph(nodes=[0, 1], edges=[(0, 1)])
    engine = PageRankEngine(graph)

    with pytest.raises(ValueError):
        engine.calculate(**kwargs)


def test_non_convergence():
    graph = make_graph(
        directed=True,
        nodes=range(5),
        edges=[
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
        ],
    )

    engine = PageRankEngine(graph)

    with pytest.raises(RuntimeError):
        engine.calculate(
            alpha=0.85,
            max_iter=1,
            tol=1e-12,
        )


def test_return_info():
    graph = make_graph(
        directed=True,
        nodes=range(3),
        edges=[(0, 1), (1, 2), (2, 0)],
    )

    engine = PageRankEngine(graph)
    scores, info = engine.calculate(return_info=True)

    assert len(scores) == 3
    assert info["converged"] is True
    assert info["iterations"] > 0
    assert info["error"] >= 0


def test_engine_uses_graph_snapshot():
    graph = make_graph(
        directed=True,
        nodes=[0, 1, 2],
        edges=[(0, 1), (1, 2)],
    )
    engine = PageRankEngine(graph)

    before = engine.calculate()

    graph.add_edge(2, 0)
    graph.add_node(3)

    after = engine.calculate()

    assert after == before
    assert set(after) == {0, 1, 2}
