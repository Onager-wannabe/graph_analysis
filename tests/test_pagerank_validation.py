
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms.pagerank import pagerank
from graph_analysis.algorithms.pagerank_csr import pagerank_csr


IMPLEMENTATIONS = [
    pytest.param(pagerank, id="python"),
    pytest.param(pagerank_csr, id="csr"),
]


@pytest.fixture
def graph():
    g = GraphToolkit(directed=True)
    g.add_edge("A", "B")
    g.add_edge("B", "C")
    g.add_edge("C", "A")
    return g


@pytest.mark.parametrize("algorithm", IMPLEMENTATIONS)
@pytest.mark.parametrize(
    "alpha,error",
    [
        (True, TypeError),
        ("0.85", TypeError),
        (None, TypeError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (float("-inf"), ValueError),
        (-0.1, ValueError),
        (1.0, ValueError),
    ],
)
def test_invalid_alpha(graph, algorithm, alpha, error):
    with pytest.raises(error):
        algorithm(graph, alpha=alpha)


@pytest.mark.parametrize("algorithm", IMPLEMENTATIONS)
@pytest.mark.parametrize(
    "max_iter,error",
    [
        (True, TypeError),
        (1.5, TypeError),
        ("100", TypeError),
        (None, TypeError),
        (0, ValueError),
        (-1, ValueError),
    ],
)
def test_invalid_max_iter(graph, algorithm, max_iter, error):
    with pytest.raises(error):
        algorithm(graph, max_iter=max_iter)


@pytest.mark.parametrize("algorithm", IMPLEMENTATIONS)
@pytest.mark.parametrize(
    "tol,error",
    [
        (True, TypeError),
        ("1e-6", TypeError),
        (None, TypeError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (float("-inf"), ValueError),
        (0.0, ValueError),
        (-1e-6, ValueError),
    ],
)
def test_invalid_tol(graph, algorithm, tol, error):
    with pytest.raises(error):
        algorithm(graph, tol=tol)


@pytest.mark.parametrize("algorithm", IMPLEMENTATIONS)
@pytest.mark.parametrize("value", [1, 0, None, "true"])
def test_invalid_return_info(graph, algorithm, value):
    with pytest.raises(TypeError):
        algorithm(graph, return_info=value)


@pytest.mark.parametrize("algorithm", IMPLEMENTATIONS)
def test_valid_parameters(graph, algorithm):
    result, info = algorithm(graph, return_info=True)

    assert set(result) == {"A", "B", "C"}
    assert sum(result.values()) == pytest.approx(1.0)
    assert info["converged"] is True
    assert info["iterations"] > 0
