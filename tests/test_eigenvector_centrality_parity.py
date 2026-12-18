
from fractions import Fraction

import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import (
    eigenvector_centrality,
    eigenvector_centrality_csr,
)


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("weight", ["weight", None, "cost"])
def test_python_and_csr_parity(directed, weight):
    graph = GraphToolkit(directed=directed)

    graph.add_edge("A", "B", weight=4, cost=2)
    graph.add_edge("B", "C", weight=2, cost=5)
    graph.add_edge("C", "D", weight=3, cost=1)
    graph.add_edge("D", "A", weight=1, cost=3)
    graph.add_edge("A", "C", weight=2, cost=4)

    python_result = eigenvector_centrality(
        graph,
        weight=weight,
        tol=1e-10,
    )

    csr_result = eigenvector_centrality_csr(
        graph,
        weight=weight,
        tol=1e-10,
    )

    assert python_result.keys() == csr_result.keys()

    for node in graph.nodes():
        assert python_result[node] == pytest.approx(
            csr_result[node],
            abs=1e-9,
        )


@pytest.mark.parametrize(
    "algorithm",
    [
        eigenvector_centrality,
        eigenvector_centrality_csr,
    ],
)
def test_return_info(algorithm):
    graph = GraphToolkit()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")

    result = algorithm(graph)
    info_result, iterations = algorithm(
        graph,
        return_info=True,
    )

    assert isinstance(result, dict)
    assert info_result == pytest.approx(result)
    assert iterations > 0


@pytest.mark.parametrize(
    "algorithm",
    [
        eigenvector_centrality,
        eigenvector_centrality_csr,
    ],
)
def test_return_info_empty_graph(algorithm):
    graph = GraphToolkit()

    assert algorithm(graph) == {}

    result, iterations = algorithm(
        graph,
        return_info=True,
    )

    assert result == {}
    assert iterations == 0

@pytest.mark.parametrize(
    "algorithm",
    [
        eigenvector_centrality,
        eigenvector_centrality_csr,
    ],
)
def test_fraction_weights(algorithm):
    graph = GraphToolkit()

    graph.add_edge("A", "B", weight=Fraction(1, 2))
    graph.add_edge("B", "C", weight=Fraction(3, 2))
    graph.add_edge("C", "A", weight=Fraction(2, 1))

    result = algorithm(graph)

    assert set(result) == {"A", "B", "C"}
    assert all(value >= 0 for value in result.values())


@pytest.mark.parametrize(
    "algorithm",
    [
        eigenvector_centrality,
        eigenvector_centrality_csr,
    ],
)
def test_invalid_return_info(algorithm):
    graph = GraphToolkit()
    graph.add_edge("A", "B")

    with pytest.raises(ValueError, match="return_info"):
        algorithm(graph, return_info=1)


@pytest.mark.parametrize(
    "weight",
    [
        True,
        "invalid",
        None,
        1 + 2j,
        float("nan"),
        float("inf"),
        float("-inf"),
        -1,
        10**1000,
    ],
)
@pytest.mark.parametrize(
    "algorithm",
    [
        eigenvector_centrality,
        eigenvector_centrality_csr,
    ],
)
def test_invalid_weights_are_rejected_consistently(
    algorithm,
    weight,
):
    graph = GraphToolkit()
    graph.add_edge("A", "B", weight=weight)

    with pytest.raises(ValueError):
        algorithm(graph)


@pytest.mark.parametrize(
    "weight",
    [
        123,
        True,
        [],
        {},
        1.5,
    ],
)
@pytest.mark.parametrize(
    "algorithm",
    [
        eigenvector_centrality,
        eigenvector_centrality_csr,
    ],
)
def test_invalid_weight_parameter(algorithm, weight):
    graph = GraphToolkit()
    graph.add_edge("A", "B")

    with pytest.raises(ValueError, match="weight"):
        algorithm(graph, weight=weight)
