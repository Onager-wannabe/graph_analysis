
import pytest

from graph_analysis import GraphToolkit
from graph_analysis._validation import _validate_edge_weights


def make_graph_with_weight(weight):
    graph = GraphToolkit()
    graph.add_edge("A", "B", weight=weight)
    return graph


@pytest.mark.parametrize(
    "weight",
    [0, 1, -1, 1.5, -2.5],
)
def test_accepts_finite_real_weights(weight):
    graph = make_graph_with_weight(weight)

    _validate_edge_weights(graph)


def test_accepts_missing_weight_attribute():
    graph = GraphToolkit()
    graph.graph.add_edge("A", "B")

    _validate_edge_weights(graph)


@pytest.mark.parametrize(
    "weight",
    [True, False, "1", None, 1 + 2j],
)
def test_rejects_non_real_weights(weight):
    graph = make_graph_with_weight(weight)

    with pytest.raises(TypeError):
        _validate_edge_weights(graph)


@pytest.mark.parametrize(
    "weight",
    [float("nan"), float("inf"), float("-inf")],
)
def test_rejects_non_finite_weights(weight):
    graph = make_graph_with_weight(weight)

    with pytest.raises(ValueError):
        _validate_edge_weights(graph)


def test_rejects_negative_weights_when_disallowed():
    graph = make_graph_with_weight(-1)

    with pytest.raises(ValueError):
        _validate_edge_weights(
            graph,
            allow_negative=False,
        )


def test_accepts_negative_weights_when_allowed():
    graph = make_graph_with_weight(-1)

    _validate_edge_weights(
        graph,
        allow_negative=True,
    )


def test_rejects_invalid_allow_negative_argument():
    graph = GraphToolkit()

    with pytest.raises(TypeError):
        _validate_edge_weights(
            graph,
            allow_negative=1,
        )

from fractions import Fraction


def test_validation_accepts_very_large_integer():
    graph = GraphToolkit()
    graph.add_edge("A", "B", weight=10**1000)

    _validate_edge_weights(graph)


def test_validation_accepts_very_large_fraction():
    graph = GraphToolkit()
    graph.add_edge(
        "A",
        "B",
        weight=Fraction(10**1000, 3),
    )

    _validate_edge_weights(graph)
