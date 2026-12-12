import pytest
from math import inf

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import (
    bellman_ford,
    reconstruct_path,
)


def create_test_graph():
    g = GraphToolkit(directed=True)

    g.add_edge("A", "B", weight=4)
    g.add_edge("A", "C", weight=5)
    g.add_edge("B", "C", weight=-2)
    g.add_edge("B", "D", weight=6)
    g.add_edge("C", "D", weight=3)
    g.add_edge("D", "E", weight=2)

    return g


def test_bellman_ford_distances():
    g = create_test_graph()

    distances, _ = bellman_ford(g, "A")

    assert distances["A"] == 0
    assert distances["B"] == 4
    assert distances["C"] == 2
    assert distances["D"] == 5
    assert distances["E"] == 7


def test_bellman_ford_path():
    g = create_test_graph()

    distances, predecessors = bellman_ford(g, "A")

    path = reconstruct_path(predecessors, "A", "E")

    assert path == ["A", "B", "C", "D", "E"]
    assert distances["E"] == 7


def test_bellman_ford_negative_edge():
    g = GraphToolkit(directed=True)

    g.add_edge("A", "B", weight=3)
    g.add_edge("A", "C", weight=10)
    g.add_edge("B", "C", weight=-5)

    distances, _ = bellman_ford(g, "A")

    assert distances["C"] == -2


def test_bellman_ford_unreachable_node():
    g = create_test_graph()
    g.add_node("X")

    distances, predecessors = bellman_ford(g, "A")

    assert distances["X"] == inf
    assert reconstruct_path(predecessors, "A", "X") == []


def test_bellman_ford_negative_cycle():
    g = GraphToolkit(directed=True)

    g.add_edge("A", "B", weight=1)
    g.add_edge("B", "C", weight=-2)
    g.add_edge("C", "A", weight=-2)

    with pytest.raises(ValueError, match="negative-weight cycle"):
        bellman_ford(g, "A")


def test_bellman_ford_unreachable_negative_cycle():
    g = GraphToolkit(directed=True)

    g.add_edge("A", "B", weight=2)

    g.add_edge("X", "Y", weight=-2)
    g.add_edge("Y", "X", weight=-2)

    distances, _ = bellman_ford(g, "A")

    assert distances["A"] == 0
    assert distances["B"] == 2
    assert distances["X"] == inf


def test_bellman_ford_unknown_start():
    g = create_test_graph()

    with pytest.raises(ValueError):
        bellman_ford(g, "X")
