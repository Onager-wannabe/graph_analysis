import pytest
from math import inf

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import dijkstra, reconstruct_path


def create_test_graph():
    g = GraphToolkit()

    g.add_edge("A", "B", weight=4)
    g.add_edge("A", "C", weight=2)
    g.add_edge("B", "C", weight=1)
    g.add_edge("B", "D", weight=5)
    g.add_edge("C", "D", weight=8)
    g.add_edge("C", "E", weight=10)
    g.add_edge("D", "E", weight=2)

    return g


def test_dijkstra_distances():
    g = create_test_graph()

    distances, _ = dijkstra(g, "A")

    assert distances["A"] == 0
    assert distances["B"] == 3
    assert distances["C"] == 2
    assert distances["D"] == 8
    assert distances["E"] == 10


def test_dijkstra_path():
    g = create_test_graph()

    distances, predecessors = dijkstra(g, "A")

    path = reconstruct_path(predecessors, "A", "E")

    assert path == ["A", "C", "B", "D", "E"]
    assert distances["E"] == 10


def test_dijkstra_unreachable_node():
    g = create_test_graph()
    g.add_node("X")

    distances, predecessors = dijkstra(g, "A")

    assert distances["X"] == inf
    assert reconstruct_path(predecessors, "A", "X") == []


def test_dijkstra_negative_weight():
    g = GraphToolkit()
    g.add_edge("A", "B", weight=-1)

    with pytest.raises(ValueError):
        dijkstra(g, "A")


def test_dijkstra_unknown_start():
    g = create_test_graph()

    with pytest.raises(ValueError):
        dijkstra(g, "X")
