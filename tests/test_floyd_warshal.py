import pytest
from math import inf

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import (
    floyd_warshall,
    reconstruct_all_pairs_path,
)


def create_test_graph():
    g = GraphToolkit(directed=True)

    g.add_edge("A", "B", weight=3)
    g.add_edge("A", "C", weight=10)
    g.add_edge("B", "C", weight=2)
    g.add_edge("B", "D", weight=8)
    g.add_edge("C", "D", weight=1)
    g.add_edge("D", "E", weight=4)

    return g


def test_floyd_warshall_distances():
    g = create_test_graph()

    distances, _ = floyd_warshall(g)

    assert distances["A"]["A"] == 0
    assert distances["A"]["B"] == 3
    assert distances["A"]["C"] == 5
    assert distances["A"]["D"] == 6
    assert distances["A"]["E"] == 10

    assert distances["B"]["E"] == 7
    assert distances["C"]["E"] == 5


def test_floyd_warshall_path():
    g = create_test_graph()

    _, next_hop = floyd_warshall(g)

    path = reconstruct_all_pairs_path(
        next_hop, "A", "E"
    )

    assert path == ["A", "B", "C", "D", "E"]


def test_floyd_warshall_negative_edge():
    g = GraphToolkit(directed=True)

    g.add_edge("A", "B", weight=4)
    g.add_edge("A", "C", weight=5)
    g.add_edge("B", "C", weight=-3)

    distances, _ = floyd_warshall(g)

    assert distances["A"]["C"] == 1


def test_floyd_warshall_unreachable_node():
    g = create_test_graph()
    g.add_node("X")

    distances, next_hop = floyd_warshall(g)

    assert distances["A"]["X"] == inf
    assert reconstruct_all_pairs_path(
        next_hop, "A", "X"
    ) == []


def test_floyd_warshall_negative_cycle():
    g = GraphToolkit(directed=True)

    g.add_edge("A", "B", weight=1)
    g.add_edge("B", "C", weight=-3)
    g.add_edge("C", "A", weight=1)

    with pytest.raises(ValueError, match="negative-weight cycle"):
        floyd_warshall(g)


def test_floyd_warshall_undirected():
    g = GraphToolkit()

    g.add_edge("A", "B", weight=5)
    g.add_edge("B", "C", weight=3)

    distances, _ = floyd_warshall(g)

    assert distances["A"]["C"] == 8
    assert distances["C"]["A"] == 8


def test_floyd_warshall_unknown_nodes():
    g = create_test_graph()

    _, next_hop = floyd_warshall(g)

    assert reconstruct_all_pairs_path(
        next_hop, "X", "A"
    ) == []
