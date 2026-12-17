
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import (
    floyd_warshall,
    floyd_warshall_numpy,
    reconstruct_all_pairs_path,
)


def create_test_graph():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B", weight=3)
    graph.add_edge("A", "C", weight=10)
    graph.add_edge("B", "C", weight=2)
    graph.add_edge("C", "D", weight=1)
    graph.add_edge("B", "D", weight=8)

    return graph


def test_numpy_matches_original():
    graph = create_test_graph()

    expected_distances, _ = floyd_warshall(graph)
    actual_distances, _ = floyd_warshall_numpy(graph)

    assert actual_distances == expected_distances


def test_numpy_path_reconstruction():
    graph = create_test_graph()

    _, next_hop = floyd_warshall_numpy(graph)

    path = reconstruct_all_pairs_path(
        next_hop, "A", "D"
    )

    assert path == ["A", "B", "C", "D"]


def test_numpy_unreachable_node():
    graph = create_test_graph()
    graph.add_node("E")

    distances, next_hop = floyd_warshall_numpy(graph)

    assert distances["A"]["E"] == float("inf")

    path = reconstruct_all_pairs_path(
        next_hop, "A", "E"
    )

    assert path == []


def test_numpy_negative_edge():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B", weight=4)
    graph.add_edge("B", "C", weight=-2)
    graph.add_edge("A", "C", weight=5)

    distances, _ = floyd_warshall_numpy(graph)

    assert distances["A"]["C"] == 2


def test_numpy_negative_cycle():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B", weight=1)
    graph.add_edge("B", "C", weight=-3)
    graph.add_edge("C", "A", weight=1)

    with pytest.raises(ValueError, match="negative-weight cycle"):
        floyd_warshall_numpy(graph)


def test_numpy_self_loop():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "A", weight=5)
    graph.add_edge("A", "B", weight=3)
    graph.add_edge("B", "C", weight=2)

    distances, _ = floyd_warshall_numpy(graph)

    # A path from a node to itself has distance zero
    # when there is no negative cycle.
    assert distances["A"]["A"] == 0
    assert distances["A"]["B"] == 3
    assert distances["A"]["C"] == 5


def test_numpy_undirected_graph():
    graph = GraphToolkit(directed=False)

    graph.add_edge(1, 2, weight=4)
    graph.add_edge(2, 3, weight=2)
    graph.add_edge(1, 3, weight=10)

    distances, _ = floyd_warshall_numpy(graph)

    assert distances[1][3] == 6
    assert distances[3][1] == 6


def test_numpy_mixed_node_labels():
    graph = GraphToolkit(directed=True)

    graph.add_edge("start", 42, weight=3)
    graph.add_edge(42, ("end", 1), weight=4)

    distances, next_hop = floyd_warshall_numpy(graph)

    assert distances["start"][("end", 1)] == 7

    path = reconstruct_all_pairs_path(
        next_hop, "start", ("end", 1)
    )

    assert path == ["start", 42, ("end", 1)]


def test_numpy_matches_original_with_negative_edges():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B", weight=4)
    graph.add_edge("A", "C", weight=10)
    graph.add_edge("B", "C", weight=-2)
    graph.add_edge("C", "D", weight=3)
    graph.add_edge("B", "D", weight=8)

    expected, _ = floyd_warshall(graph)
    actual, _ = floyd_warshall_numpy(graph)

    assert actual == expected
