
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import prim


def create_weighted_graph():
    graph = GraphToolkit(directed=False)

    graph.add_edge("A", "B", weight=4)
    graph.add_edge("A", "C", weight=3)
    graph.add_edge("B", "C", weight=1)
    graph.add_edge("B", "D", weight=2)
    graph.add_edge("C", "D", weight=4)
    graph.add_edge("C", "E", weight=2)
    graph.add_edge("D", "E", weight=3)

    return graph


def test_prim_total_weight():
    graph = create_weighted_graph()
    edges, total_weight = prim(graph)

    assert total_weight == 8
    assert len(edges) == 4


def test_prim_connectivity():
    graph = create_weighted_graph()
    edges, _ = prim(graph)

    result = GraphToolkit(directed=False)

    for source, target, weight in edges:
        result.add_edge(source, target, weight=weight)

    assert result.is_connected()


def test_prim_no_cycles():
    graph = create_weighted_graph()
    edges, _ = prim(graph)

    assert len(edges) == graph.number_of_nodes() - 1


def test_prim_disconnected_graph():
    graph = GraphToolkit(directed=False)

    graph.add_edge("A", "B", weight=1)
    graph.add_edge("B", "C", weight=2)
    graph.add_edge("D", "E", weight=3)
    graph.add_node("F")

    edges, total_weight = prim(graph)

    assert total_weight == 6
    assert len(edges) == 3


def test_prim_negative_weights():
    graph = GraphToolkit(directed=False)

    graph.add_edge("A", "B", weight=-2)
    graph.add_edge("B", "C", weight=3)
    graph.add_edge("A", "C", weight=1)

    edges, total_weight = prim(graph)

    assert total_weight == -1
    assert len(edges) == 2


def test_prim_single_node():
    graph = GraphToolkit(directed=False)
    graph.add_node("A")

    edges, total_weight = prim(graph)

    assert edges == []
    assert total_weight == 0


def test_prim_empty_graph():
    graph = GraphToolkit(directed=False)

    edges, total_weight = prim(graph)

    assert edges == []
    assert total_weight == 0


def test_prim_directed_graph_rejected():
    graph = GraphToolkit(directed=True)
    graph.add_edge("A", "B", weight=1)

    with pytest.raises(ValueError, match="undirected"):
        prim(graph)


def test_prim_equal_weights():
    graph = GraphToolkit(directed=False)

    graph.add_edge("A", "B", weight=1)
    graph.add_edge("A", "C", weight=1)
    graph.add_edge("B", "C", weight=1)

    edges, total_weight = prim(graph)

    assert total_weight == 2
    assert len(edges) == 2


def test_prim_mixed_node_types():
    graph = GraphToolkit(directed=False)

    graph.add_edge("A", 1, weight=2)
    graph.add_edge(1, ("B",), weight=3)
    graph.add_edge("A", ("B",), weight=4)

    edges, total_weight = prim(graph)

    assert total_weight == 5
    assert len(edges) == 2


def test_prim_default_weight():
    graph = GraphToolkit(directed=False)

    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("A", "C", weight=5)

    edges, total_weight = prim(graph)

    assert total_weight == 2
    assert len(edges) == 2
