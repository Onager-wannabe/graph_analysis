
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import (
    articulation_points_and_bridges,
)


def make_graph(edges, nodes=()):
    graph = GraphToolkit(directed=False)

    for node in nodes:
        graph.add_node(node)

    for source, target in edges:
        graph.add_edge(source, target)

    return graph


def normalise_bridges(bridges):
    return {frozenset(edge) for edge in bridges}


def test_simple_path():
    graph = make_graph([
        ("A", "B"),
        ("B", "C"),
        ("C", "D"),
    ])

    points, bridges = articulation_points_and_bridges(graph)

    assert points == {"B", "C"}
    assert normalise_bridges(bridges) == {
        frozenset({"A", "B"}),
        frozenset({"B", "C"}),
        frozenset({"C", "D"}),
    }


def test_cycle_has_no_articulation_points_or_bridges():
    graph = make_graph([
        ("A", "B"),
        ("B", "C"),
        ("C", "D"),
        ("D", "A"),
    ])

    points, bridges = articulation_points_and_bridges(graph)

    assert points == set()
    assert bridges == []


def test_star_graph():
    graph = make_graph([
        ("A", "B"),
        ("A", "C"),
        ("A", "D"),
        ("A", "E"),
    ])

    points, bridges = articulation_points_and_bridges(graph)

    assert points == {"A"}
    assert normalise_bridges(bridges) == {
        frozenset({"A", "B"}),
        frozenset({"A", "C"}),
        frozenset({"A", "D"}),
        frozenset({"A", "E"}),
    }


def test_cycle_with_tail():
    graph = make_graph([
        ("A", "B"),
        ("B", "C"),
        ("C", "A"),
        ("C", "D"),
        ("D", "E"),
    ])

    points, bridges = articulation_points_and_bridges(graph)

    assert points == {"C", "D"}
    assert normalise_bridges(bridges) == {
        frozenset({"C", "D"}),
        frozenset({"D", "E"}),
    }


def test_disconnected_graph():
    graph = make_graph([
        ("A", "B"),
        ("B", "C"),
        ("D", "E"),
    ])

    points, bridges = articulation_points_and_bridges(graph)

    assert points == {"B"}
    assert normalise_bridges(bridges) == {
        frozenset({"A", "B"}),
        frozenset({"B", "C"}),
        frozenset({"D", "E"}),
    }


def test_isolated_nodes():
    graph = make_graph([], nodes=["A", "B", "C"])

    points, bridges = articulation_points_and_bridges(graph)

    assert points == set()
    assert bridges == []


def test_empty_graph():
    graph = GraphToolkit(directed=False)

    assert articulation_points_and_bridges(graph) == (set(), [])


def test_mixed_node_types():
    graph = make_graph([
        (1, "A"),
        ("A", (2, 3)),
    ])

    points, bridges = articulation_points_and_bridges(graph)

    assert points == {"A"}
    assert normalise_bridges(bridges) == {
        frozenset({1, "A"}),
        frozenset({"A", (2, 3)}),
    }


def test_directed_graph_raises():
    graph = GraphToolkit(directed=True)
    graph.add_edge("A", "B")

    with pytest.raises(ValueError):
        articulation_points_and_bridges(graph)


def test_large_chain_without_recursion():
    edges = [
        (i, i + 1)
        for i in range(2000)
    ]

    graph = make_graph(edges)

    points, bridges = articulation_points_and_bridges(graph)

    assert len(points) == 1999
    assert len(bridges) == 2000
