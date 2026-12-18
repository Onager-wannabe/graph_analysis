
import pytest

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.cycle_detection import (
    has_cycle,
    find_cycle,
)


def make_graph(edges, directed=False):
    graph = GraphToolkit(directed=directed)

    for source, target in edges:
        graph.add_edge(source, target)

    return graph


def validate_cycle(graph, cycle):
    assert cycle is not None
    assert len(cycle) >= 2
    assert cycle[0] == cycle[-1]

    for source, target in zip(cycle, cycle[1:]):
        if graph.is_directed():
            assert graph.graph.has_edge(source, target)
        else:
            assert (
                graph.graph.has_edge(source, target)
                or graph.graph.has_edge(target, source)
            )


def test_empty_graph():
    graph = GraphToolkit()

    assert has_cycle(graph) is False
    assert find_cycle(graph) is None


def test_single_node():
    graph = GraphToolkit()
    graph.add_node("A")

    assert has_cycle(graph) is False
    assert find_cycle(graph) is None


def test_self_loop_undirected():
    graph = make_graph([("A", "A")])

    assert has_cycle(graph) is True
    assert find_cycle(graph) == ["A", "A"]


def test_self_loop_directed():
    graph = make_graph([("A", "A")], directed=True)

    assert has_cycle(graph) is True
    assert find_cycle(graph) == ["A", "A"]


def test_undirected_tree():
    graph = make_graph([
        ("A", "B"),
        ("A", "C"),
        ("B", "D"),
        ("B", "E"),
    ])

    assert has_cycle(graph) is False
    assert find_cycle(graph) is None


def test_undirected_triangle():
    graph = make_graph([
        ("A", "B"),
        ("B", "C"),
        ("C", "A"),
    ])

    assert has_cycle(graph) is True
    validate_cycle(graph, find_cycle(graph))


def test_directed_acyclic_graph():
    graph = make_graph([
        ("A", "B"),
        ("A", "C"),
        ("B", "D"),
        ("C", "D"),
    ], directed=True)

    assert has_cycle(graph) is False
    assert find_cycle(graph) is None


def test_directed_cycle():
    graph = make_graph([
        ("A", "B"),
        ("B", "C"),
        ("C", "A"),
    ], directed=True)

    assert has_cycle(graph) is True
    validate_cycle(graph, find_cycle(graph))


def test_directed_cross_edge_is_not_cycle():
    graph = make_graph([
        ("A", "B"),
        ("A", "C"),
        ("B", "C"),
    ], directed=True)

    assert has_cycle(graph) is False
    assert find_cycle(graph) is None


def test_disconnected_graph_with_cycle():
    graph = make_graph([
        ("A", "B"),
        ("C", "D"),
        ("D", "E"),
        ("E", "C"),
    ])

    assert has_cycle(graph) is True
    validate_cycle(graph, find_cycle(graph))


def test_long_directed_cycle():
    graph = GraphToolkit(directed=True)

    node_count = 2000

    for node in range(node_count - 1):
        graph.add_edge(node, node + 1)

    graph.add_edge(node_count - 1, 0)

    assert has_cycle(graph) is True

    cycle = find_cycle(graph)
    validate_cycle(graph, cycle)
    assert len(cycle) == node_count + 1


def test_long_acyclic_path():
    graph = GraphToolkit(directed=True)

    node_count = 2000

    for node in range(node_count - 1):
        graph.add_edge(node, node + 1)

    assert has_cycle(graph) is False
    assert find_cycle(graph) is None

def test_directed_cycle_with_incoming_path():
    graph = make_graph([
        ("A", "B"),
        ("B", "C"),
        ("C", "D"),
        ("D", "E"),
        ("E", "C"),
    ], directed=True)

    cycle = find_cycle(graph)

    assert has_cycle(graph)
    validate_cycle(graph, cycle)

    assert "A" not in cycle
    assert "B" not in cycle


def test_mixed_node_types():
    graph = make_graph([
        (1, "A"),
        ("A", (2, 3)),
        ((2, 3), 1),
    ])

    assert has_cycle(graph) is True
    validate_cycle(graph, find_cycle(graph))


def test_disconnected_acyclic_graph():
    graph = make_graph([
        ("A", "B"),
        ("C", "D"),
        ("D", "E"),
    ])

    assert has_cycle(graph) is False
    assert find_cycle(graph) is None
