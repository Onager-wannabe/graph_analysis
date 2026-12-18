
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import strongly_connected_components


def make_graph(edges, nodes=()):
    graph = GraphToolkit(directed=True)

    for node in nodes:
        graph.add_node(node)

    for source, target in edges:
        graph.add_edge(source, target)

    return graph


def normalise(components):
    return {frozenset(component) for component in components}


def test_single_strongly_connected_component():
    graph = make_graph([
        ("A", "B"),
        ("B", "C"),
        ("C", "A"),
    ])

    result = strongly_connected_components(graph)

    assert normalise(result) == {
        frozenset({"A", "B", "C"})
    }


def test_multiple_components():
    graph = make_graph([
        ("A", "B"),
        ("B", "A"),
        ("B", "C"),
        ("C", "D"),
        ("D", "C"),
        ("D", "E"),
        ("E", "F"),
        ("F", "E"),
    ])

    result = strongly_connected_components(graph)

    assert normalise(result) == {
        frozenset({"A", "B"}),
        frozenset({"C", "D"}),
        frozenset({"E", "F"}),
    }


def test_isolated_nodes():
    graph = make_graph([], nodes=["A", "B", "C"])

    result = strongly_connected_components(graph)

    assert normalise(result) == {
        frozenset({"A"}),
        frozenset({"B"}),
        frozenset({"C"}),
    }


def test_empty_graph():
    graph = GraphToolkit(directed=True)

    assert strongly_connected_components(graph) == []


def test_one_way_edges():
    graph = make_graph([
        ("A", "B"),
        ("B", "C"),
        ("C", "D"),
    ])

    result = strongly_connected_components(graph)

    assert normalise(result) == {
        frozenset({"A"}),
        frozenset({"B"}),
        frozenset({"C"}),
        frozenset({"D"}),
    }


def test_self_loop():
    graph = make_graph([
        ("A", "A"),
        ("A", "B"),
        ("B", "B"),
    ])

    result = strongly_connected_components(graph)

    assert normalise(result) == {
        frozenset({"A"}),
        frozenset({"B"}),
    }


def test_mixed_node_types():
    graph = make_graph([
        (1, "A"),
        ("A", 1),
        ("A", (2, 3)),
    ])

    result = strongly_connected_components(graph)

    assert normalise(result) == {
        frozenset({1, "A"}),
        frozenset({(2, 3)}),
    }


def test_undirected_graph_raises():
    graph = GraphToolkit(directed=False)

    with pytest.raises(ValueError):
        strongly_connected_components(graph)


def test_large_graph_without_recursion():
    edges = [
        (i, i + 1)
        for i in range(2000)
    ]

    graph = make_graph(edges)

    result = strongly_connected_components(graph)

    assert len(result) == 2001
    assert all(len(component) == 1 for component in result)


def test_large_strongly_connected_component():
    size = 2000

    edges = [
        (i, i + 1)
        for i in range(size - 1)
    ]
    edges.append((size - 1, 0))

    graph = make_graph(edges)

    result = strongly_connected_components(graph)

    assert len(result) == 1
    assert len(result[0]) == size
