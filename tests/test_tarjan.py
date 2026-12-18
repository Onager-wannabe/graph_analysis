
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import tarjan


def make_graph(edges, nodes=()):
    graph = GraphToolkit(directed=True)

    for node in nodes:
        graph.add_node(node)

    for source, target in edges:
        graph.add_edge(source, target)

    return graph


def normalise(components):
    return {frozenset(component) for component in components}


def test_single_component():
    graph = make_graph([
        ("A", "B"),
        ("B", "C"),
        ("C", "A"),
    ])

    assert normalise(tarjan(graph)) == {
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

    assert normalise(tarjan(graph)) == {
        frozenset({"A", "B"}),
        frozenset({"C", "D"}),
        frozenset({"E", "F"}),
    }


def test_isolated_nodes():
    graph = make_graph([], nodes=["A", "B", "C"])

    assert normalise(tarjan(graph)) == {
        frozenset({"A"}),
        frozenset({"B"}),
        frozenset({"C"}),
    }


def test_empty_graph():
    graph = GraphToolkit(directed=True)

    assert tarjan(graph) == []


def test_one_way_edges():
    graph = make_graph([
        ("A", "B"),
        ("B", "C"),
        ("C", "D"),
    ])

    assert normalise(tarjan(graph)) == {
        frozenset({"A"}),
        frozenset({"B"}),
        frozenset({"C"}),
        frozenset({"D"}),
    }


def test_self_loops():
    graph = make_graph([
        ("A", "A"),
        ("A", "B"),
        ("B", "B"),
    ])

    assert normalise(tarjan(graph)) == {
        frozenset({"A"}),
        frozenset({"B"}),
    }


def test_mixed_node_types():
    graph = make_graph([
        (1, "A"),
        ("A", 1),
        ("A", (2, 3)),
    ])

    assert normalise(tarjan(graph)) == {
        frozenset({1, "A"}),
        frozenset({(2, 3)}),
    }


def test_undirected_graph_raises():
    graph = GraphToolkit(directed=False)

    with pytest.raises(ValueError):
        tarjan(graph)


def test_large_graph_without_recursion():
    edges = [
        (i, i + 1)
        for i in range(2000)
    ]

    graph = make_graph(edges)

    result = tarjan(graph)

    assert len(result) == 2001
    assert all(len(component) == 1 for component in result)


def test_edge_between_completed_components():
    graph = make_graph([
        ("A", "B"),
        ("B", "A"),
        ("C", "D"),
        ("D", "C"),
        ("A", "C"),
    ])

    assert normalise(tarjan(graph)) == {
        frozenset({"A", "B"}),
        frozenset({"C", "D"}),
    }


def test_large_strongly_connected_component():
    size = 2000

    edges = [
        (i, i + 1)
        for i in range(size - 1)
    ]
    edges.append((size - 1, 0))

    graph = make_graph(edges)

    result = tarjan(graph)

    assert len(result) == 1
    assert len(result[0]) == size
