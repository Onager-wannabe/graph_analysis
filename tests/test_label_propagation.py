import pytest

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.label_propagation import label_propagation


def make_two_communities():
    graph = GraphToolkit()

    # Two densely connected groups.
    for group in (range(5), range(5, 10)):
        for u in group:
            for v in group:
                if u < v:
                    graph.add_edge(u, v)

    # One weak connection between the groups.
    graph.add_edge(4, 5)

    return graph


def test_two_communities():
    graph = make_two_communities()

    communities = label_propagation(graph, seed=42)

    assert len(communities) == 2

    expected = [
        set(range(5)),
        set(range(5, 10)),
    ]

    assert {frozenset(c) for c in communities} == {
        frozenset(c) for c in expected
    }


def test_all_nodes_assigned_once():
    graph = make_two_communities()

    communities = label_propagation(graph, seed=42)

    assigned = [node for community in communities for node in community]

    assert sorted(assigned) == list(range(10))
    assert len(assigned) == len(set(assigned))


def test_empty_graph():
    graph = GraphToolkit()

    assert label_propagation(graph) == []


def test_isolated_nodes():
    graph = GraphToolkit()
    graph.add_node("A")
    graph.add_node("B")
    graph.add_node("C")

    communities = label_propagation(graph, seed=42)

    assert len(communities) == 3
    assert {frozenset(c) for c in communities} == {
        frozenset({"A"}),
        frozenset({"B"}),
        frozenset({"C"}),
    }


def test_reproducibility():
    graph = make_two_communities()

    first = label_propagation(graph, seed=123)
    second = label_propagation(graph, seed=123)

    assert {frozenset(c) for c in first} == {
        frozenset(c) for c in second
    }


def test_directed_graph_rejected():
    graph = GraphToolkit(directed=True)
    graph.add_edge(1, 2)

    with pytest.raises(ValueError):
        label_propagation(graph)


def test_negative_weight_rejected():
    graph = GraphToolkit()
    graph.add_edge(1, 2, weight=-1)

    with pytest.raises(ValueError):
        label_propagation(graph)


def test_weighted_communities():
    graph = GraphToolkit()

    # Strongly connected weighted groups.
    for group in (range(3), range(3, 6)):
        for u in group:
            for v in group:
                if u < v:
                    graph.add_edge(u, v, weight=10.0)

    # Weak connection between the groups.
    graph.add_edge(2, 3, weight=0.1)

    communities = label_propagation(graph, seed=42)

    assert len(communities) == 2
    assert {frozenset(c) for c in communities} == {
        frozenset({0, 1, 2}),
        frozenset({3, 4, 5}),
    }


def test_zero_weight_edges():
    graph = GraphToolkit()
    graph.add_edge(1, 2, weight=0.0)

    communities = label_propagation(graph, seed=42)

    # No positive voting weight: each node retains its own label.
    assert len(communities) == 2

def test_label_propagation_diagnostics():
    graph = make_two_communities()

    for seed in range(10):
        communities, info = label_propagation(
            graph,
            seed=seed,
            return_info=True,
        )

        print(
            f"seed={seed:2d}, "
            f"communities={len(communities)}, "
            f"iterations={info['iterations']}, "
            f"converged={info['converged']}"
        )
