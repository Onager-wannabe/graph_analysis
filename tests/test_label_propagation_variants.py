
import pytest

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.label_propagation_variants import (
    label_propagation_synchronous,
)


def make_two_cliques():
    graph = GraphToolkit()

    for i in range(10):
        graph.add_node(i)

    for start in (0, 5):
        for u in range(start, start + 5):
            for v in range(u + 1, start + 5):
                graph.add_edge(u, v)

    graph.add_edge(4, 5)

    return graph


def test_empty_graph():
    graph = GraphToolkit()

    communities, info = label_propagation_synchronous(
        graph,
        return_info=True,
    )

    assert communities == []
    assert info["iterations"] == 0
    assert info["converged"] is True


def test_all_nodes_assigned_once():
    graph = make_two_cliques()

    communities = label_propagation_synchronous(
        graph,
        seed=42,
    )

    assigned = [
        node
        for community in communities
        for node in community
    ]

    assert sorted(assigned) == list(range(10))
    assert len(assigned) == len(set(assigned))


def test_reproducibility():
    graph = make_two_cliques()

    first = label_propagation_synchronous(graph, seed=42)
    second = label_propagation_synchronous(graph, seed=42)

    assert first == second


def test_isolated_nodes_remain_singletons():
    graph = GraphToolkit()
    graph.add_node("A")
    graph.add_node("B")
    graph.add_node("C")

    communities = label_propagation_synchronous(
        graph,
        seed=42,
    )

    assert len(communities) == 3


def test_zero_weight_edge_does_not_merge_nodes():
    graph = GraphToolkit()
    graph.add_edge(1, 2, weight=0.0)

    communities = label_propagation_synchronous(
        graph,
        seed=42,
    )

    assert len(communities) == 2


def test_negative_weight_rejected():
    graph = GraphToolkit()
    graph.add_edge(1, 2, weight=-1.0)

    with pytest.raises(ValueError):
        label_propagation_synchronous(graph)


def test_directed_graph_rejected():
    graph = GraphToolkit(directed=True)
    graph.add_edge(1, 2)

    with pytest.raises(ValueError):
        label_propagation_synchronous(graph)


def test_max_iter_validation():
    graph = make_two_cliques()

    with pytest.raises(ValueError):
        label_propagation_synchronous(graph, max_iter=0)

    with pytest.raises(TypeError):
        label_propagation_synchronous(graph, max_iter=1.5)


def test_iteration_limit_reports_non_convergence():
    graph = GraphToolkit()
    graph.add_edge(1, 2)

    communities, info = label_propagation_synchronous(
        graph,
        seed=42,
        max_iter=1,
        return_info=True,
    )

    assert info["iterations"] == 1
    assert info["converged"] is False
    assert len(communities) == 2


def test_synchronous_does_not_modify_original_graph():
    graph = make_two_cliques()

    nodes_before = set(graph.nodes())
    edges_before = graph.number_of_edges()

    label_propagation_synchronous(graph, seed=42)

    assert set(graph.nodes()) == nodes_before
    assert graph.number_of_edges() == edges_before


@pytest.mark.parametrize(
    "weight",
    [None, "weight", "cost"],
)
def test_valid_weight_parameters(weight):
    graph = GraphToolkit()
    graph.add_edge(1, 2, weight=2.0, cost=3.0)

    communities = label_propagation_synchronous(
        graph,
        weight=weight,
        seed=42,
    )

    assert set().union(*communities) == {1, 2}


@pytest.mark.parametrize(
    "weight",
    [1, True, [], {}],
)
def test_invalid_weight_parameter(weight):
    graph = GraphToolkit()
    graph.add_edge(1, 2)

    with pytest.raises(TypeError):
        label_propagation_synchronous(graph, weight=weight)


@pytest.mark.parametrize(
    "weight",
    [True, "invalid", None],
)
def test_invalid_edge_weight_types(weight):
    graph = GraphToolkit()
    graph.add_edge(1, 2, weight=weight)

    with pytest.raises(TypeError):
        label_propagation_synchronous(graph)


@pytest.mark.parametrize(
    "weight",
    [-1.0, float("nan"), float("inf"), float("-inf")],
)
def test_invalid_edge_weight_values(weight):
    graph = GraphToolkit()
    graph.add_edge(1, 2, weight=weight)

    with pytest.raises(ValueError):
        label_propagation_synchronous(graph)


@pytest.mark.parametrize(
    "max_iter",
    [None, True, 1.5, "10"],
)
def test_invalid_max_iter_types(max_iter):
    graph = make_two_cliques()

    with pytest.raises(TypeError):
        label_propagation_synchronous(graph, max_iter=max_iter)


@pytest.mark.parametrize(
    "max_iter",
    [0, -1],
)
def test_invalid_max_iter_values(max_iter):
    graph = make_two_cliques()

    with pytest.raises(ValueError):
        label_propagation_synchronous(graph, max_iter=max_iter)


@pytest.mark.parametrize(
    "return_info",
    [None, 1, "yes", []],
)
def test_invalid_return_info(return_info):
    graph = make_two_cliques()

    with pytest.raises(TypeError):
        label_propagation_synchronous(
            graph,
            return_info=return_info,
        )


@pytest.mark.parametrize(
    "seed",
    [None, 42, 3.14, "experiment", b"experiment", bytearray(b"experiment")],
)
def test_valid_seed_types(seed):
    graph = make_two_cliques()

    communities = label_propagation_synchronous(
        graph,
        seed=seed,
    )

    assert set().union(*communities) == set(range(10))


@pytest.mark.parametrize(
    "seed",
    [True, [], {}, object()],
)
def test_invalid_seed_types(seed):
    graph = make_two_cliques()

    with pytest.raises(TypeError):
        label_propagation_synchronous(graph, seed=seed)
