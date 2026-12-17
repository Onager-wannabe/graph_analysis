
import math
import networkx as nx
import pytest

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms import edmonds_karp


def test_simple_max_flow():
    graph = GraphToolkit(directed=True)

    graph.add_edge("s", "a", capacity=10)
    graph.add_edge("s", "b", capacity=5)
    graph.add_edge("a", "b", capacity=15)
    graph.add_edge("a", "t", capacity=10)
    graph.add_edge("b", "t", capacity=10)

    assert edmonds_karp(graph, "s", "t") == 15.0


def test_backward_residual_edge():
    graph = GraphToolkit(directed=True)

    graph.add_edge("s", "a", capacity=1)
    graph.add_edge("s", "b", capacity=1)
    graph.add_edge("a", "b", capacity=1)
    graph.add_edge("a", "t", capacity=1)
    graph.add_edge("b", "t", capacity=1)

    result = edmonds_karp(graph, "s", "t")

    assert result == 2.0


def test_zero_capacity():
    graph = GraphToolkit(directed=True)

    graph.add_edge("s", "a", capacity=0)
    graph.add_edge("a", "t", capacity=10)

    assert edmonds_karp(graph, "s", "t") == 0.0


def test_disconnected_sink():
    graph = GraphToolkit(directed=True)

    graph.add_edge("s", "a", capacity=10)
    graph.add_node("t")

    assert edmonds_karp(graph, "s", "t") == 0.0


def test_missing_capacity():
    graph = GraphToolkit(directed=True)
    graph.add_edge("s", "t")

    with pytest.raises(ValueError):
        edmonds_karp(graph, "s", "t")


@pytest.mark.parametrize("capacity", [-1, math.inf, math.nan, True])
def test_invalid_capacity(capacity):
    graph = GraphToolkit(directed=True)
    graph.add_edge("s", "t", capacity=capacity)

    with pytest.raises(ValueError):
        edmonds_karp(graph, "s", "t")


def test_undirected_graph_rejected():
    graph = GraphToolkit()
    graph.add_edge("s", "t", capacity=10)

    with pytest.raises(ValueError):
        edmonds_karp(graph, "s", "t")


def test_source_equals_sink():
    graph = GraphToolkit(directed=True)
    graph.add_node("s")

    with pytest.raises(ValueError):
        edmonds_karp(graph, "s", "s")


def test_return_flows():
    graph = GraphToolkit(directed=True)

    graph.add_edge("s", "a", capacity=10)
    graph.add_edge("a", "t", capacity=7)

    max_flow, flows = edmonds_karp(
        graph, "s", "t", return_flows=True
    )

    assert max_flow == 7.0
    assert flows[("s", "a")] == 7.0
    assert flows[("a", "t")] == 7.0


def test_antiparallel_edges():
    graph = GraphToolkit(directed=True)

    graph.add_edge("s", "a", capacity=5)
    graph.add_edge("a", "s", capacity=7)
    graph.add_edge("a", "t", capacity=5)

    max_flow, flows = edmonds_karp(
        graph,
        "s",
        "t",
        return_flows=True,
    )

    assert max_flow == 5.0
    assert flows[("s", "a")] == 5.0
    assert flows[("a", "s")] == 0.0
    assert flows[("a", "t")] == 5.0


def test_self_loop():
    graph = GraphToolkit(directed=True)

    graph.add_edge("s", "s", capacity=100)
    graph.add_edge("s", "t", capacity=10)

    max_flow, flows = edmonds_karp(
        graph,
        "s",
        "t",
        return_flows=True,
    )

    assert max_flow == 10.0
    assert flows[("s", "s")] == 0.0
    assert flows[("s", "t")] == 10.0


@pytest.mark.parametrize(
    "capacity",
    [None, 1, True, [], {}],
)
def test_invalid_capacity_parameter(capacity):
    graph = GraphToolkit(directed=True)
    graph.add_edge("s", "t", capacity=10)

    with pytest.raises(TypeError):
        edmonds_karp(
            graph,
            "s",
            "t",
            capacity=capacity,
        )


@pytest.mark.parametrize(
    "return_flows",
    [None, 1, "yes", []],
)
def test_invalid_return_flows_parameter(return_flows):
    graph = GraphToolkit(directed=True)
    graph.add_edge("s", "t", capacity=10)

    with pytest.raises(TypeError):
        edmonds_karp(
            graph,
            "s",
            "t",
            return_flows=return_flows,
        )
