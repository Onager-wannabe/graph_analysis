
import math

import networkx as nx
import pytest

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms import dinic_max_flow


def make_graph():
    graph = GraphToolkit(directed=True)

    graph.add_edge("s", "a", capacity=10)
    graph.add_edge("s", "b", capacity=5)
    graph.add_edge("a", "b", capacity=15)
    graph.add_edge("a", "t", capacity=10)
    graph.add_edge("b", "t", capacity=10)

    return graph


def test_simple_max_flow():
    graph = make_graph()

    assert dinic_max_flow(graph, "s", "t") == 15.0


def test_antiparallel_edges():
    graph = GraphToolkit(directed=True)

    graph.add_edge("s", "a", capacity=5)
    graph.add_edge("a", "s", capacity=7)
    graph.add_edge("a", "t", capacity=5)

    result, flows = dinic_max_flow(
        graph, "s", "t", return_flows=True
    )

    assert result == 5.0
    assert flows[("s", "a")] == 5.0
    assert flows[("a", "s")] == 0.0
    assert flows[("a", "t")] == 5.0


def test_zero_capacity():
    graph = GraphToolkit(directed=True)

    graph.add_edge("s", "a", capacity=0)
    graph.add_edge("a", "t", capacity=10)

    assert dinic_max_flow(graph, "s", "t") == 0.0


def test_self_loop():
    graph = GraphToolkit(directed=True)

    graph.add_edge("s", "s", capacity=100)
    graph.add_edge("s", "t", capacity=10)

    result, flows = dinic_max_flow(
        graph, "s", "t", return_flows=True
    )

    assert result == 10.0
    assert flows[("s", "s")] == 0.0


def test_missing_capacity():
    graph = GraphToolkit(directed=True)
    graph.add_edge("s", "t")

    with pytest.raises(ValueError):
        dinic_max_flow(graph, "s", "t")


@pytest.mark.parametrize(
    "capacity",
    [-1, math.inf, math.nan, True],
)
def test_invalid_capacity(capacity):
    graph = GraphToolkit(directed=True)
    graph.add_edge("s", "t", capacity=capacity)

    with pytest.raises(ValueError):
        dinic_max_flow(graph, "s", "t")


def test_undirected_graph_rejected():
    graph = GraphToolkit()
    graph.add_edge("s", "t", capacity=10)

    with pytest.raises(ValueError):
        dinic_max_flow(graph, "s", "t")


def test_source_equals_sink():
    graph = GraphToolkit(directed=True)
    graph.add_node("s")

    with pytest.raises(ValueError):
        dinic_max_flow(graph, "s", "s")


def test_random_graphs_against_networkx():
    import random

    for seed in range(100):
        rng = random.Random(seed)
        node_count = rng.randint(5, 30)

        graph = GraphToolkit(directed=True)

        for node in range(node_count):
            graph.add_node(node)

        for u in range(node_count):
            for v in range(node_count):
                if u != v and rng.random() < 0.12:
                    graph.add_edge(
                        u,
                        v,
                        capacity=rng.randint(1, 100),
                    )

        result = dinic_max_flow(
            graph, 0, node_count - 1
        )

        reference = nx.maximum_flow_value(
            graph.graph,
            0,
            node_count - 1,
            capacity="capacity",
        )

        assert abs(result - reference) < 1e-9, (
            f"Seed {seed}: {result} != {reference}"
        )


def test_long_path():
    graph = GraphToolkit(directed=True)

    node_count = 1500

    for node in range(node_count - 1):
        graph.add_edge(
            node,
            node + 1,
            capacity=10,
        )

    result = dinic_max_flow(
        graph,
        0,
        node_count - 1,
    )

    assert result == 10.0

def test_very_small_capacity():
    graph = GraphToolkit(directed=True)

    graph.add_edge(0, 1, capacity=1e-15)
    graph.add_edge(1, 2, capacity=1e-15)

    result = dinic_max_flow(graph, 0, 2)

    assert math.isclose(result, 1e-15, rel_tol=1e-12)

def test_mixed_capacity_scales():
    graph = GraphToolkit(directed=True)

    graph.add_edge(0, 1, capacity=1e-15)
    graph.add_edge(0, 2, capacity=1e10)
    graph.add_edge(1, 3, capacity=1e-15)
    graph.add_edge(2, 3, capacity=1e10)

    result = dinic_max_flow(graph, 0, 3)

    assert math.isclose(result, 1e10, rel_tol=1e-12)
    
def test_fractional_capacities():
    graph = GraphToolkit(directed=True)

    graph.add_edge("s", "a", capacity=0.1)
    graph.add_edge("s", "b", capacity=0.2)
    graph.add_edge("a", "t", capacity=0.1)
    graph.add_edge("b", "t", capacity=0.2)

    result = dinic_max_flow(graph, "s", "t")

    assert math.isclose(result, 0.3, rel_tol=1e-12)
    
def test_small_capacity_flow_conservation():
    graph = GraphToolkit(directed=True)

    graph.add_edge("s", "a", capacity=1e-15)
    graph.add_edge("a", "t", capacity=1e-15)

    max_flow, flows = dinic_max_flow(
        graph,
        "s",
        "t",
        return_flows=True,
    )

    assert math.isclose(max_flow, 1e-15, rel_tol=1e-12)
    assert math.isclose(flows[("s", "a")], 1e-15, rel_tol=1e-12)
    assert math.isclose(flows[("a", "t")], 1e-15, rel_tol=1e-12)
    
      
@pytest.mark.parametrize(
    "capacity",
    [None, 1, True, [], {}],
)
def test_invalid_capacity_parameter(capacity):
    graph = GraphToolkit(directed=True)
    graph.add_edge("s", "t", capacity=10)

    with pytest.raises(TypeError):
        dinic_max_flow(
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
        dinic_max_flow(
            graph,
            "s",
            "t",
            return_flows=return_flows,
        )
