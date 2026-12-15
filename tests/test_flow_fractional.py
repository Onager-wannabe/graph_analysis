
import math

import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import edmonds_karp, dinic_max_flow


@pytest.mark.parametrize(
    "capacities",
    [
        [1e-15, 1e-15],
        [0.1, 0.2],
        [1.5, 2.5],
        [1e-10, 1e10],
        [0.125, 0.375, 0.5],
    ],
)
def test_flow_algorithms_agree(capacities):
    graph = GraphToolkit(directed=True)

    graph.add_edge("s", "a", capacity=capacities[0])
    graph.add_edge("a", "t", capacity=capacities[0])

    for i, capacity in enumerate(capacities[1:], start=1):
        middle = f"b{i}"
        graph.add_edge("s", middle, capacity=capacity)
        graph.add_edge(middle, "t", capacity=capacity)

    ek_flow = edmonds_karp(graph, "s", "t")
    dinic_flow = dinic_max_flow(graph, "s", "t")

    assert math.isclose(
        ek_flow,
        dinic_flow,
        rel_tol=1e-12,
        abs_tol=0.0,
    )
