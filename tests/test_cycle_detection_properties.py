
import random

import networkx as nx

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.cycle_detection import (
    has_cycle,
    find_cycle,
)


def make_graph(nx_graph):
    graph = GraphToolkit(directed=nx_graph.is_directed())

    for node in nx_graph.nodes():
        graph.add_node(node)

    for source, target in nx_graph.edges():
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


def test_random_undirected_graphs():
    rng = random.Random(42)

    for _ in range(100):
        nx_graph = nx.gnp_random_graph(
            n=rng.randint(1, 100),
            p=rng.uniform(0.01, 0.15),
            seed=rng.randint(0, 100000),
        )

        graph = make_graph(nx_graph)

        expected = not nx.is_forest(nx_graph)

        assert has_cycle(graph) == expected

        cycle = find_cycle(graph)

        if expected:
            validate_cycle(graph, cycle)
        else:
            assert cycle is None


def test_random_directed_graphs():
    rng = random.Random(123)

    for _ in range(100):
        nx_graph = nx.gnp_random_graph(
            n=rng.randint(1, 100),
            p=rng.uniform(0.01, 0.15),
            seed=rng.randint(0, 100000),
            directed=True,
        )

        graph = make_graph(nx_graph)

        expected = not nx.is_directed_acyclic_graph(nx_graph)

        assert has_cycle(graph) == expected

        cycle = find_cycle(graph)

        if expected:
            validate_cycle(graph, cycle)
        else:
            assert cycle is None


def test_multiple_cycles():
    graph = GraphToolkit(directed=True)

    for edge in [
        ("A", "B"),
        ("B", "C"),
        ("C", "A"),
        ("D", "E"),
        ("E", "D"),
    ]:
        graph.add_edge(*edge)

    assert has_cycle(graph)

    cycle = find_cycle(graph)
    validate_cycle(graph, cycle)


def test_graph_with_isolated_nodes():
    graph = GraphToolkit(directed=True)

    graph.add_node("isolated")
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("C", "A")

    assert has_cycle(graph)
    validate_cycle(graph, find_cycle(graph))
