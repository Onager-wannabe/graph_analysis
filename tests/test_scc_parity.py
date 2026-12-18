from graph_analysis import GraphToolkit
from graph_analysis.algorithms import (
    strongly_connected_components,
    tarjan,
)


def normalise(components):
    return {frozenset(component) for component in components}


def make_graph(edges, nodes=()):
    graph = GraphToolkit(directed=True)

    for node in nodes:
        graph.add_node(node)

    for source, target in edges:
        graph.add_edge(source, target)

    return graph


def test_kosaraju_and_tarjan_produce_same_components():
    test_graphs = [
        # Empty graph
        make_graph([]),

        # Isolated nodes
        make_graph([], nodes=["A", "B", "C"]),

        # One large SCC
        make_graph([
            ("A", "B"),
            ("B", "C"),
            ("C", "A"),
        ]),

        # Multiple SCCs connected by directed edges
        make_graph([
            ("A", "B"),
            ("B", "A"),
            ("B", "C"),
            ("C", "D"),
            ("D", "C"),
            ("D", "E"),
            ("E", "F"),
            ("F", "E"),
        ]),

        # Acyclic graph
        make_graph([
            ("A", "B"),
            ("B", "C"),
            ("C", "D"),
        ]),

        # Self-loops
        make_graph([
            ("A", "A"),
            ("A", "B"),
            ("B", "B"),
        ]),

        # Edge to an already completed component
        make_graph([
            ("A", "B"),
            ("B", "A"),
            ("C", "D"),
            ("D", "C"),
            ("A", "C"),
        ]),
    ]

    for graph in test_graphs:
        kosaraju_result = strongly_connected_components(graph)
        tarjan_result = tarjan(graph)

        assert normalise(kosaraju_result) == normalise(tarjan_result)
