
import networkx as nx
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import closeness_centrality


def test_closeness_on_path_graph():
    graph = GraphToolkit()

    for node in range(5):
        graph.add_node(node)

    for node in range(4):
        graph.add_edge(node, node + 1)

    result = closeness_centrality(graph)

    assert result[2] == pytest.approx(2 / 3)
    assert result[0] == pytest.approx(0.4)
    assert result[4] == pytest.approx(0.4)


def test_closeness_matches_networkx():
    graph = GraphToolkit()

    edges = [
        (0, 1),
        (0, 2),
        (1, 2),
        (1, 3),
        (2, 4),
        (3, 4),
    ]

    for source, target in edges:
        graph.add_edge(source, target)

    result = closeness_centrality(graph)
    expected = nx.closeness_centrality(graph.graph)

    assert result == pytest.approx(expected)


def test_disconnected_graph_wf_improved():
    graph = GraphToolkit()

    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("D", "E")

    result = closeness_centrality(graph, wf_improved=True)

    expected = nx.closeness_centrality(
        graph.graph,
        wf_improved=True,
    )

    assert result == pytest.approx(expected)


def test_disconnected_graph_without_wf():
    graph = GraphToolkit()

    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("D", "E")

    result = closeness_centrality(graph, wf_improved=False)

    expected = nx.closeness_centrality(
        graph.graph,
        wf_improved=False,
    )

    assert result == pytest.approx(expected)


def test_directed_in_closeness():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("A", "C")

    result = closeness_centrality(graph, direction="in")

    expected = nx.closeness_centrality(graph.graph)

    assert result == pytest.approx(expected)


def test_directed_out_closeness():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("A", "C")

    result = closeness_centrality(graph, direction="out")

    expected = nx.closeness_centrality(
        graph.graph.reverse(copy=False)
    )

    assert result == pytest.approx(expected)


def test_empty_graph():
    graph = GraphToolkit()

    assert closeness_centrality(graph) == {}


def test_single_node():
    graph = GraphToolkit()
    graph.add_node("A")

    assert closeness_centrality(graph) == {"A": 0.0}


def test_isolated_node():
    graph = GraphToolkit()

    graph.add_edge("A", "B")
    graph.add_node("C")

    result = closeness_centrality(graph)

    assert result["C"] == 0.0


def test_invalid_direction():
    graph = GraphToolkit()
    graph.add_edge("A", "B")

    with pytest.raises(ValueError):
        closeness_centrality(graph, direction="sideways")


def test_mixed_node_types():
    graph = GraphToolkit()

    graph.add_edge("A", 10)
    graph.add_edge(10, (20, 30))

    result = closeness_centrality(graph)

    expected = nx.closeness_centrality(graph.graph)

    assert result == pytest.approx(expected)


def test_invalid_wf_improved_type():
    graph = GraphToolkit()
    graph.add_edge("A", "B")

    for value in [None, 0, 1, "true", [], {}]:
        with pytest.raises(TypeError, match="wf_improved must be a bool"):
            closeness_centrality(graph, wf_improved=value)


def test_invalid_direction_type():
    graph = GraphToolkit()
    graph.add_edge("A", "B")

    for value in [None, 1, True, [], {}]:
        with pytest.raises(TypeError, match="direction must be a string"):
            closeness_centrality(graph, direction=value)


def test_invalid_direction_value():
    graph = GraphToolkit()
    graph.add_edge("A", "B")

    with pytest.raises(
        ValueError,
        match="direction must be 'in' or 'out'",
    ):
        closeness_centrality(graph, direction="both")


def test_directed_disconnected_graph_in_and_out():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B")
    graph.add_edge("C", "B")
    graph.add_edge("D", "E")
    graph.add_node("F")

    for direction, nx_graph in [
        ("in", graph.graph),
        ("out", graph.graph.reverse(copy=False)),
    ]:
        result = closeness_centrality(
            graph,
            direction=direction,
        )

        expected = nx.closeness_centrality(
            nx_graph,
            wf_improved=True,
        )

        assert result == pytest.approx(expected)
