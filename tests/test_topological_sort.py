
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms import topological_sort


def create_dag():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "C")
    graph.add_edge("B", "C")
    graph.add_edge("B", "D")
    graph.add_edge("C", "E")
    graph.add_edge("D", "F")
    graph.add_edge("E", "F")

    return graph


def assert_valid_order(graph, order):
    """Check that every edge points forward in the ordering."""

    positions = {
        node: index
        for index, node in enumerate(order)
    }

    for source, target, _ in graph.edges():
        assert positions[source] < positions[target]


def test_topological_sort_valid_order():
    graph = create_dag()

    order = topological_sort(graph)

    assert len(order) == graph.number_of_nodes()
    assert set(order) == set(graph.nodes())
    assert_valid_order(graph, order)


def test_topological_sort_simple_chain():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("C", "D")

    assert topological_sort(graph) == ["A", "B", "C", "D"]


def test_topological_sort_multiple_valid_orders():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "C")
    graph.add_edge("B", "C")

    order = topological_sort(graph)

    assert_valid_order(graph, order)
    assert order.index("C") > order.index("A")
    assert order.index("C") > order.index("B")


def test_topological_sort_cycle():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("C", "A")

    with pytest.raises(ValueError, match="cycle"):
        topological_sort(graph)


def test_topological_sort_self_loop():
    graph = GraphToolkit(directed=True)
    graph.add_edge("A", "A")

    with pytest.raises(ValueError, match="cycle"):
        topological_sort(graph)


def test_topological_sort_disconnected_dag():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B")
    graph.add_edge("C", "D")
    graph.add_node("E")

    order = topological_sort(graph)

    assert len(order) == 5
    assert_valid_order(graph, order)


def test_topological_sort_empty_graph():
    graph = GraphToolkit(directed=True)

    assert topological_sort(graph) == []


def test_topological_sort_undirected_graph():
    graph = GraphToolkit(directed=False)

    graph.add_edge("A", "B")

    with pytest.raises(ValueError, match="directed"):
        topological_sort(graph)


def test_topological_sort_mixed_node_types():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", 1)
    graph.add_edge(1, ("B",))

    order = topological_sort(graph)

    assert order == ["A", 1, ("B",)]


def test_topological_sort_cycle_in_disconnected_component():
    graph = GraphToolkit(directed=True)

    graph.add_edge("A", "B")
    graph.add_edge("C", "D")
    graph.add_edge("D", "C")

    with pytest.raises(ValueError, match="cycle"):
        topological_sort(graph)


def test_topological_sort_long_chain():
    graph = GraphToolkit(directed=True)

    for i in range(2000):
        graph.add_edge(i, i + 1)

    order = topological_sort(graph)

    assert order == list(range(2001))
