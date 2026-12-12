
from graph_analysis import GraphToolkit
from graph_analysis.algorithms import bfs, dfs


def create_test_graph():

    g = GraphToolkit()

    g.add_edge("A", "B")
    g.add_edge("A", "C")
    g.add_edge("B", "D")
    g.add_edge("B", "E")
    g.add_edge("C", "F")

    return g


def test_bfs():

    g = create_test_graph()

    result = bfs(g, "A")

    assert result == ["A", "B", "C", "D", "E", "F"]


def test_dfs():

    g = create_test_graph()

    result = dfs(g, "A")

    assert result[0] == "A"
    assert set(result) == set(g.nodes())
    assert len(result) == len(g.nodes())


def test_bfs_unknown_node():

    g = create_test_graph()

    try:
        bfs(g, "X")
        assert False, "Expected ValueError"
    except ValueError:
        pass
