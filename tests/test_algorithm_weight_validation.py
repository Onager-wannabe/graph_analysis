
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms.shortest_path import dijkstra
from graph_analysis.algorithms.bellman_ford import bellman_ford
from graph_analysis.algorithms.floyd_warshall import floyd_warshall
from graph_analysis.algorithms.floyd_warshall_numpy import floyd_warshall_numpy
from graph_analysis.algorithms.spanning_tree import kruskal, prim


ALGORITHMS = [
    pytest.param(dijkstra, True, False, id="dijkstra"),
    pytest.param(bellman_ford, True, True, id="bellman-ford"),
    pytest.param(floyd_warshall, True, True, id="floyd-warshall"),
    pytest.param(floyd_warshall_numpy, True, True, id="floyd-warshall-numpy"),
    pytest.param(kruskal, False, True, id="kruskal"),
    pytest.param(prim, False, True, id="prim"),
]


INVALID_WEIGHTS = [
    pytest.param(True, TypeError, id="bool"),
    pytest.param("1", TypeError, id="string"),
    pytest.param(None, TypeError, id="none"),
    pytest.param(1 + 2j, TypeError, id="complex"),
    pytest.param(float("nan"), ValueError, id="nan"),
    pytest.param(float("inf"), ValueError, id="positive-infinity"),
    pytest.param(float("-inf"), ValueError, id="negative-infinity"),
]


def run_algorithm(algorithm, graph):
    if algorithm is dijkstra or algorithm is bellman_ford:
        return algorithm(graph, "A")

    return algorithm(graph)


@pytest.mark.parametrize("algorithm,directed,allow_negative", ALGORITHMS)
@pytest.mark.parametrize("weight,error", INVALID_WEIGHTS)
def test_algorithms_reject_invalid_edge_weights(
    algorithm,
    directed,
    allow_negative,
    weight,
    error,
):
    graph = GraphToolkit(directed=directed)
    graph.add_edge("A", "B", weight=weight)

    with pytest.raises(error):
        run_algorithm(algorithm, graph)


@pytest.mark.parametrize("algorithm,directed,allow_negative", ALGORITHMS)
def test_algorithms_accept_negative_weights_when_supported(
    algorithm,
    directed,
    allow_negative,
):
    graph = GraphToolkit(directed=directed)
    graph.add_edge("A", "B", weight=-1)

    if allow_negative:
        run_algorithm(algorithm, graph)
    else:
        with pytest.raises(ValueError, match="Negative edge weights"):
            run_algorithm(algorithm, graph)
