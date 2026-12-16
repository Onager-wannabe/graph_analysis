
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms.pagerank import pagerank
from graph_analysis.algorithms.pagerank_csr import pagerank_csr


@pytest.mark.parametrize("directed", [True, False])
def test_pagerank_implementations_agree(directed):
    graph = GraphToolkit(directed=directed)

    if directed:
        graph.add_edge("A", "B")
        graph.add_edge("B", "C")
        graph.add_edge("C", "A")
        graph.add_edge("D", "A")
    else:
        graph.add_edge("A", "B")
        graph.add_edge("B", "C")
        graph.add_edge("C", "D")

    # E is isolated in both cases.
    graph.add_node("E")

    python_result = pagerank(graph)
    csr_result = pagerank_csr(graph)

    assert python_result.keys() == csr_result.keys()
    assert python_result == pytest.approx(csr_result)
    assert sum(python_result.values()) == pytest.approx(1.0)
    assert sum(csr_result.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("implementation", [pagerank, pagerank_csr])
def test_pagerank_return_info(implementation):
    graph = GraphToolkit(directed=True)
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("C", "A")
    graph.add_node("D")

    scores, info = implementation(graph, return_info=True)

    assert set(scores) == {"A", "B", "C", "D"}
    assert sum(scores.values()) == pytest.approx(1.0)
    assert info["converged"] is True
    assert info["iterations"] > 0
    assert info["error"] >= 0
