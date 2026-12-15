import statistics
import time

import networkx as nx

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms.cycle_detection import (
    has_cycle,
    find_cycle,
)


REPEATS = 7


def to_toolkit(nx_graph):
    graph = GraphToolkit(directed=nx_graph.is_directed())

    for node in nx_graph.nodes():
        graph.add_node(node)

    for source, target in nx_graph.edges():
        graph.add_edge(source, target)

    return graph


def make_path(n, directed=False, close_cycle=False):
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from((i, i + 1) for i in range(n - 1))

    if close_cycle and n > 1:
        graph.add_edge(n - 1, 0)

    return graph


def make_random_graph(n, p, directed, seed):
    return nx.gnp_random_graph(
        n,
        p,
        directed=directed,
        seed=seed,
    )


def nx_has_cycle(graph):
    try:
        nx.find_cycle(graph)
        return True
    except nx.NetworkXNoCycle:
        return False


def measure(function, repeats=REPEATS):
    samples = []

    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append((time.perf_counter() - start) * 1000)

    return statistics.median(samples)


def benchmark_case(name, nx_graph):
    graph = to_toolkit(nx_graph)

    expected = nx_has_cycle(nx_graph)

    assert has_cycle(graph) == expected

    cycle = find_cycle(graph)

    if expected:
        assert cycle is not None
        assert cycle[0] == cycle[-1]
    else:
        assert cycle is None

    our_has = measure(lambda: has_cycle(graph))
    nx_has = measure(lambda: nx_has_cycle(nx_graph))

    our_find = measure(lambda: find_cycle(graph))
    nx_find = measure(lambda: nx.find_cycle(nx_graph)
                      if expected else nx_has_cycle(nx_graph))

    print(
        f"{name:<25}"
        f"{nx_graph.number_of_nodes():>8}"
        f"{nx_graph.number_of_edges():>10}"
        f"{str(expected):>10}"
        f"{our_has:>13.3f}"
        f"{nx_has:>13.3f}"
        f"{our_find:>13.3f}"
        f"{nx_find:>13.3f}"
    )


def main():
    cases = [
        ("Undirected path 5000", make_path(5000)),
        ("Undirected cycle 5000", make_path(5000, close_cycle=True)),
        ("Directed path 5000", make_path(5000, directed=True)),
        (
            "Directed cycle 5000",
            make_path(5000, directed=True, close_cycle=True),
        ),
        (
            "Undirected random sparse",
            make_random_graph(2000, 0.002, False, 42),
        ),
        (
            "Directed random sparse",
            make_random_graph(2000, 0.002, True, 43),
        ),
        (
            "Undirected random dense",
            make_random_graph(1000, 0.02, False, 44),
        ),
        (
            "Directed random dense",
            make_random_graph(1000, 0.02, True, 45),
        ),
    ]

    print(
        f"{'Graph':<25}"
        f"{'Nodes':>8}"
        f"{'Edges':>10}"
        f"{'Cycle':>10}"
        f"{'Our has ms':>13}"
        f"{'NX has ms':>13}"
        f"{'Our find ms':>13}"
        f"{'NX find ms':>13}"
    )

    print("-" * 112)

    for name, nx_graph in cases:
        benchmark_case(name, nx_graph)


if __name__ == "__main__":
    main()
