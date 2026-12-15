
import random
import networkx as nx

from graph_analysis.graph_toolkit import GraphToolkit
from graph_analysis.algorithms import edmonds_karp


def test_random_graphs_against_networkx():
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

        source = 0
        sink = node_count - 1

        our_result = edmonds_karp(
            graph, source, sink
        )

        nx_result = nx.maximum_flow_value(
            graph.graph,
            source,
            sink,
            capacity="capacity",
        )

        assert abs(our_result - nx_result) < 1e-9, (
            f"Mismatch for seed {seed}: "
            f"ours={our_result}, networkx={nx_result}"
        )
