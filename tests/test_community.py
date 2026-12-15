import networkx as nx
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms.community import louvain_communities


def make_two_communities():
    graph = GraphToolkit()

    # Two densely connected groups.
    for i in range(5):
        for j in range(i + 1, 5):
            graph.add_edge(i, j)

    for i in range(5, 10):
        for j in range(i + 1, 10):
            graph.add_edge(i, j)

    # One bridge between the groups.
    graph.add_edge(4, 5)

    return graph


def test_louvain_finds_two_communities():
    graph = make_two_communities()

    communities = louvain_communities(graph)

    assert len(communities) == 2

    community_sets = [set(c) for c in communities]

    assert {0, 1, 2, 3, 4} in community_sets
    assert {5, 6, 7, 8, 9} in community_sets


def test_all_nodes_are_assigned_once():
    graph = make_two_communities()

    communities = louvain_communities(graph)

    assigned_nodes = [
        node
        for community in communities
        for node in community
    ]

    assert len(assigned_nodes) == graph.number_of_nodes()
    assert len(set(assigned_nodes)) == len(assigned_nodes)


def test_modularity_against_networkx():
    graph = make_two_communities()

    communities = louvain_communities(graph)

    our_modularity = nx.community.modularity(
        graph.graph,
        communities,
    )

    assert our_modularity > 0.3


def test_empty_graph():
    graph = GraphToolkit()

    assert louvain_communities(graph) == []


def test_graph_without_edges():
    graph = GraphToolkit()

    for node in range(5):
        graph.add_node(node)

    communities = louvain_communities(graph)

    assert len(communities) == 5
    assert all(len(c) == 1 for c in communities)


def test_directed_graph_rejected():
    graph = GraphToolkit(directed=True)
    graph.add_edge(0, 1)

    with pytest.raises(ValueError):
        louvain_communities(graph)


def test_negative_weights_rejected():
    graph = GraphToolkit()
    graph.add_edge(0, 1, weight=-1.0)

    with pytest.raises(ValueError):
        louvain_communities(graph)


def test_weighted_graph():
    graph = GraphToolkit()

    graph.add_edge(0, 1, weight=5.0)
    graph.add_edge(1, 2, weight=5.0)
    graph.add_edge(0, 2, weight=5.0)

    graph.add_edge(3, 4, weight=5.0)
    graph.add_edge(4, 5, weight=5.0)
    graph.add_edge(3, 5, weight=5.0)

    graph.add_edge(2, 3, weight=0.1)

    communities = louvain_communities(graph)

    assert len(communities) == 2
