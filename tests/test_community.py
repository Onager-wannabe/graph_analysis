import math

import networkx as nx
import pytest

from graph_analysis import GraphToolkit
from graph_analysis.algorithms.community import (
    _calculate_degrees,
    _modularity,
    louvain_communities,
)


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

@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("resolution", True),
        ("resolution", "1.0"),
        ("resolution", 1 + 2j),
        ("threshold", True),
        ("threshold", "0.1"),
        ("threshold", 1 + 2j),
        ("max_iter", True),
        ("max_iter", 1.0),
        ("max_iter", "10"),
        ("max_levels", True),
        ("max_levels", 1.0),
        ("max_levels", "10"),
    ],
)


def test_invalid_parameter_types(parameter, value):
    graph = make_two_communities()

    with pytest.raises(TypeError):
        louvain_communities(graph, **{parameter: value})


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("resolution", 0),
        ("resolution", -1),
        ("resolution", float("nan")),
        ("resolution", float("inf")),
        ("threshold", -1),
        ("threshold", float("nan")),
        ("threshold", float("inf")),
        ("max_iter", 0),
        ("max_iter", -1),
        ("max_levels", 0),
        ("max_levels", -1),
    ],
)
def test_invalid_parameter_values(parameter, value):
    graph = make_two_communities()

    with pytest.raises(ValueError):
        louvain_communities(graph, **{parameter: value})


@pytest.mark.parametrize(
    "parameter",
    ["resolution", "threshold", "max_iter", "max_levels"],
)
def test_parameters_are_validated_for_empty_graph(parameter):
    graph = GraphToolkit()

    with pytest.raises((TypeError, ValueError)):
        louvain_communities(
            graph,
            **{parameter: -1},
        )


@pytest.mark.parametrize(
    "weight",
    [None, "weight", "cost"],
)
def test_valid_weight_parameters(weight):
    graph = make_two_communities()

    result = louvain_communities(graph, weight=weight)

    assert len(result) == 2


@pytest.mark.parametrize(
    "weight",
    [True, 1, 1.0, [], {}],
)
def test_invalid_weight_parameter(weight):
    graph = make_two_communities()

    with pytest.raises(TypeError):
        louvain_communities(graph, weight=weight)


@pytest.mark.parametrize(
    "edge_weight",
    [True, "2.5", 1 + 2j, None],
)
def test_invalid_edge_weight_types(edge_weight):
    graph = GraphToolkit()
    graph.add_edge(0, 1, weight=edge_weight)

    with pytest.raises(TypeError):
        louvain_communities(graph)


@pytest.mark.parametrize(
    "edge_weight",
    [
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
        pytest.param(10**10000, id="huge-integer"),
    ],
)
def test_invalid_edge_weight_values(edge_weight):
    graph = GraphToolkit()
    graph.add_edge(0, 1, weight=edge_weight)

    with pytest.raises(ValueError):
        louvain_communities(graph)


def test_weight_none_ignores_edge_attributes():
    graph = GraphToolkit()
    graph.add_edge(0, 1, weight=0.0)
    graph.add_edge(1, 2, weight=0.0)

    result = louvain_communities(graph, weight=None)

    assert len(result) == 1
    assert result[0] == {0, 1, 2}


def test_missing_weight_attribute_defaults_to_one():
    graph = GraphToolkit()
    graph.add_edge(0, 1)
    graph.add_edge(1, 2)

    result = louvain_communities(graph)

    assert len(result) == 1
    assert result[0] == {0, 1, 2}


@pytest.mark.parametrize(
    "strategy",
    ["original", "sorted", "shuffled"],
)
def test_valid_order_strategies(strategy):
    graph = make_two_communities()

    result = louvain_communities(
        graph,
        order_strategy=strategy,
        seed=42,
    )

    assert len(result) == 2


@pytest.mark.parametrize(
    "strategy",
    [None, True, 1, [], {}],
)
def test_invalid_order_strategy_types(strategy):
    graph = make_two_communities()

    with pytest.raises(TypeError):
        louvain_communities(
            graph,
            order_strategy=strategy,
        )


def test_invalid_order_strategy_value():
    graph = make_two_communities()

    with pytest.raises(ValueError):
        louvain_communities(
            graph,
            order_strategy="random",
        )


def test_shuffled_order_is_reproducible_with_same_seed():
    graph = make_two_communities()

    first = louvain_communities(
        graph,
        order_strategy="shuffled",
        seed=42,
    )

    second = louvain_communities(
        graph,
        order_strategy="shuffled",
        seed=42,
    )

    assert first == second


@pytest.mark.parametrize(
    "seed",
    [None, 42, 3.14, "experiment", b"experiment", bytearray(b"experiment")],
)
def test_valid_seed_types(seed):
    graph = make_two_communities()

    result = louvain_communities(
        graph,
        order_strategy="shuffled",
        seed=seed,
    )

    assert len(result) == 2


@pytest.mark.parametrize(
    "seed",
    [True, [], {}, object()],
)
def test_invalid_seed_types(seed):
    graph = make_two_communities()

    with pytest.raises(TypeError):
        louvain_communities(
            graph,
            order_strategy="shuffled",
            seed=seed,
        )


def test_louvain_with_self_loop():
    graph = GraphToolkit()

    graph.add_edge(0, 0, weight=10.0)
    graph.add_edge(0, 1, weight=1.0)
    graph.add_edge(1, 2, weight=1.0)

    result = louvain_communities(graph)

    assert set().union(*result) == {0, 1, 2}
    assert sum(len(community) for community in result) == 3


def test_louvain_with_only_self_loops():
    graph = GraphToolkit()

    graph.add_edge(0, 0, weight=5.0)
    graph.add_edge(1, 1, weight=10.0)
    graph.add_edge(2, 2, weight=15.0)

    result = louvain_communities(graph)

    assert result == [{0}, {1}, {2}]


def test_zero_weight_edges_are_ignored():
    graph = GraphToolkit()

    graph.add_edge(0, 1, weight=0.0)
    graph.add_edge(1, 2, weight=0.0)

    result = louvain_communities(graph)

    assert result == [{0}, {1}, {2}]


def test_louvain_preserves_isolated_nodes():
    graph = GraphToolkit()

    graph.add_edge(0, 1)
    graph.add_node(2)
    graph.add_node(3)

    result = louvain_communities(graph)

    assigned_nodes = set().union(*result)

    assert assigned_nodes == {0, 1, 2, 3}
    assert len(result) == 3


def test_louvain_does_not_merge_disconnected_components():
    graph = GraphToolkit()

    graph.add_edge(0, 1, weight=5.0)
    graph.add_edge(2, 3, weight=5.0)
    graph.add_edge(4, 5, weight=5.0)

    result = louvain_communities(graph)

    assert len(result) == 3
    assert {frozenset(c) for c in result} == {
        frozenset({0, 1}),
        frozenset({2, 3}),
        frozenset({4, 5}),
    }


def test_overflowing_total_weight_rejected():
    graph = GraphToolkit()

    graph.add_edge(0, 1, weight=1e308)
    graph.add_edge(1, 2, weight=1e308)

    with pytest.raises(ValueError, match="Total edge weight"):
        louvain_communities(graph)


def test_internal_modularity_matches_networkx():

    graph = make_two_communities()
    nx_graph = graph.graph

    communities = louvain_communities(graph)

    nodes = list(nx_graph.nodes())
    node_to_index = {
        node: index
        for index, node in enumerate(nodes)
    }

    adjacency = {
        index: {}
        for index in range(len(nodes))
    }
    self_loops = {
        index: 0.0
        for index in range(len(nodes))
    }

    for u, v, data in nx_graph.edges(data=True):
        weight = data.get("weight", 1.0)
        i = node_to_index[u]
        j = node_to_index[v]

        if i == j:
            self_loops[i] += weight
        else:
            adjacency[i][j] = weight
            adjacency[j][i] = weight

    degrees = _calculate_degrees(adjacency, self_loops)

    try:
        total_weight = math.fsum(
            (
                math.fsum(self_loops.values()),
                math.fsum(
                    math.fsum(neighbours.values()) / 2.0
                    for neighbours in adjacency.values()
                ),
            )
        )
    except OverflowError:
        raise ValueError(
            "Total edge weight must be finite"
        ) from None

    community_map = {}

    for community_id, community in enumerate(communities):
        for node in community:
            community_map[node_to_index[node]] = community_id

    actual = _modularity(
        adjacency,
        self_loops,
        degrees,
        community_map,
        total_weight,
        1.0,
    )

    expected = nx.community.modularity(
        nx_graph,
        communities,
    )

    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_large_finite_edge_weight_is_accepted():
    graph = GraphToolkit()
    graph.add_edge(0, 1, weight=1e308)

    result = louvain_communities(graph)

    assert set().union(*result) == {0, 1}


def test_large_edge_weights_preserve_community_structure():
    normal = GraphToolkit()
    large = GraphToolkit()

    edges = [
        (0, 1, 10.0),
        (1, 2, 10.0),
        (0, 2, 10.0),
        (3, 4, 10.0),
        (4, 5, 10.0),
        (3, 5, 10.0),
        (2, 3, 0.1),
    ]

    for u, v, weight in edges:
        normal.add_edge(u, v, weight=weight)
        large.add_edge(u, v, weight=weight * 1e306)

    normal_result = louvain_communities(normal)
    large_result = louvain_communities(large)

    assert {
        frozenset(community)
        for community in normal_result
    } == {
        frozenset(community)
        for community in large_result
    }


def test_overflowing_self_loop_degree_is_rejected():
    graph = GraphToolkit()
    graph.add_edge(0, 0, weight=1e308)

    with pytest.raises(ValueError, match="Node degree"):
        louvain_communities(graph)
