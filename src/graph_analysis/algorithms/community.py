import math
import random
from collections import defaultdict
from graph_analysis._validation import (
    _validate_louvain_parameters,
    _validate_louvain_weights,
)


def _calculate_degrees(adjacency, self_loops):
    degrees = {}

    for node in adjacency:
        try:
            degree = math.fsum(
                (
                    *adjacency[node].values(),
                    self_loops[node],
                    self_loops[node],
                )
            )
        except OverflowError:
            raise ValueError(
                "Node degree must be finite"
            ) from None

        if not math.isfinite(degree):
            raise ValueError(
                "Node degree must be finite"
            )

        degrees[node] = degree

    return degrees


def _normalised_degree(degree, total_weight):
    return (degree / total_weight) / 2.0


def _modularity(
    adjacency,
    self_loops,
    degrees,
    communities,
    total_weight,
    resolution,
):
    community_degree = defaultdict(list)
    internal_weight = defaultdict(list)

    for node, degree in degrees.items():
        community = communities[node]
        community_degree[community].append(degree)
        internal_weight[community].append(self_loops[node])

    # Each undirected edge is counted exactly once.
    for node, neighbours in adjacency.items():
        for neighbour, weight in neighbours.items():
            if node < neighbour and communities[node] == communities[neighbour]:
                internal_weight[communities[node]].append(weight)

    contributions = []

    for community, degree_values in community_degree.items():
        degree = math.fsum(degree_values)
        internal = math.fsum(internal_weight[community])

        normalised_degree = _normalised_degree(
            degree,
            total_weight,
        )

        contributions.append(
            internal / total_weight
            - resolution * normalised_degree**2
        )

    return math.fsum(contributions)


def _local_move(
    adjacency,
    degrees,
    communities,
    total_weight,
    resolution,
    order_strategy="original",
    rng=None,
    max_iter=100,
):
    totals = defaultdict(float)

    for node, community in communities.items():
        totals[community] += degrees[node]

    next_community = max(communities.values(), default=-1) + 1
    epsilon = 1e-12

    for _ in range(max_iter):
        moved = False

        node_order = list(adjacency)

        if order_strategy == "sorted":
            node_order.sort()

        elif order_strategy == "shuffled":
            if rng is None:
                raise ValueError("An RNG is required for shuffled order.")
            rng.shuffle(node_order)

        for node in node_order:
            old_community = communities[node]
            degree = degrees[node]

            # Temporarily remove the node from its current community.
            totals[old_community] -= degree

            neighbour_weights = defaultdict(float)

            for neighbour, weight in adjacency[node].items():
                neighbour_community = communities[neighbour]
                neighbour_weights[neighbour_community] += weight

            # Insertion score for the original community.
            old_score = (
                neighbour_weights.get(old_community, 0.0)
                - resolution
                * _normalised_degree(
                    totals[old_community],
                    total_weight,
                )
                * degree
            )

            # A new singleton community has insertion score zero.
            best_score = 0.0
            best_community = None

            for community, weight in neighbour_weights.items():
                score = (
                    weight
                    - resolution
                    * _normalised_degree(
                        totals[community],
                        total_weight,
                    )
                    * degree
                )

                if score > best_score + epsilon:
                    best_score = score
                    best_community = community

            if best_score > old_score + epsilon:
                if best_community is None:
                    best_community = next_community
                    next_community += 1

                communities[node] = best_community
                totals[best_community] += degree
                moved = True
            else:
                totals[old_community] += degree

        if not moved:
            break

    return communities


def _aggregate_graph(adjacency, self_loops, communities, members):
    community_ids = sorted(set(communities.values()))
    community_to_index = {
        community: index
        for index, community in enumerate(community_ids)
    }

    new_adjacency = {
        index: {}
        for index in range(len(community_ids))
    }
    new_self_loops = {
        index: 0.0
        for index in range(len(community_ids))
    }
    new_members = {
        index: set()
        for index in range(len(community_ids))
    }

    for node, community in communities.items():
        index = community_to_index[community]
        new_self_loops[index] += self_loops[node]
        new_members[index].update(members[node])

    # Aggregate each undirected edge once.
    for node, neighbours in adjacency.items():
        for neighbour, weight in neighbours.items():
            if node >= neighbour:
                continue

            source = community_to_index[communities[node]]
            target = community_to_index[communities[neighbour]]

            if source == target:
                new_self_loops[source] += weight
            else:
                new_adjacency[source][target] = (
                    new_adjacency[source].get(target, 0.0) + weight
                )
                new_adjacency[target][source] = (
                    new_adjacency[target].get(source, 0.0) + weight
                )

    new_degrees = _calculate_degrees(
        new_adjacency,
        new_self_loops,
    )

    return (
        new_adjacency,
        new_self_loops,
        new_degrees,
        new_members,
    )


def louvain_communities(
    graph,
    weight="weight",
    resolution=1.0,
    threshold=1e-7,
    max_iter=100,
    max_levels=100,
    order_strategy="original",
    seed=None,
):
    """
    Detect communities using the Louvain algorithm.

    Parameters
    ----------
    graph : GraphToolkit
        An undirected graph.
    weight : str or None, default="weight"
        Edge attribute used as edge weight. Missing attributes
        default to 1.0. If None, all edges receive weight 1.0.
    resolution : float, default=1.0
        Resolution parameter. Higher values tend to produce
        smaller communities. Must be positive and finite.
    threshold : float, default=1e-7
        Minimum modularity improvement between aggregation
        levels. Must be non-negative and finite.
    max_iter : int, default=100
        Maximum number of local-moving iterations per level.
        Must be positive.
    max_levels : int, default=100
        Maximum number of aggregation levels. Must be positive.
    order_strategy : str, default="original"
        Node visitation order during local moving:

        - "original": graph insertion order.
        - "sorted": sorted internal node indices.
        - "shuffled": randomised order.

    seed : int, float, str, bytes, bytearray or None, default=None
        Seed used by the random number generator. Relevant when
        order_strategy="shuffled". Identical seeds produce
        reproducible results.

    Returns
    -------
    list[set]
        Communities represented as sets of original graph nodes.
        Every node belongs to exactly one community.

    Raises
    ------
    TypeError
        If parameters have invalid types or edge weights are not
        real numbers.
    ValueError
        If numerical parameters are outside their valid ranges,
        edge weights are negative or non-finite, or the graph is
        directed.

    Notes
    -----
    The implementation supports non-negative edge weights.
    Self-loops are supported. Zero-weight edges are ignored.
    Directed graphs are not supported.
    """
    resolution, threshold = _validate_louvain_parameters(
        resolution=resolution,
        threshold=threshold,
        max_iter=max_iter,
        max_levels=max_levels,
    )

    nx_graph = graph.graph

    if nx_graph.is_directed():
        raise ValueError("Louvain requires an undirected graph")

    if not isinstance(order_strategy, str):
        raise TypeError("order_strategy must be a string")

    if order_strategy not in ("original", "sorted", "shuffled"):
        raise ValueError(
            "order_strategy must be 'original', 'sorted' or 'shuffled'"
        )

    if isinstance(seed, bool) or not isinstance(
        seed,
        (type(None), int, float, str, bytes, bytearray),
    ):
        raise TypeError(
            "seed must be None, int, float, str, bytes or bytearray"
        )

    rng = random.Random(seed)

    original_nodes = list(nx_graph.nodes())
    node_count = len(original_nodes)

    if node_count == 0:
        return []

    node_to_index = {
        node: index
        for index, node in enumerate(original_nodes)
    }

    adjacency = {
        index: {}
        for index in range(node_count)
    }
    self_loops = {
        index: 0.0
        for index in range(node_count)
    }

    for source, target, edge_weight in _validate_louvain_weights(
        nx_graph.edges(data=True),
        weight=weight,
    ):
        if edge_weight == 0:
            continue

        u = node_to_index[source]
        v = node_to_index[target]

        if u == v:
            self_loops[u] += edge_weight
        else:
            adjacency[u][v] = adjacency[u].get(v, 0.0) + edge_weight
            adjacency[v][u] = adjacency[v].get(u, 0.0) + edge_weight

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
    if not math.isfinite(total_weight):
        raise ValueError(
            "Total edge weight must be finite"
        )

    if total_weight == 0:
        return [{node} for node in original_nodes]

    degrees = _calculate_degrees(adjacency, self_loops)

    # Each current node represents a set of original graph nodes.
    members = {
        index: {node}
        for index, node in enumerate(original_nodes)
    }

    previous_modularity = _modularity(
        adjacency,
        self_loops,
        degrees,
        {node: node for node in adjacency},
        total_weight,
        resolution,
    )

    final_communities = None

    for level in range(max_levels):
        communities = {
            node: node
            for node in adjacency
        }

        communities = _local_move(
            adjacency,
            degrees,
            communities,
            total_weight,
            resolution,
            order_strategy=order_strategy,
            rng=rng,
            max_iter=max_iter,
        )

        current_modularity = _modularity(
            adjacency,
            self_loops,
            degrees,
            communities,
            total_weight,
            resolution,
        )

        final_communities = communities

        community_count = len(set(communities.values()))

        if (
            current_modularity <= previous_modularity + threshold
            or community_count == len(adjacency)
            or level == max_levels - 1
        ):
            break

        (
            adjacency,
            self_loops,
            degrees,
            members,
        ) = _aggregate_graph(
            adjacency,
            self_loops,
            communities,
            members,
        )

        previous_modularity = current_modularity

    result = defaultdict(set)

    for node, community in final_communities.items():
        result[community].update(members[node])

    original_order = {
        node: index
        for index, node in enumerate(original_nodes)
    }

    return sorted(
        result.values(),
        key=lambda community: min(original_order[node] for node in community),
    )
